"""Real-time WASAPI audio routing engine with resilient asynchronous clock bridging."""

from __future__ import annotations

import collections
import threading
import time
from typing import Callable

import numpy as np

from penoisa.audio.calibration import analyze_room_noise, analyze_user_voice
from penoisa.audio.devices import PORTAUDIO_ERROR, AudioDeviceInfo, sd
from penoisa.audio.loopback import WASAPI_LOOPBACK_AVAILABLE, WasapiLoopbackCapture
from penoisa.config import NoiseCalibration, PeripheralProfile, VoiceprintCalibration
from penoisa.dsp.pipeline import InputPipeline, PipelineMetrics


class _AudioRingQueue:
    """Thread-safe mono sample ring queue with gentle overrun protection (clock-drift safe)."""

    def __init__(self, max_samples: int = 4800) -> None:
        self._buf = collections.deque()
        self._buffered = 0
        self._max_samples = max_samples
        self._lock = threading.Lock()
        self.underruns = 0
        self.overruns = 0

    def clear(self) -> None:
        with self._lock:
            self._buf.clear()
            self._buffered = 0

    def push(self, samples: np.ndarray) -> None:
        arr = np.asarray(samples, dtype=np.float32).reshape(-1)
        with self._lock:
            self._buf.append(arr)
            self._buffered += arr.size
            # Drop oldest blocks if output clock lags behind input clock to cap latency
            while self._buffered > self._max_samples and len(self._buf) > 1:
                dropped = self._buf.popleft()
                self._buffered -= dropped.size
                self.overruns += 1

    def pop(self, n: int) -> np.ndarray:
        with self._lock:
            if self._buffered < n:
                self.underruns += 1
                if self._buffered == 0:
                    return np.zeros(n, dtype=np.float32)
                avail = np.concatenate(list(self._buf))
                self._buf.clear()
                self._buffered = 0
                out = np.zeros(n, dtype=np.float32)
                out[: avail.size] = avail
                return out

            chunks: list[np.ndarray] = []
            need = n
            while need > 0 and self._buf:
                head = self._buf[0]
                if head.size <= need:
                    chunks.append(self._buf.popleft())
                    need -= head.size
                    self._buffered -= head.size
                else:
                    chunks.append(head[:need])
                    self._buf[0] = head[need:]
                    self._buffered -= need
                    need = 0
            return chunks[0] if len(chunks) == 1 else np.concatenate(chunks)


class PenoisaAudioEngine:
    """Routes Physical Microphone -> InputPipeline -> Virtual Cable Output (+ optional Monitor)."""

    def __init__(
        self,
        profile: PeripheralProfile,
        sample_rate: int = 48000,
        block_size: int = 480,
    ) -> None:
        self.sample_rate = sample_rate
        self.block_size = block_size
        self.pipeline = InputPipeline(profile=profile, sample_rate=sample_rate)

        self._in_stream: sd.InputStream | None = None
        self._out_stream: sd.OutputStream | None = None
        self._mon_stream: sd.OutputStream | None = None
        self._loopback = WasapiLoopbackCapture(sample_rate=sample_rate, block_size=block_size)

        # Max ~40 ms buffer between independent hardware/virtual clocks
        self._out_queue = _AudioRingQueue(max_samples=block_size * 4)
        self._mon_queue = _AudioRingQueue(max_samples=block_size * 4)

        self._running = False
        self._lock = threading.Lock()
        self._monitor_enabled = False
        self._monitor_gain = 0.5  # -6 dB default

        # Live calibration capture state (room noise + personal voiceprint)
        self._cal_active = False
        self._cal_target_samples = 0
        self._cal_chunks: list[np.ndarray] = []
        self._cal_collected = 0
        self._cal_callback: Callable[[NoiseCalibration], None] | None = None

        self._vcal_active = False
        self._vcal_target_samples = 0
        self._vcal_chunks: list[np.ndarray] = []
        self._vcal_collected = 0
        self._vcal_callback: Callable[[VoiceprintCalibration], None] | None = None

        # Quick 5s processed test recorder (lets user hear exact Discord-bound voice!)
        self._rec_active = False
        self._rec_target_samples = 0
        self._rec_chunks: list[np.ndarray] = []
        self._rec_collected = 0
        self._rec_callback: Callable[[np.ndarray], None] | None = None
        self.last_test_recording: np.ndarray | None = None

        # Hot-plug / USB disconnect health watchdog
        self._last_cb_monotonic: float = 0.0
        self._stream_error_count: int = 0

        self._input_dev: AudioDeviceInfo | None = None
        self._output_dev: AudioDeviceInfo | None = None
        self._monitor_dev: AudioDeviceInfo | None = None
        self.last_error: str = ""

    @property
    def is_running(self) -> bool:
        return self._running

    @property
    def metrics(self) -> PipelineMetrics:
        return self.pipeline.metrics

    @property
    def is_calibrating(self) -> bool:
        return self._cal_active

    @property
    def is_calibrating_voice(self) -> bool:
        return self._vcal_active

    @property
    def voice_calibration_progress(self) -> float:
        if not self._vcal_active or self._vcal_target_samples <= 0:
            return 0.0
        return min(self._vcal_collected / self._vcal_target_samples, 1.0)

    @property
    def calibration_progress(self) -> float:
        if not self._cal_active or self._cal_target_samples <= 0:
            return 0.0
        return min(self._cal_collected / self._cal_target_samples, 1.0)

    @property
    def is_recording_test(self) -> bool:
        return self._rec_active

    @property
    def test_recording_progress(self) -> float:
        if not self._rec_active or self._rec_target_samples <= 0:
            return 0.0
        return min(self._rec_collected / self._rec_target_samples, 1.0)

    def needs_reconnect(self, stall_timeout_sec: float = 2.8) -> bool:
        """Detect USB hot-unplug, sleep/wake stall, or dead PortAudio stream."""
        if not self._running:
            return False
        if self._in_stream is None or self._out_stream is None:
            return True
        if not self._in_stream.active or not self._out_stream.active:
            return True
        if self._last_cb_monotonic > 0.0 and (time.monotonic() - self._last_cb_monotonic) > stall_timeout_sec:
            return True
        return False

    def start_test_recording(
        self,
        seconds: float = 5.0,
        on_complete: Callable[[np.ndarray], None] | None = None,
    ) -> None:
        """Record `seconds` of the final processed audio so the user can replay their exact Discord sound."""
        self._rec_chunks = []
        self._rec_collected = 0
        self._rec_target_samples = int(self.sample_rate * max(seconds, 1.0))
        self._rec_callback = on_complete
        self._rec_active = True

    def play_test_recording(
        self,
        monitor_dev: AudioDeviceInfo | None = None,
        on_done: Callable[[], None] | None = None,
    ) -> bool:
        """Play the last captured 5s processed test clip asynchronously on the user's headphones."""
        if self.last_test_recording is None or self.last_test_recording.size == 0 or sd is None:
            return False
        clip = self.last_test_recording.copy()
        dev_idx = monitor_dev.index if monitor_dev is not None else (
            self._monitor_dev.index if self._monitor_dev is not None else None
        )

        def _worker() -> None:
            try:
                stereo = np.stack([clip, clip], axis=1)
                sd.play(stereo, samplerate=self.sample_rate, device=dev_idx, blocking=True)
            except Exception:
                pass
            finally:
                if on_done is not None:
                    on_done()

        threading.Thread(target=_worker, daemon=True, name="penoisa-replay").start()
        return True

    def update_profile(self, profile: PeripheralProfile) -> None:
        with self._lock:
            self.pipeline.update_profile(profile)

    def reset_tone_profile(self) -> None:
        with self._lock:
            self.pipeline.reset_tone_profile()

    def set_monitor(self, enabled: bool, gain_db: float = -6.0) -> None:
        self._monitor_enabled = bool(enabled)
        self._monitor_gain = float(10.0 ** (gain_db / 20.0))
        if not enabled:
            self._mon_queue.clear()

    def start_voice_calibration(
        self,
        seconds: float = 4.0,
        on_complete: Callable[[VoiceprintCalibration], None] | None = None,
    ) -> None:
        """Capture `seconds` of the user's speech to build a personal voiceprint for target-speaker isolation."""
        self._vcal_chunks = []
        self._vcal_collected = 0
        self._vcal_target_samples = int(self.sample_rate * max(seconds, 1.5))
        self._vcal_callback = on_complete
        self._vcal_active = True

    def _finish_voice_calibration_async(
        self, raw_audio: np.ndarray, cb: Callable[[VoiceprintCalibration], None] | None
    ) -> None:
        def _worker() -> None:
            vp = analyze_user_voice(raw_audio, sample_rate=self.sample_rate)
            if cb is not None:
                cb(vp)

        threading.Thread(target=_worker, daemon=True, name="penoisa-voice-cal").start()

    def start_calibration(
        self,
        seconds: float = 3.0,
        on_complete: Callable[[NoiseCalibration], None] | None = None,
    ) -> None:
        """Capture `seconds` of raw mic audio from the live stream to learn the room/mic profile."""
        self._cal_chunks = []
        self._cal_collected = 0
        self._cal_target_samples = int(self.sample_rate * max(seconds, 1.0))
        self._cal_callback = on_complete
        self._cal_active = True

    def _finish_calibration_async(self, raw_audio: np.ndarray, cb: Callable[[NoiseCalibration], None] | None) -> None:
        def _worker() -> None:
            cal = analyze_room_noise(raw_audio, sample_rate=self.sample_rate)
            if cb is not None:
                cb(cal)

        threading.Thread(target=_worker, daemon=True, name="penoisa-calibration").start()

    def _input_callback(self, indata: np.ndarray, frames: int, time_info, status) -> None:
        self._last_cb_monotonic = time.monotonic()
        if status:
            self._stream_error_count += 1
        # Downmix multi-channel microphone to mono float32
        if indata.ndim == 2 and indata.shape[1] > 1:
            mono = np.mean(indata, axis=1, dtype=np.float32)
        else:
            mono = indata[:, 0].astype(np.float32, copy=True) if indata.ndim == 2 else indata.astype(np.float32, copy=True)

        # Capture raw samples if room calibration is running
        if self._cal_active:
            self._cal_chunks.append(mono.copy())
            self._cal_collected += mono.size
            if self._cal_collected >= self._cal_target_samples:
                self._cal_active = False
                captured = np.concatenate(self._cal_chunks)
                cb = self._cal_callback
                self._cal_chunks = []
                self._cal_callback = None
                self._finish_calibration_async(captured, cb)

        # Capture denoised speech if personal voiceprint calibration is running
        if self._vcal_active:
            self._vcal_chunks.append(mono.copy())
            self._vcal_collected += mono.size
            if self._vcal_collected >= self._vcal_target_samples:
                self._vcal_active = False
                captured = np.concatenate(self._vcal_chunks)
                cb = self._vcal_callback
                self._vcal_chunks = []
                self._vcal_callback = None
                self._finish_voice_calibration_async(captured, cb)

        # Read far-end speaker loopback for AEC (disabled while local self-monitor is on to avoid self-cancellation)
        far_end = None
        if self._loopback.is_running and not self._monitor_enabled:
            far_end = self._loopback.read_block(mono.size)

        with self._lock:
            processed = self.pipeline.process_block(mono, far_end=far_end)

        # Capture processed clip if 5s quick voice test is active
        if self._rec_active:
            self._rec_chunks.append(processed.copy())
            self._rec_collected += processed.size
            if self._rec_collected >= self._rec_target_samples:
                self._rec_active = False
                clip = np.concatenate(self._rec_chunks)
                self.last_test_recording = clip
                cb = self._rec_callback
                self._rec_chunks = []
                self._rec_callback = None
                if cb is not None:
                    threading.Thread(target=cb, args=(clip,), daemon=True, name="penoisa-rec-done").start()

        self._out_queue.push(processed)
        if self._monitor_enabled and self._mon_stream is not None:
            self._mon_queue.push(processed * self._monitor_gain)

    def _output_callback(self, outdata: np.ndarray, frames: int, time_info, status) -> None:
        mono = self._out_queue.pop(frames)
        if outdata.ndim == 2:
            outdata[:] = mono[:, None]
        else:
            outdata[:] = mono

    def _monitor_callback(self, outdata: np.ndarray, frames: int, time_info, status) -> None:
        if not self._monitor_enabled:
            outdata.fill(0.0)
            return
        mono = self._mon_queue.pop(frames)
        if outdata.ndim == 2:
            outdata[:] = mono[:, None]
        else:
            outdata[:] = mono

    def start(
        self,
        input_dev: AudioDeviceInfo,
        output_dev: AudioDeviceInfo,
        monitor_dev: AudioDeviceInfo | None = None,
    ) -> None:
        if sd is None:
            raise RuntimeError(
                f"PortAudio (libportaudio2) não disponível: {PORTAUDIO_ERROR}. "
                "No Linux/WSL, instale com: sudo apt install libportaudio2"
            )
        self.stop()
        self.last_error = ""
        self._input_dev = input_dev
        self._output_dev = output_dev
        self._monitor_dev = monitor_dev

        # Preload active neural denoiser off the real-time audio callback thread
        self.pipeline.preload()
        self.pipeline.reset()
        self._out_queue.clear()
        self._mon_queue.clear()

        in_channels = min(max(input_dev.max_input_channels, 1), 2)
        out_channels = min(max(output_dev.max_output_channels, 1), 2)

        try:
            self._out_stream = sd.OutputStream(
                device=output_dev.index,
                samplerate=self.sample_rate,
                blocksize=self.block_size,
                channels=out_channels,
                dtype="float32",
                latency="low",
                callback=self._output_callback,
            )

            if monitor_dev is not None and monitor_dev.index != output_dev.index:
                mon_channels = min(max(monitor_dev.max_output_channels, 1), 2)
                try:
                    self._mon_stream = sd.OutputStream(
                        device=monitor_dev.index,
                        samplerate=self.sample_rate,
                        blocksize=self.block_size,
                        channels=mon_channels,
                        dtype="float32",
                        latency="low",
                        callback=self._monitor_callback,
                    )
                except Exception:
                    self._mon_stream = None

            self._in_stream = sd.InputStream(
                device=input_dev.index,
                samplerate=self.sample_rate,
                blocksize=self.block_size,
                channels=in_channels,
                dtype="float32",
                latency="low",
                callback=self._input_callback,
            )

            self._out_stream.start()
            if self._mon_stream is not None:
                self._mon_stream.start()
            self._in_stream.start()
            # Start WASAPI speaker loopback AFTER mic stream and flush any startup backlog
            # so far-end reference is strictly synchronized with live mic capture (causal AEC).
            if WASAPI_LOOPBACK_AVAILABLE:
                spk_name = monitor_dev.name if monitor_dev is not None else ""
                self._loopback.start(speaker_name=spk_name)
                self._loopback.flush()
            self._last_cb_monotonic = time.monotonic()
            self._stream_error_count = 0
            self._running = True
        except Exception as exc:
            self.last_error = str(exc)
            self.stop()
            raise

    def stop(self) -> None:
        self._running = False
        self._cal_active = False
        self._vcal_active = False
        self._rec_active = False
        self._last_cb_monotonic = 0.0
        self._loopback.stop()
        for stream_attr in ("_in_stream", "_out_stream", "_mon_stream"):
            stream = getattr(self, stream_attr, None)
            if stream is not None:
                try:
                    stream.stop()
                except Exception:
                    pass
                try:
                    stream.close()
                except Exception:
                    pass
                setattr(self, stream_attr, None)
        self._out_queue.clear()
        self._mon_queue.clear()

    def estimated_latency_ms(self) -> float:
        total_ms = 0.0
        if self._in_stream is not None:
            total_ms += float(self._in_stream.latency) * 1000.0
        if self._out_stream is not None:
            total_ms += float(self._out_stream.latency) * 1000.0
        # Algorithmic lookahead of active denoiser + Studio Voice Restorer STFT
        backend = self.pipeline.profile.denoiser.backend
        if not self.pipeline.profile.bypass:
            if backend == "deepfilternet3":
                total_ms += 10.7
            elif backend == "rnnoise":
                total_ms += 10.0
            se = self.pipeline.profile.studio_enhancer
            if se.enabled and (se.dereverb_amount > 0.01 or se.tone_match_amount > 0.01):
                total_ms += 5.3
        return total_ms
