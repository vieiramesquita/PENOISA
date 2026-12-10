"""Windows WASAPI Loopback reference capture for Acoustic Echo Cancellation (AEC)."""

from __future__ import annotations

import collections
import threading
import time

import numpy as np

from penoisa.platform_info import is_windows

try:
    import pyaudiowpatch as _pyaudio
    WASAPI_LOOPBACK_AVAILABLE = is_windows()
except Exception:
    _pyaudio = None
    WASAPI_LOOPBACK_AVAILABLE = False


class WasapiLoopbackCapture:
    """Silently captures system speaker/headphone output on Windows via WASAPI Loopback.

    Provides the far-end reference signal for PENOISA's Acoustic Echo Canceller so Discord voices,
    music, or game audio bleeding into the microphone can be canceled in real time.
    """

    def __init__(self, sample_rate: int = 48000, block_size: int = 480) -> None:
        self.sample_rate = sample_rate
        self.block_size = block_size
        self._pa = None
        self._stream = None
        self._buf: collections.deque[np.ndarray] = collections.deque()
        self._buffered = 0
        # Keep latency razor-tight (~20 ms max) so far_end NEVER lags behind mic echo (causal AEC!)
        self._max_samples = block_size * 2
        self._lock = threading.Lock()
        self._last_cb_time = 0.0
        self._running = False
        self.device_name: str = ""
        self.last_error: str = ""

    def flush(self) -> None:
        """Discard queued loopback backlog so far-end stays time-aligned with live mic capture."""
        with self._lock:
            self._buf.clear()
            self._buffered = 0

    @property
    def is_running(self) -> bool:
        return self._running

    def _find_loopback_device(self, pa, target_name: str = ""):
        wasapi_info = pa.get_host_api_info_by_type(_pyaudio.paWASAPI)
        default_spk = pa.get_device_info_by_index(wasapi_info["defaultOutputDevice"])
        wanted = (target_name or default_spk["name"]).lower()

        best = None
        fallback = None
        for lb in pa.get_loopback_device_info_generator():
            lb_name = lb["name"].lower()
            if wanted and (wanted in lb_name or lb_name.replace(" [loopback]", "") in wanted):
                best = lb
                break
            if default_spk["name"].lower() in lb_name:
                fallback = lb
            elif fallback is None:
                fallback = lb
        return best or fallback

    def start(self, speaker_name: str = "") -> bool:
        self.stop()
        self.last_error = ""
        if not WASAPI_LOOPBACK_AVAILABLE or _pyaudio is None:
            self.last_error = "pyaudiowpatch indisponível"
            return False

        try:
            self._pa = _pyaudio.PyAudio()
            lb_dev = self._find_loopback_device(self._pa, speaker_name)
            if lb_dev is None:
                self.last_error = "Nenhum dispositivo WASAPI Loopback encontrado"
                self.stop()
                return False

            dev_sr = int(round(lb_dev["defaultSampleRate"]))
            dev_ch = max(int(lb_dev["maxInputChannels"]), 1)
            self.device_name = str(lb_dev["name"])

            def _callback(in_data, frame_count, time_info, status):
                arr = np.frombuffer(in_data, dtype=np.float32)
                if dev_ch > 1:
                    mono = np.mean(arr.reshape(-1, dev_ch), axis=1, dtype=np.float32)
                else:
                    mono = arr.copy()
                if dev_sr != self.sample_rate and mono.size > 1:
                    # Lightweight linear resample if speaker is 44.1 kHz
                    target_n = max(int(round(mono.size * self.sample_rate / dev_sr)), 1)
                    xp = np.linspace(0.0, 1.0, mono.size, dtype=np.float32)
                    x = np.linspace(0.0, 1.0, target_n, dtype=np.float32)
                    mono = np.interp(x, xp, mono).astype(np.float32)

                with self._lock:
                    self._buf.append(mono)
                    self._buffered += mono.size
                    self._last_cb_time = time.monotonic()
                    while self._buffered > self._max_samples and len(self._buf) > 1:
                        dropped = self._buf.popleft()
                        self._buffered -= dropped.size
                return (None, _pyaudio.paContinue)

            self._stream = self._pa.open(
                format=_pyaudio.paFloat32,
                channels=dev_ch,
                rate=dev_sr,
                input=True,
                input_device_index=int(lb_dev["index"]),
                frames_per_buffer=self.block_size,
                stream_callback=_callback,
            )
            self._stream.start_stream()
            self._running = True
            return True
        except Exception as exc:
            self.last_error = str(exc)
            self.stop()
            return False

    def read_block(self, n: int) -> np.ndarray:
        """Read n mono samples of current speaker output (returns zeros when speakers are silent)."""
        if not self._running:
            return np.zeros(n, dtype=np.float32)

        with self._lock:
            # WASAPI loopback pauses callbacks when Windows audio output is completely idle
            if self._buffered == 0 or (time.monotonic() - self._last_cb_time) > 0.18:
                self._buf.clear()
                self._buffered = 0
                return np.zeros(n, dtype=np.float32)

            # Drop stale oldest audio if loopback clock ran ahead of mic clock (> 1.5 blocks),
            # keeping far_end tightly synchronized with the newest speaker output.
            max_keep = n + (n // 2)
            while self._buffered > max_keep and len(self._buf) > 1:
                excess = self._buffered - max_keep
                head = self._buf[0]
                if head.size <= excess:
                    self._buf.popleft()
                    self._buffered -= head.size
                else:
                    self._buf[0] = head[excess:]
                    self._buffered -= excess
                    break

            if self._buffered < n:
                avail = np.concatenate(list(self._buf))
                self._buf.clear()
                self._buffered = 0
                out = np.zeros(n, dtype=np.float32)
                out[: avail.size] = avail
                return out

            chunks = []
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

    def stop(self) -> None:
        self._running = False
        if self._stream is not None:
            try:
                self._stream.stop_stream()
            except Exception:
                pass
            try:
                self._stream.close()
            except Exception:
                pass
            self._stream = None
        if self._pa is not None:
            try:
                self._pa.terminate()
            except Exception:
                pass
            self._pa = None
        with self._lock:
            self._buf.clear()
            self._buffered = 0
