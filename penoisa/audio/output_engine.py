"""Stereo WASAPI Shared-Mode output engine for system music/media enhancement."""

from __future__ import annotations

import collections
import threading

import numpy as np

from penoisa.audio.devices import PORTAUDIO_ERROR, AudioDeviceInfo, sd
from penoisa.config import OutputProfile
from penoisa.dsp.output_pipeline import OutputPipeline
from penoisa.dsp.pipeline import PipelineMetrics


class _StereoRingQueue:
    """Thread-safe stereo (N, 2) ring queue with drift/overrun cap."""

    def __init__(self, max_frames: int = 2400) -> None:
        self._buf = collections.deque()
        self._frames = 0
        self._max_frames = max_frames
        self._lock = threading.Lock()

    def clear(self) -> None:
        with self._lock:
            self._buf.clear()
            self._frames = 0

    def push(self, block: np.ndarray) -> None:
        arr = np.asarray(block, dtype=np.float32)
        if arr.ndim == 1:
            arr = np.stack([arr, arr], axis=1)
        with self._lock:
            self._buf.append(arr)
            self._frames += arr.shape[0]
            while self._frames > self._max_frames and len(self._buf) > 1:
                dropped = self._buf.popleft()
                self._frames -= dropped.shape[0]

    def pop(self, n: int) -> np.ndarray:
        with self._lock:
            if self._frames < n:
                if self._frames == 0:
                    return np.zeros((n, 2), dtype=np.float32)
                avail = np.vstack(list(self._buf))
                self._buf.clear()
                self._frames = 0
                out = np.zeros((n, 2), dtype=np.float32)
                out[: avail.shape[0]] = avail
                return out
            chunks = []
            need = n
            while need > 0 and self._buf:
                head = self._buf[0]
                if head.shape[0] <= need:
                    chunks.append(self._buf.popleft())
                    need -= head.shape[0]
                    self._frames -= head.shape[0]
                else:
                    chunks.append(head[:need])
                    self._buf[0] = head[need:]
                    self._frames -= need
                    need = 0
            return chunks[0] if len(chunks) == 1 else np.vstack(chunks)


class PenoisaOutputEngine:
    """Routes Virtual Capture (Spotify/System/Discord) -> OutputPipeline -> Physical Speakers/Headphones."""

    def __init__(
        self,
        profile: OutputProfile,
        sample_rate: int = 48000,
        block_size: int = 480,
    ) -> None:
        self.sample_rate = sample_rate
        self.block_size = block_size
        self.pipeline = OutputPipeline(profile=profile, sample_rate=sample_rate)
        self._in_stream: sd.InputStream | None = None
        self._out_stream: sd.OutputStream | None = None
        self._queue = _StereoRingQueue(max_frames=block_size * 5)
        self._lock = threading.Lock()
        self._running = False
        self.last_error = ""

    @property
    def is_running(self) -> bool:
        return self._running

    @property
    def metrics(self) -> PipelineMetrics:
        return self.pipeline.metrics

    def update_profile(self, profile: OutputProfile) -> None:
        with self._lock:
            self.pipeline.update_profile(profile)

    def _in_cb(self, indata: np.ndarray, frames: int, time_info, status) -> None:
        if indata.ndim == 1:
            stereo = np.stack([indata, indata], axis=1).astype(np.float32, copy=True)
        elif indata.shape[1] == 1:
            stereo = np.repeat(indata.astype(np.float32, copy=True), 2, axis=1)
        else:
            stereo = indata[:, :2].astype(np.float32, copy=True)
        with self._lock:
            out = self.pipeline.process_block(stereo)
        self._queue.push(out)

    def _out_cb(self, outdata: np.ndarray, frames: int, time_info, status) -> None:
        block = self._queue.pop(frames)
        if outdata.ndim == 2 and outdata.shape[1] >= 2:
            outdata[:, :2] = block
            if outdata.shape[1] > 2:
                outdata[:, 2:] = 0.0
        elif outdata.ndim == 2:
            outdata[:, 0] = 0.5 * (block[:, 0] + block[:, 1])
        else:
            outdata[:] = 0.5 * (block[:, 0] + block[:, 1])

    def start(self, capture_dev: AudioDeviceInfo, playback_dev: AudioDeviceInfo) -> None:
        if sd is None:
            raise RuntimeError(
                f"PortAudio (libportaudio2) não disponível: {PORTAUDIO_ERROR}. "
                "No Linux/WSL, instale com: sudo apt install libportaudio2"
            )
        self.stop()
        self.last_error = ""
        self.pipeline.reset()
        self._queue.clear()

        in_ch = min(max(capture_dev.max_input_channels, 1), 2)
        out_ch = min(max(playback_dev.max_output_channels, 1), 2)
        try:
            self._out_stream = sd.OutputStream(
                device=playback_dev.index,
                samplerate=self.sample_rate,
                blocksize=self.block_size,
                channels=out_ch,
                dtype="float32",
                latency="low",
                callback=self._out_cb,
            )
            self._in_stream = sd.InputStream(
                device=capture_dev.index,
                samplerate=self.sample_rate,
                blocksize=self.block_size,
                channels=in_ch,
                dtype="float32",
                latency="low",
                callback=self._in_cb,
            )
            self._out_stream.start()
            self._in_stream.start()
            self._running = True
        except Exception as exc:
            self.last_error = str(exc)
            self.stop()
            raise

    def stop(self) -> None:
        self._running = False
        for attr in ("_in_stream", "_out_stream"):
            s = getattr(self, attr, None)
            if s is not None:
                try:
                    s.stop()
                except Exception:
                    pass
                try:
                    s.close()
                except Exception:
                    pass
                setattr(self, attr, None)
        self._queue.clear()
