"""Pluggable real-time 48 kHz noise suppression backends for PENOISA."""

from __future__ import annotations

import threading
from abc import ABC, abstractmethod

import numpy as np

from penoisa.config import DenoiserSettings, NoiseCalibration

try:
    import deepfilter_stream as _dfs
except Exception:
    _dfs = None

try:
    import pyrnnoise as _pyrnnoise
except Exception:
    _pyrnnoise = None


class BaseDenoiser(ABC):
    """Interface for stateful, frame-accurate streaming denoisers."""

    name: str = "base"

    def __init__(self, sample_rate: int = 48000) -> None:
        self.sample_rate = sample_rate
        self.last_vad_prob: float | None = None

    @abstractmethod
    def process(self, audio: np.ndarray, cfg: DenoiserSettings) -> np.ndarray:
        """Process mono float32 block and return mono float32 of identical length."""

    def reset(self) -> None:
        self.last_vad_prob = None


class SpectralPreCleaner:
    """Overlap-add (50% Hann, 512-pt FFT) stationary noise floor reducer using learned room profile."""

    def __init__(self, n_fft: int = 512) -> None:
        self.n_fft = n_fft
        self.hop = n_fft // 2
        # Exact COLA sqrt-Hann analysis + synthesis window (eliminates frame-edge buzz)
        self._win = np.sqrt(np.hanning(n_fft + 1)[:-1]).astype(np.float32)
        self._in_buf = np.zeros(0, dtype=np.float32)
        self._prev_frame = np.zeros(self.hop, dtype=np.float32)
        self._ola_tail = np.zeros(self.hop, dtype=np.float32)
        self._out_buf = np.zeros(0, dtype=np.float32)
        self._noise_mag: np.ndarray | None = None
        self._prev_gain = np.ones(n_fft // 2 + 1, dtype=np.float32)

    def set_noise_profile(self, spectral_noise_mag: list[float]) -> None:
        if len(spectral_noise_mag) == self.n_fft // 2 + 1:
            self._noise_mag = np.asarray(spectral_noise_mag, dtype=np.float32)
        else:
            self._noise_mag = None

    def reset(self) -> None:
        self._in_buf = np.zeros(0, dtype=np.float32)
        self._prev_frame.fill(0.0)
        self._ola_tail.fill(0.0)
        self._out_buf = np.zeros(0, dtype=np.float32)
        self._prev_gain.fill(1.0)

    def process(self, audio: np.ndarray, strength: float = 0.45) -> np.ndarray:
        if self._noise_mag is None or strength <= 0.01 or audio.size == 0:
            return audio

        n = audio.size
        self._in_buf = np.concatenate([self._in_buf, audio.astype(np.float32, copy=False)])
        out_chunks: list[np.ndarray] = []

        # Conservative Wiener-like attenuation so we preserve 100% of voice harmonics
        alpha = 0.8 + 1.4 * float(np.clip(strength, 0.0, 1.0))
        floor_gain = 1.0 - 0.72 * float(np.clip(strength, 0.0, 1.0))

        while self._in_buf.size >= self.hop:
            cur = self._in_buf[: self.hop]
            self._in_buf = self._in_buf[self.hop :]
            frame = np.concatenate([self._prev_frame, cur])
            self._prev_frame = cur

            spec = np.fft.rfft(frame * self._win)
            mag = np.abs(spec) + 1e-8
            snr_post = (mag / (self._noise_mag + 1e-8)) ** 2
            gain = np.clip(1.0 - alpha / (snr_post + 1e-6), floor_gain, 1.0)
            # Smooth temporal gain to avoid musical noise artifacts
            gain = 0.55 * self._prev_gain + 0.45 * gain
            self._prev_gain = gain

            clean_frame = np.fft.irfft(spec * gain, n=self.n_fft).astype(np.float32) * self._win
            hop_out = self._ola_tail + clean_frame[: self.hop]
            self._ola_tail = clean_frame[self.hop :]
            out_chunks.append(hop_out)

        if out_chunks:
            self._out_buf = np.concatenate([self._out_buf, *out_chunks])

        if self._out_buf.size < n:
            pad = np.zeros(n - self._out_buf.size, dtype=np.float32)
            out = np.concatenate([pad, self._out_buf])
            self._out_buf = np.zeros(0, dtype=np.float32)
            return out

        out = self._out_buf[:n]
        self._out_buf = self._out_buf[n:]
        return out


class SpectralGateDenoiser(BaseDenoiser):
    """Zero-ML adaptive spectral gate denoiser (ultra-low CPU fallback / offline option)."""

    name = "spectral_gate"

    def __init__(self, sample_rate: int = 48000, n_fft: int = 512) -> None:
        super().__init__(sample_rate)
        self.n_fft = n_fft
        self.hop = n_fft // 2
        # Exact COLA sqrt-Hann analysis + synthesis window (eliminates frame-edge buzz)
        self._win = np.sqrt(np.hanning(n_fft + 1)[:-1]).astype(np.float32)
        self._in_buf = np.zeros(0, dtype=np.float32)
        self._prev_frame = np.zeros(self.hop, dtype=np.float32)
        self._ola_tail = np.zeros(self.hop, dtype=np.float32)
        self._out_buf = np.zeros(0, dtype=np.float32)
        self._noise_est: np.ndarray | None = None
        self._prev_gain = np.ones(n_fft // 2 + 1, dtype=np.float32)

    def reset(self) -> None:
        super().reset()
        self._in_buf = np.zeros(0, dtype=np.float32)
        self._prev_frame.fill(0.0)
        self._ola_tail.fill(0.0)
        self._out_buf = np.zeros(0, dtype=np.float32)
        self._noise_est = None
        self._prev_gain.fill(1.0)

    def process(self, audio: np.ndarray, cfg: DenoiserSettings) -> np.ndarray:
        n = audio.size
        if n == 0 or cfg.strength <= 0.01:
            return audio

        self._in_buf = np.concatenate([self._in_buf, audio.astype(np.float32, copy=False)])
        out_chunks: list[np.ndarray] = []
        strength = float(np.clip(cfg.strength, 0.0, 1.0))
        floor_gain = 1.0 - 0.92 * strength

        while self._in_buf.size >= self.hop:
            cur = self._in_buf[: self.hop]
            self._in_buf = self._in_buf[self.hop :]
            frame = np.concatenate([self._prev_frame, cur])
            self._prev_frame = cur

            spec = np.fft.rfft(frame * self._win)
            mag = np.abs(spec) + 1e-8

            # Level-independent minimum-statistics tracker for stationary background noise
            if self._noise_est is None:
                self._noise_est = mag.copy()
            else:
                # Track downward quickly; adapt upward slowly only when close to stationary floor
                down_mask = mag < self._noise_est
                stationary_mask = (~down_mask) & (mag < self._noise_est * 2.8)
                self._noise_est = np.where(
                    down_mask,
                    0.82 * self._noise_est + 0.18 * mag,
                    np.where(stationary_mask, 0.94 * self._noise_est + 0.06 * mag, self._noise_est * 1.001),
                )

            snr = mag / (self._noise_est + 1e-8)
            gain = np.clip((snr - (1.0 + 1.5 * strength)) / (snr + 1e-6), floor_gain, 1.0)
            gain = 0.5 * self._prev_gain + 0.5 * gain
            self._prev_gain = gain

            clean = np.fft.irfft(spec * gain, n=self.n_fft).astype(np.float32) * self._win
            out_chunks.append(self._ola_tail + clean[: self.hop])
            self._ola_tail = clean[self.hop :]

        if out_chunks:
            self._out_buf = np.concatenate([self._out_buf, *out_chunks])

        if self._out_buf.size < n:
            pad = np.zeros(n - self._out_buf.size, dtype=np.float32)
            out = np.concatenate([pad, self._out_buf])
            self._out_buf = np.zeros(0, dtype=np.float32)
            return out

        out = self._out_buf[:n]
        self._out_buf = self._out_buf[n:]
        return out


class RNNoiseDenoiser(BaseDenoiser):
    """Ultra-lightweight 48 kHz RNNoise streaming denoiser with built-in neural VAD."""

    name = "rnnoise"
    FRAME_SIZE = 480  # 10 ms at 48 kHz

    def __init__(self, sample_rate: int = 48000) -> None:
        super().__init__(sample_rate)
        if _pyrnnoise is None:
            raise RuntimeError("pyrnnoise is not installed")
        self._rn = _pyrnnoise.RNNoise(sample_rate)
        self._in_buf = np.zeros(0, dtype=np.float32)
        self._out_buf = np.zeros(0, dtype=np.float32)
        self._dry_buf = np.zeros(0, dtype=np.float32)

    def reset(self) -> None:
        super().reset()
        self._rn.reset()
        self._in_buf = np.zeros(0, dtype=np.float32)
        self._out_buf = np.zeros(0, dtype=np.float32)
        self._dry_buf = np.zeros(0, dtype=np.float32)

    def process(self, audio: np.ndarray, cfg: DenoiserSettings) -> np.ndarray:
        n = audio.size
        if n == 0:
            return audio

        x = audio.astype(np.float32, copy=False)
        self._in_buf = np.concatenate([self._in_buf, x])
        self._dry_buf = np.concatenate([self._dry_buf, x])

        wet_chunks: list[np.ndarray] = []
        vad_vals: list[float] = []

        while self._in_buf.size >= self.FRAME_SIZE:
            frame = self._in_buf[: self.FRAME_SIZE]
            self._in_buf = self._in_buf[self.FRAME_SIZE :]
            pcm = np.clip(frame * 32767.0, -32768.0, 32767.0).astype(np.int16)[None, :]
            for prob, denoised in self._rn.denoise_chunk(pcm):
                vad_vals.append(float(np.mean(prob)))
                wet_chunks.append(denoised[0].astype(np.float32) / 32768.0)

        if vad_vals:
            self.last_vad_prob = float(np.mean(vad_vals))
        if wet_chunks:
            self._out_buf = np.concatenate([self._out_buf, *wet_chunks])

        if self._out_buf.size < n:
            pad = np.zeros(n - self._out_buf.size, dtype=np.float32)
            wet = np.concatenate([pad, self._out_buf])
            self._out_buf = np.zeros(0, dtype=np.float32)
        else:
            wet = self._out_buf[:n]
            self._out_buf = self._out_buf[n:]

        if self._dry_buf.size >= n:
            dry = self._dry_buf[:n]
            self._dry_buf = self._dry_buf[n:]
        else:
            dry = x

        strength = float(np.clip(cfg.strength, 0.0, 1.0))
        return (1.0 - strength) * dry + strength * wet


class DeepFilterNet3Denoiser(BaseDenoiser):
    """State-of-the-art 48 kHz DeepFilterNet3 running purely on CPU via ONNX Runtime.

    Maintains a fixed 1-frame (512-sample) output priming cushion so 480-sample callbacks
    never suffer mid-word zero-insertion or sample drops, and phase-aligns the dry delay line
    to the exact measured 1536-sample algorithmic lookahead to prevent slapback echo.
    """

    name = "deepfilternet3"
    ALGORITHMIC_LAG_SAMPLES = 1536  # Measured exact lag of deepfilter-stream at 48 kHz (32.0 ms)
    INTERNAL_HOP = 512
    _shared_model = None
    _model_lock = threading.Lock()

    def __init__(self, sample_rate: int = 48000, atten_lim_db: float = 40.0) -> None:
        super().__init__(sample_rate)
        if _dfs is None:
            raise RuntimeError("deepfilter-stream is not installed")
        self._model = self._get_or_load_model()
        self._atten_lim_db = float(atten_lim_db)
        self._stream = self._model.new_stream(atten_lim_db=self._atten_lim_db)
        self._out_buf = np.zeros(0, dtype=np.float32)
        self._dry_delay_samples = self.ALGORITHMIC_LAG_SAMPLES + self.INTERNAL_HOP
        self._dry_buf = np.zeros(self._dry_delay_samples, dtype=np.float32)
        self._primed = False

    @classmethod
    def _get_or_load_model(cls):
        with cls._model_lock:
            if cls._shared_model is None:
                cls._shared_model = _dfs.DeepFilterModel(
                    intra_op_num_threads=2,
                    inter_op_num_threads=1,
                )
            return cls._shared_model

    def reset(self) -> None:
        super().reset()
        self._stream = self._model.new_stream(atten_lim_db=self._atten_lim_db)
        self._out_buf = np.zeros(0, dtype=np.float32)
        self._dry_buf = np.zeros(self._dry_delay_samples, dtype=np.float32)
        self._primed = False

    def process(self, audio: np.ndarray, cfg: DenoiserSettings) -> np.ndarray:
        n = audio.size
        if n == 0:
            return audio

        # Re-create stream only if attenuation limit changed noticeably
        if abs(cfg.atten_lim_db - self._atten_lim_db) >= 2.0:
            self._atten_lim_db = float(cfg.atten_lim_db)
            self._stream = self._model.new_stream(atten_lim_db=self._atten_lim_db)
            self._out_buf = np.zeros(0, dtype=np.float32)
            self._dry_buf = np.zeros(self._dry_delay_samples, dtype=np.float32)
            self._primed = False

        x = audio.astype(np.float32, copy=False)

        # Keep dry signal aligned to exact DF3 algorithmic lag + priming cushion
        self._dry_buf = np.concatenate([self._dry_buf, x])
        dry = self._dry_buf[:n]
        self._dry_buf = self._dry_buf[n:]

        enhanced = self._stream.process(x, sr=self.sample_rate)
        if enhanced is not None and enhanced.size > 0:
            self._out_buf = np.concatenate([self._out_buf, enhanced.astype(np.float32, copy=False)])

        # Prime with 1 full internal hop (512 samples) so 480-sample pulls never hit underflow
        if not self._primed:
            if self._out_buf.size >= n + self.INTERNAL_HOP:
                self._primed = True
            else:
                return np.zeros(n, dtype=np.float32)

        if self._out_buf.size < n:
            pad_len = n - self._out_buf.size
            wet = np.concatenate([self._out_buf, np.zeros(pad_len, dtype=np.float32)])
            self._out_buf = np.zeros(0, dtype=np.float32)
        else:
            wet = self._out_buf[:n]
            self._out_buf = self._out_buf[n:]

        # Pure wet bypass avoids any residual phase comb/echo at default full strength
        strength = float(np.clip(cfg.strength, 0.0, 1.0))
        if strength >= 0.99:
            return wet
        return (1.0 - strength) * dry + strength * wet


class DenoiserManager:
    """Manages active denoiser backend switching, calibration pre-cleaning, and safe fallbacks."""

    def __init__(self, sample_rate: int = 48000) -> None:
        self.sample_rate = sample_rate
        self._precleaner = SpectralPreCleaner(n_fft=512)
        self._backends: dict[str, BaseDenoiser] = {}
        self._active_name: str = "off"
        self._last_error: str = ""
        self.last_vad_prob: float | None = None

    @property
    def last_error(self) -> str:
        return self._last_error

    @staticmethod
    def available_backends() -> list[str]:
        avail = []
        if _dfs is not None:
            avail.append("deepfilternet3")
        if _pyrnnoise is not None:
            avail.append("rnnoise")
        avail.extend(["spectral_gate", "off"])
        return avail

    def apply_calibration(self, calibration: NoiseCalibration) -> None:
        if calibration.calibrated and calibration.spectral_noise_mag:
            self._precleaner.set_noise_profile(calibration.spectral_noise_mag)
        else:
            self._precleaner.set_noise_profile([])

    def preload(self, backend: str) -> None:
        """Eagerly load a backend (e.g. DeepFilterNet3 ONNX) off the audio callback thread."""
        self._get_backend(backend)

    def _get_backend(self, name: str) -> BaseDenoiser | None:
        if name == "off":
            return None
        if name in self._backends:
            return self._backends[name]
        try:
            if name == "deepfilternet3":
                inst = DeepFilterNet3Denoiser(sample_rate=self.sample_rate)
            elif name == "rnnoise":
                inst = RNNoiseDenoiser(sample_rate=self.sample_rate)
            elif name == "spectral_gate":
                inst = SpectralGateDenoiser(sample_rate=self.sample_rate)
            else:
                return None
            self._backends[name] = inst
            self._last_error = ""
            return inst
        except Exception as exc:
            self._last_error = f"Fallback ({name} falhou: {exc})"
            if name != "spectral_gate":
                return self._get_backend("spectral_gate")
            return None

    def reset(self) -> None:
        self._precleaner.reset()
        for b in self._backends.values():
            b.reset()
        self.last_vad_prob = None

    def process(
        self,
        audio: np.ndarray,
        cfg: DenoiserSettings,
        calibration: NoiseCalibration | None = None,
    ) -> np.ndarray:
        x = audio
        if (
            cfg.use_spectral_preclean
            and calibration is not None
            and calibration.calibrated
            and calibration.spectral_noise_mag
            and cfg.backend != "off"
        ):
            x = self._precleaner.process(x, strength=cfg.spectral_preclean_strength)

        if cfg.backend == "off" or cfg.strength <= 0.005:
            self.last_vad_prob = None
            return x

        if cfg.backend != self._active_name:
            self._active_name = cfg.backend
            backend = self._get_backend(cfg.backend)
            if backend is not None:
                backend.reset()
        else:
            backend = self._get_backend(cfg.backend)

        if backend is None:
            self.last_vad_prob = None
            return x

        out = backend.process(x, cfg)
        self.last_vad_prob = backend.last_vad_prob
        return out
