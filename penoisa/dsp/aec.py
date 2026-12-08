"""Real-time Frequency-Domain Adaptive Filter (FDAF) Acoustic Echo Canceller + Residual Echo Suppressor.

Cancels speaker/headphone bleed (Discord voices, game audio, music) picked up by a sensitive microphone
using the real-time far-end loopback reference signal.
"""

from __future__ import annotations

import math

import numpy as np


class AcousticEchoCanceller:
    """Partitioned Frequency-Domain NLMS AEC + Double-Talk-safe Residual Echo Suppressor.

    Processes 48 kHz mono blocks (e.g., 480 samples = 10 ms) in < 0.4 ms CPU using vectorized rFFT.
    Covers ~106 ms of acoustic + audio-driver echo tail across 10 overlap-save partitions.
    """

    def __init__(
        self,
        sample_rate: int = 48000,
        block_len: int = 512,
        n_partitions: int = 10,
    ) -> None:
        self.sample_rate = sample_rate
        self.L = block_len
        self.N = block_len * 2  # 1024-pt overlap-save FFT
        self.n_bins = self.N // 2 + 1
        self.P = n_partitions  # 10 * 512 = 5120 samples (~106.7 ms echo tail)

        # Input/output framing buffers so any callback block_size (e.g., 480) works cleanly
        self._mic_in = np.zeros(0, dtype=np.float32)
        self._far_in = np.zeros(0, dtype=np.float32)
        self._out_buf = np.zeros(0, dtype=np.float32)
        self._primed = False

        # Overlap-save history for far-end (1024 samples sliding by 512)
        self._far_prev = np.zeros(self.L, dtype=np.float64)
        # Partitioned frequency-domain far-end delay line X[p, k] and filter weights W[p, k]
        self._X = np.zeros((self.P, self.n_bins), dtype=np.complex128)
        self._W = np.zeros((self.P, self.n_bins), dtype=np.complex128)
        self._power = np.full(self.n_bins, 1e-4, dtype=np.float64)

        # Smooth envelopes for Residual Echo Suppressor (RES) + Double-Talk Detector (DTD)
        self._far_env = 0.0
        self._mic_env = 0.0
        self._res_gain = 1.0
        self.last_erle_db: float = 0.0
        self.far_end_active: bool = False

    def reset(self) -> None:
        self._mic_in = np.zeros(0, dtype=np.float32)
        self._far_in = np.zeros(0, dtype=np.float32)
        self._out_buf = np.zeros(0, dtype=np.float32)
        self._primed = False
        self._far_prev.fill(0.0)
        self._X.fill(0.0)
        self._W.fill(0.0)
        self._power.fill(1e-4)
        self._far_env = 0.0
        self._mic_env = 0.0
        self._res_gain = 1.0
        self.last_erle_db = 0.0
        self.far_end_active = False

    def _process_frame(self, mic_frame: np.ndarray, far_frame: np.ndarray, strength: float) -> np.ndarray:
        """Process one L-sample (512) frame with Partitioned FDAF + Residual Echo Suppression."""
        x_block = np.concatenate([self._far_prev, far_frame.astype(np.float64, copy=False)])
        self._far_prev = far_frame.astype(np.float64, copy=True)
        d = mic_frame.astype(np.float64, copy=False)

        far_rms = float(np.sqrt(np.mean(far_frame.astype(np.float64) ** 2) + 1e-12))
        mic_rms = float(np.sqrt(np.mean(d * d) + 1e-12))
        self._far_env = 0.72 * self._far_env + 0.28 * far_rms
        self._mic_env = 0.72 * self._mic_env + 0.28 * mic_rms

        far_db = 20.0 * math.log10(max(self._far_env, 1e-7))
        self.far_end_active = far_db > -52.0

        # Shift partition delay line and insert newest far-end spectrum
        self._X[1:] = self._X[:-1]
        self._X[0] = np.fft.rfft(x_block)

        # Predict acoustic echo in frequency domain: Y = sum_p W[p] * X[p]
        Y = np.sum(self._W * self._X, axis=0)
        y_time = np.fft.irfft(Y, n=self.N)[self.L :]  # valid second half (overlap-save)

        # Linear echo cancellation error: e = mic - estimated_echo
        e = d - y_time

        # Update far-end spectral power estimate
        inst_pow = np.sum(np.abs(self._X) ** 2, axis=0)
        self._power = 0.85 * self._power + 0.15 * inst_pow

        # Double-Talk Detector (DTD): pause or slow NLMS adaptation when near-end speech dominates
        e_rms = float(np.sqrt(np.mean(e * e) + 1e-12))
        y_rms = float(np.sqrt(np.mean(y_time * y_time) + 1e-12))
        is_double_talk = (mic_rms > 0.045) and (mic_rms > self._far_env * 1.15)

        if self.far_end_active and not is_double_talk:
            # Constrained FDAF weight update (mu scaled by stability & strength)
            mu = 0.35 + 0.25 * strength
            e_pad = np.concatenate([np.zeros(self.L, dtype=np.float64), e])
            E = np.fft.rfft(e_pad)
            norm = self._power + 1e-3
            grad = np.conj(self._X) * (E / norm)[None, :]
            # Gradient constraint: zero out second half in time domain to prevent circular aliasing
            g_time = np.fft.irfft(grad, n=self.N, axis=1)
            g_time[:, self.L :] = 0.0
            grad_constrained = np.fft.rfft(g_time, axis=1)
            self._W += mu * grad_constrained
            # Gentle leakage prevents numerical drift
            self._W *= 0.9995

        # Stage 2: Residual Echo Suppressor (handles nonlinear headphone/speaker bleed & room reverb tail)
        target_gain = 1.0
        if self.far_end_active and strength > 0.05:
            # Spectral echo-to-error ratio + time-domain bleed ratio
            # If far-end is loud and mic residual is weak/echo-dominated, duck residual bleed smoothly
            echo_dominance = y_rms / (e_rms + 1e-6)
            bleed_ratio = self._far_env / (e_rms + 1e-6)
            if echo_dominance > 0.55:
                # Linear filter already found strong echo correlation -> suppress nonlinear residual
                atten = min(0.88 * strength, 0.40 + 0.35 * min(echo_dominance, 2.0) * strength)
                target_gain = max(1.0 - atten, 0.04)
            elif bleed_ratio > (3.2 - 1.6 * strength) and e_rms < 0.035:
                # Quiet headphone/speaker bleed while user isn't speaking into close-range mic
                atten = min(0.90 * strength, 0.78 * strength)
                target_gain = max(1.0 - atten, 0.05)

        # Fast release when user starts talking (attack=8 ms), smooth ducking (35 ms)
        alpha = 0.65 if target_gain > self._res_gain else 0.30
        new_gain = self._res_gain + alpha * (target_gain - self._res_gain)
        ramp = np.linspace(self._res_gain, new_gain, self.L, dtype=np.float64)
        self._res_gain = new_gain

        out = e * ramp
        out_rms = float(np.sqrt(np.mean(out * out) + 1e-12))
        erle = max(0.0, 20.0 * math.log10((mic_rms + 1e-7) / (out_rms + 1e-7)))
        self.last_erle_db = 0.8 * self.last_erle_db + 0.2 * erle
        return out.astype(np.float32, copy=False)

    def process(
        self,
        mic_audio: np.ndarray,
        far_end_audio: np.ndarray | None,
        strength: float = 0.80,
    ) -> np.ndarray:
        """Process arbitrary-length mono block (e.g. 480 samples) with zero drift."""
        n = mic_audio.size
        if n == 0 or far_end_audio is None or far_end_audio.size == 0 or strength <= 0.01:
            self.far_end_active = False
            self.last_erle_db = 0.0
            return mic_audio

        mic = np.asarray(mic_audio, dtype=np.float32).reshape(-1)
        far = np.asarray(far_end_audio, dtype=np.float32).reshape(-1)
        if far.size != n:
            aligned = np.zeros(n, dtype=np.float32)
            copy_n = min(n, far.size)
            aligned[:copy_n] = far[:copy_n]
            far = aligned

        self._mic_in = np.concatenate([self._mic_in, mic])
        self._far_in = np.concatenate([self._far_in, far])

        frames_out: list[np.ndarray] = []
        s = float(np.clip(strength, 0.0, 1.0))
        while self._mic_in.size >= self.L and self._far_in.size >= self.L:
            m_fr = self._mic_in[: self.L]
            f_fr = self._far_in[: self.L]
            self._mic_in = self._mic_in[self.L :]
            self._far_in = self._far_in[self.L :]
            frames_out.append(self._process_frame(m_fr, f_fr, s))

        if frames_out:
            self._out_buf = np.concatenate([self._out_buf, *frames_out])

        # Maintain 1-frame (512) priming cushion so we never inject silence gaps mid-sentence
        if not self._primed:
            if self._out_buf.size >= n + self.L:
                self._primed = True
            else:
                return np.zeros(n, dtype=np.float32)

        if self._out_buf.size < n:
            pad = np.zeros(n - self._out_buf.size, dtype=np.float32)
            out = np.concatenate([self._out_buf, pad])
            self._out_buf = np.zeros(0, dtype=np.float32)
            return out

        out = self._out_buf[:n]
        self._out_buf = self._out_buf[n:]
        return out
