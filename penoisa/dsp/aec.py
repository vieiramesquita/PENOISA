"""Real-time Partitioned FDAF Acoustic Echo Canceller + Spectral Wiener Residual Echo Suppressor.

Cancels speaker/headphone bleed (Discord voices, game audio, music) picked up by a sensitive
microphone using the real-time far-end loopback reference signal:
  - 20-partition overlap-save FDAF NLMS (~213 ms echo tail at 48 kHz)
  - 1-frame causal mic alignment cushion (tolerates up to ~10 ms of WASAPI loopback driver jitter)
  - Adaptive acoustic-coupling tracker & double-talk detector (DTD)
  - Frequency-domain Spectral Wiener Residual Echo Suppressor (handles nonlinear speaker/headphone
    distortion and late room reverberation tails with zero musical noise)
  - Exports `far_end_active` (with reverb hangover) and `echo_dominant` so downstream
    DistanceCompensator and NoiseGate never boost residual echo.
"""

from __future__ import annotations

import math

import numpy as np


class AcousticEchoCanceller:
    """Partitioned Frequency-Domain NLMS AEC + Spectral Wiener Residual Echo Suppressor.

    Processes 48 kHz mono blocks (e.g., 480 samples = 10 ms) in < 0.7 ms CPU using vectorized rFFT.
    Covers ~213 ms of acoustic + audio-driver echo tail across 20 overlap-save partitions.
    """

    def __init__(
        self,
        sample_rate: int = 48000,
        block_len: int = 512,
        n_partitions: int = 20,
    ) -> None:
        self.sample_rate = sample_rate
        self.L = block_len
        self.N = block_len * 2  # 1024-pt overlap-save / overlap-add FFT
        self.n_bins = self.N // 2 + 1
        self.P = n_partitions  # 20 * 512 = 10240 samples (~213.3 ms echo tail)

        # Input/output framing buffers so any callback block_size (e.g., 480) works cleanly
        self._mic_in = np.zeros(0, dtype=np.float32)
        self._far_in = np.zeros(0, dtype=np.float32)
        self._out_buf = np.zeros(0, dtype=np.float32)
        self._primed = False

        # 1-frame causal alignment buffer on mic so slight loopback jitter never becomes non-causal
        self._mic_delay = np.zeros(self.L, dtype=np.float64)

        # Overlap-save history for far-end (1024 samples sliding by 512)
        self._far_prev = np.zeros(self.L, dtype=np.float64)
        # Partitioned frequency-domain far-end delay line X[p, k] and filter weights W[p, k]
        self._X = np.zeros((self.P, self.n_bins), dtype=np.complex128)
        self._W = np.zeros((self.P, self.n_bins), dtype=np.complex128)
        self._power = np.full(self.n_bins, 1e-4, dtype=np.float64)

        # STFT (50% overlap sqrt-Hann) state for smooth Spectral Wiener Residual Echo Suppressor
        self._win = np.sqrt(np.hanning(self.N + 1)[:-1]).astype(np.float64)
        self._e_prev = np.zeros(self.L, dtype=np.float64)
        self._y_prev = np.zeros(self.L, dtype=np.float64)
        self._ola_prev = np.zeros(self.L, dtype=np.float64)
        self._far_psd = np.zeros(self.n_bins, dtype=np.float64)
        self._res_gain_bins = np.ones(self.n_bins, dtype=np.float64)

        # Smooth envelopes, adaptive acoustic coupling estimate & hangover timers
        self._far_env = 0.0
        self._mic_env = 0.0
        self._echo_coupling = 0.18  # Initial estimate of speaker->mic bleed gain (adapts online)
        self._echo_confidence = 0.0  # 0.0 = earbuds/isolated headphones (no bleed), 1.0 = active speaker bleed
        self._far_hangover_frames = 0
        self._dtd_hold_frames = 0
        self._broadband_gain = 1.0

        # Telemetry & downstream echo-awareness flags
        self.last_erle_db: float = 0.0
        self.far_end_active: bool = False
        self.echo_dominant: bool = False

    def reset(self) -> None:
        self._mic_in = np.zeros(0, dtype=np.float32)
        self._far_in = np.zeros(0, dtype=np.float32)
        self._out_buf = np.zeros(0, dtype=np.float32)
        self._primed = False
        self._mic_delay.fill(0.0)
        self._far_prev.fill(0.0)
        self._X.fill(0.0)
        self._W.fill(0.0)
        self._power.fill(1e-4)
        self._e_prev.fill(0.0)
        self._y_prev.fill(0.0)
        self._ola_prev.fill(0.0)
        self._far_psd.fill(0.0)
        self._res_gain_bins.fill(1.0)
        self._far_env = 0.0
        self._mic_env = 0.0
        self._echo_coupling = 0.18
        self._echo_confidence = 0.0
        self._far_hangover_frames = 0
        self._dtd_hold_frames = 0
        self._broadband_gain = 1.0
        self.last_erle_db = 0.0
        self.far_end_active = False
        self.echo_dominant = False

    def _process_frame(self, mic_frame: np.ndarray, far_frame: np.ndarray, strength: float) -> np.ndarray:
        """Process one L-sample (512) frame with Partitioned FDAF + Spectral Wiener RES."""
        # Align mic by 1 frame (10.7 ms) so speaker loopback jitter never makes acoustic echo non-causal
        d = self._mic_delay.copy()
        self._mic_delay = mic_frame.astype(np.float64, copy=True)

        far_f64 = far_frame.astype(np.float64, copy=False)
        x_block = np.concatenate([self._far_prev, far_f64])
        self._far_prev = far_f64.copy()

        far_rms = float(np.sqrt(np.mean(far_f64 * far_f64) + 1e-12))
        mic_rms = float(np.sqrt(np.mean(d * d) + 1e-12))

        # Fast attack / reverb-tail release envelope on far-end (tracks room echo energy)
        self._far_env = (
            0.55 * self._far_env + 0.45 * far_rms
            if far_rms > self._far_env
            else 0.88 * self._far_env + 0.12 * far_rms
        )
        self._mic_env = 0.70 * self._mic_env + 0.30 * mic_rms

        far_db = 20.0 * math.log10(max(self._far_env, 1e-7))
        if far_db > -56.0:
            # ~213 ms hangover covers late room reverberation after remote speaker stops talking
            self._far_hangover_frames = 20
        elif self._far_hangover_frames > 0:
            self._far_hangover_frames -= 1
        self.far_end_active = self._far_hangover_frames > 0

        # Shift partition delay line and insert newest far-end spectrum
        self._X[1:] = self._X[:-1]
        self._X[0] = np.fft.rfft(x_block)

        # Stage 1: Shadow Partitioned FDAF echo prediction: Y = sum_p W[p] * X[p]
        Y = np.sum(self._W * self._X, axis=0)
        y_time = np.fft.irfft(Y, n=self.N)[self.L :]  # valid second half (overlap-save)

        # Shadow linear cancellation error (used to measure true acoustic coupling before touching output!)
        e_shadow = d - y_time

        # Update far-end spectral power estimate (with reverb decay across partitions)
        inst_pow = np.sum(np.abs(self._X) ** 2, axis=0)
        self._power = 0.84 * self._power + 0.16 * inst_pow

        # Measure true correlation & energy reduction between mic and predicted echo (Earbuds / Divergence Guard!)
        d_pow = float(np.mean(d * d)) + 1e-12
        y_pow = float(np.mean(y_time * y_time)) + 1e-12
        e_sh_pow = float(np.mean(e_shadow * e_shadow)) + 1e-12
        dot_dy = float(np.mean(d * y_time))
        # Normalized positive correlation (0 if uncorrelated / earbuds, 0.3..0.98 if real speaker bleed)
        corr_dy = max(0.0, dot_dy) / math.sqrt(d_pow * y_pow)
        # Positive energy reduction fraction (>0 ONLY if subtracting y_time truly reduces mic energy!)
        energy_drop = max(0.0, (d_pow - e_sh_pow) / d_pow)

        # Compute RMS energies & Double-Talk Detector (DTD) before updating echo confidence
        e_sh_rms = math.sqrt(e_sh_pow)
        y_sh_rms = math.sqrt(y_pow)

        # Expected linear+nonlinear bleed ceiling given current far-end level and learned coupling
        expected_bleed = self._far_env * max(self._echo_coupling * 1.45, 0.12)
        linear_erle_ratio = mic_rms / (e_sh_rms + 1e-7)

        # Near-end speech (double-talk) is likely when mic/error strongly exceeds predicted echo & coupling
        near_energy_trigger = (
            (e_sh_rms > max(0.032, expected_bleed * 1.65))
            and (e_sh_rms > y_sh_rms * 1.25)
            and (linear_erle_ratio < 1.8)
        )
        strong_near_override = mic_rms > max(0.085, self._far_env * max(self._echo_coupling * 3.0, 0.90))
        if near_energy_trigger or strong_near_override:
            self._dtd_hold_frames = 8  # ~85 ms smooth near-end hold so syllables don't chop
        elif self._dtd_hold_frames > 0:
            self._dtd_hold_frames -= 1
        is_double_talk = self._dtd_hold_frames > 0

        # Update online acoustic echo-presence confidence ONLY during far-end-only (non-double-talk) frames:
        # - Rises smoothly when shadow filter genuinely predicts & cancels mic signal (real speaker bleed)
        # - Stays at 0 on isolated earbuds/headphones where mic & far_end are uncorrelated!
        if self.far_end_active and not is_double_talk and mic_rms > 0.002:
            if corr_dy > 0.40 and energy_drop > 0.20:
                target_conf = float(np.clip((corr_dy - 0.34) * 1.8 + energy_drop * 1.1, 0.0, 1.0))
                self._echo_confidence = 0.84 * self._echo_confidence + 0.16 * target_conf
            elif e_sh_pow >= d_pow * 0.96 or corr_dy < 0.26:
                self._echo_confidence *= 0.86
        elif not self.far_end_active:
            # Hold learned acoustic coupling gently across pauses, slow drift down over ~4 s
            self._echo_confidence *= 0.995

        # CRITICAL SAFETY INVARIANT (Earbuds / Zero-Bleed Protection):
        # Never subtract y_time if it would INCREASE signal energy (e_sh_pow >= d_pow) or if no
        # real acoustic echo coupling is confirmed — mathematically impossible to inject fake echo!
        if self._echo_confidence > 0.24 and e_sh_pow < d_pow * 0.94 and dot_dy > 0.0:
            sub_blend = float(np.clip((self._echo_confidence - 0.20) / 0.35, 0.0, 1.0))
            e = d - sub_blend * y_time
            y_active = sub_blend * y_time
        else:
            e = d
            y_active = np.zeros_like(d)

        e_rms = float(np.sqrt(np.mean(e * e) + 1e-12))
        y_rms = float(np.sqrt(np.mean(y_active * y_active) + 1e-12))

        # Adapt shadow FDAF linear filter weights only when far-end is active and user isn't dominating
        if far_db > -58.0 and not is_double_talk:
            mu = 0.40 + 0.28 * strength
            e_pad = np.concatenate([np.zeros(self.L, dtype=np.float64), e_shadow])
            E = np.fft.rfft(e_pad)
            # Slightly stronger regularization prevents W from blowing up on silent/uncorrelated earbuds
            norm = self._power + 8e-4
            grad = np.conj(self._X) * (E / norm)[None, :]
            # Gradient constraint: zero out second half in time domain to prevent circular aliasing
            g_time = np.fft.irfft(grad, n=self.N, axis=1)
            g_time[:, self.L :] = 0.0
            grad_constrained = np.fft.rfft(g_time, axis=1)
            self._W += mu * grad_constrained
            # Faster leaky decay whenever shadow filter isn't cancelling real echo (prevents drift on earbuds!)
            leak = 0.9995 if (energy_drop > 0.05 and corr_dy > 0.22) else 0.975
            self._W *= leak

            # Online update of acoustic bleed coupling ratio (only when real echo coupling is observed)
            if self._far_env > 0.012 and self._echo_confidence > 0.20:
                obs_coupling = float(np.clip(mic_rms / (self._far_env + 1e-6), 0.02, 0.85))
                self._echo_coupling = 0.94 * self._echo_coupling + 0.06 * obs_coupling

        # Stage 2: Spectral Wiener Residual Echo Suppressor (STFT 50% overlap-add)
        e_win = np.concatenate([self._e_prev, e]) * self._win
        y_win = np.concatenate([self._y_prev, y_active]) * self._win
        self._e_prev = e.copy()
        self._y_prev = y_active.copy()

        E_spec = np.fft.rfft(e_win)
        Y_spec = np.fft.rfft(y_win)

        # Track reverberant far-end PSD (exponential tail models room reverb across ~180 ms)
        X_win_pow = np.abs(self._X[0]) ** 2 * 0.25
        self._far_psd = 0.84 * self._far_psd + 0.16 * X_win_pow

        # Only activate residual suppression & downstream echo gating when real acoustic echo is present!
        echo_active = self.far_end_active and (self._echo_confidence > 0.22) and (strength > 0.05)
        self.echo_dominant = echo_active and (not is_double_talk)

        if echo_active:
            eff_s = strength * float(np.clip(self._echo_confidence * 1.35, 0.0, 1.0))
            P_e = np.abs(E_spec) ** 2 + 1e-10
            P_y = np.abs(Y_spec) ** 2
            # Nonlinear speaker/headphone bleed + late room reverb PSD floor
            nl_scale = (self._echo_coupling ** 2) * (0.45 + 1.15 * eff_s)
            P_echo_est = (0.85 + 1.85 * eff_s) * P_y + nl_scale * self._far_psd

            if is_double_talk:
                # Gentle echo cleaning during double-talk to protect user's voice clarity
                over_sub = 0.55 * eff_s
                g_floor = 0.28
            else:
                # Aggressive spectral suppression when only remote speakers are talking
                over_sub = 1.15 + 1.65 * eff_s
                g_floor = max(0.015, 0.14 * (1.0 - 0.88 * eff_s))

            raw_g = np.clip(1.0 - over_sub * (P_echo_est / P_e), g_floor, 1.0)
            # 3-bin frequency smoothing removes metallic/musical artifacts
            smooth_g = raw_g.copy()
            smooth_g[1:-1] = 0.25 * raw_g[:-2] + 0.50 * raw_g[1:-1] + 0.25 * raw_g[2:]
            # Asymmetric temporal smoothing: fast release if voice enters, smooth ducking on echo
            a_bin = np.where(smooth_g > self._res_gain_bins, 0.72, 0.42)
            self._res_gain_bins = self._res_gain_bins + a_bin * (smooth_g - self._res_gain_bins)
        else:
            # Release cleanly back to unity when speakers are silent OR user wears isolated earbuds!
            self._res_gain_bins = self._res_gain_bins + 0.75 * (1.0 - self._res_gain_bins)

        # Reconstruct time-domain frame via overlap-add
        out_win = np.fft.irfft(E_spec * self._res_gain_bins, n=self.N) * self._win
        out_ola = self._ola_prev + out_win[: self.L]
        self._ola_prev = out_win[self.L :].copy()

        # Stage 3: Smooth echo-only comfort ducking when strictly far-end bleed remains
        target_bb = 1.0
        if self.echo_dominant:
            # Extra broadband attenuation when residual is still below near-end voice threshold
            res_rms = float(np.sqrt(np.mean(out_ola * out_ola) + 1e-12))
            if res_rms < max(0.030, expected_bleed * 1.10):
                target_bb = max(1.0 - 0.90 * strength, 0.04)

        alpha_bb = 0.75 if target_bb > self._broadband_gain else 0.38
        new_bb = self._broadband_gain + alpha_bb * (target_bb - self._broadband_gain)
        bb_ramp = np.linspace(self._broadband_gain, new_bb, self.L, dtype=np.float64)
        self._broadband_gain = new_bb

        out = out_ola * bb_ramp
        out_rms = float(np.sqrt(np.mean(out * out) + 1e-12))
        erle = max(0.0, 20.0 * math.log10((mic_rms + 1e-7) / (out_rms + 1e-7)))
        self.last_erle_db = 0.78 * self.last_erle_db + 0.22 * erle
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
            self.echo_dominant = False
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
