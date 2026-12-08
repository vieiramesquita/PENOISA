"""Stereo 48 kHz real-time output enhancement pipeline (Electronic music punch, psychoacoustic sub-bass, M/S widener)."""

from __future__ import annotations

import math
import time

import numpy as np
from scipy import signal

from penoisa.config import OutputProfile
from penoisa.dsp.autoeq import (
    BUILTIN_AUTOEQ_CURVES,
    AutoEQCurve,
    AutoEQProcessor,
    parse_autoeq_file,
)
from penoisa.dsp.pipeline import BaseAudioPipeline
from penoisa.dsp.voice_chain import (
    _biquad_highshelf_sos,
    _biquad_lowshelf_sos,
    _biquad_peaking_sos,
    _db_to_lin,
)


class OutputPipeline(BaseAudioPipeline):
    """Stateful stereo mastering-grade pipeline for speakers/headphones."""

    def __init__(self, profile: OutputProfile, sample_rate: int = 48000) -> None:
        super().__init__(sample_rate)
        self.profile = profile

        self._eq_sig: tuple[float, ...] | None = None
        self._eq_sos: np.ndarray | None = None
        self._eq_zi: np.ndarray | None = None
        self._autoeq = AutoEQProcessor(sample_rate=sample_rate)
        self._autoeq_key: tuple[str, str] = ("", "")
        self._sync_autoeq(profile)

        # Psychoacoustic sub-bass extraction (<105 Hz) & harmonic shaper (95-310 Hz)
        self._sub_lpf = signal.butter(2, 105.0, btype="lowpass", fs=sample_rate, output="sos")
        self._sub_lpf_zi = np.zeros((self._sub_lpf.shape[0], 2, 2), dtype=np.float64)
        self._harm_bpf = signal.butter(2, [95.0, 310.0], btype="bandpass", fs=sample_rate, output="sos")
        self._harm_bpf_zi = np.zeros((self._harm_bpf.shape[0], 2, 2), dtype=np.float64)

        # Crossover for Bass Mono Maker (<130 Hz stays mono, highs widen in M/S)
        self._xover_lpf = signal.butter(2, 130.0, btype="lowpass", fs=sample_rate, output="sos")
        self._xover_zi = np.zeros((self._xover_lpf.shape[0], 2, 2), dtype=np.float64)

        # Smooth stereo bus compressor envelope
        self._comp_env = 0.0
        self._comp_gain_db = 0.0

    def _sync_autoeq(self, profile: OutputProfile) -> None:
        key = (profile.autoeq_name, profile.autoeq_custom_path)
        if key == self._autoeq_key:
            return
        self._autoeq_key = key
        curve: AutoEQCurve | None = None
        if profile.autoeq_custom_path:
            try:
                curve = parse_autoeq_file(profile.autoeq_custom_path)
            except Exception:
                curve = None
        if curve is None:
            curve = BUILTIN_AUTOEQ_CURVES.get(profile.autoeq_name)
        self._autoeq.set_curve(curve)

    def update_profile(self, profile: OutputProfile) -> None:
        self.profile = profile
        self._sync_autoeq(profile)

    def reset(self) -> None:
        if self._eq_sos is not None:
            self._eq_zi = np.zeros((self._eq_sos.shape[0], 2, 2), dtype=np.float64)
        self._autoeq.reset()
        self._sub_lpf_zi.fill(0.0)
        self._harm_bpf_zi.fill(0.0)
        self._xover_zi.fill(0.0)
        self._comp_env = 0.0
        self._comp_gain_db = 0.0

    def _rebuild_eq_if_needed(self, p: OutputProfile) -> None:
        sig = (
            round(p.sub_db, 2),
            round(p.kick_db, 2),
            round(p.mid_db, 2),
            round(p.presence_db, 2),
            round(p.air_db, 2),
        )
        if sig == self._eq_sig and self._eq_sos is not None:
            return
        self._eq_sig = sig
        s_sub = _biquad_lowshelf_sos(60.0, p.sub_db, 0.72, self.sample_rate)
        s_kick = _biquad_peaking_sos(115.0, p.kick_db, 1.15, self.sample_rate)
        s_mid = _biquad_peaking_sos(1000.0, p.mid_db, 0.9, self.sample_rate)
        s_pres = _biquad_peaking_sos(4000.0, p.presence_db, 1.0, self.sample_rate)
        s_air = _biquad_highshelf_sos(11000.0, p.air_db, 0.72, self.sample_rate)
        self._eq_sos = np.vstack([s_sub, s_kick, s_mid, s_pres, s_air])
        self._eq_zi = np.zeros((self._eq_sos.shape[0], 2, 2), dtype=np.float64)

    def process_block(self, audio: np.ndarray) -> np.ndarray:
        """Process stereo (N, 2) float32 block (also accepts mono (N,) gracefully)."""
        t0 = time.perf_counter()
        arr = np.asarray(audio, dtype=np.float32)
        was_mono = arr.ndim == 1
        if was_mono:
            x = np.stack([arr, arr], axis=1).astype(np.float64)
        elif arr.shape[1] == 1:
            x = np.repeat(arr, 2, axis=1).astype(np.float64)
        else:
            x = arr[:, :2].astype(np.float64, copy=False)

        n = x.shape[0]
        if n == 0:
            return arr

        p = self.profile
        in_rms = max(20.0 * math.log10(float(np.sqrt(np.mean(x * x) + 1e-12))), -96.0)
        in_peak = max(20.0 * math.log10(float(np.max(np.abs(x))) + 1e-12), -96.0)

        if p.bypass:
            out = x
        else:
            # 0. Headphone / Speaker AutoEQ corrective curve (Harman Target / imported .txt)
            y = self._autoeq.process(x)

            # 1. 5-Band Stereo Mastering EQ (Sub 60, Kick 115, Mid 1k, Presence 4k, Air 11k)
            self._rebuild_eq_if_needed(p)
            if self._eq_sos is not None and self._eq_zi is not None:
                # sosfilt along axis=0 expects zi shape (n_sections, 2, n_channels)
                y, self._eq_zi = signal.sosfilt(self._eq_sos, y, axis=0, zi=self._eq_zi)

            # 2. Psychoacoustic Sub-Bass Harmonic Enhancer (MaxxBass-style punch without muddy sub clipping)
            if p.psycho_bass > 0.01:
                sub, self._sub_lpf_zi = signal.sosfilt(
                    self._sub_lpf, y, axis=0, zi=self._sub_lpf_zi
                )
                # Generate rich 2nd & 3rd harmonics of sub-bass
                harm_raw = np.tanh(sub * 3.2) - sub + 0.65 * (sub * np.abs(sub))
                harm, self._harm_bpf_zi = signal.sosfilt(
                    self._harm_bpf, harm_raw, axis=0, zi=self._harm_bpf_zi
                )
                y = y + harm * (0.48 * p.psycho_bass)

            # 3. Bass Mono Maker (<130 Hz) + Mid/Side Stereo Widener (>130 Hz)
            if p.bass_mono or abs(p.stereo_width - 1.0) > 0.01:
                low, self._xover_zi = signal.sosfilt(
                    self._xover_lpf, y, axis=0, zi=self._xover_zi
                )
                high = y - low
                if p.bass_mono:
                    low_m = 0.5 * (low[:, 0] + low[:, 1])
                    low = np.stack([low_m, low_m], axis=1)
                if abs(p.stereo_width - 1.0) > 0.01:
                    mid = 0.5 * (high[:, 0] + high[:, 1])
                    side = 0.5 * (high[:, 0] - high[:, 1]) * p.stereo_width
                    high = np.stack([mid + side, mid - side], axis=1)
                y = low + high

            # 4. Gentle Stereo Bus Punch Compressor (glue)
            if p.punch_comp > 0.01:
                block_rms = float(np.sqrt(np.mean(y * y) + 1e-12))
                block_sec = n / self.sample_rate
                tau = 0.015 if block_rms > self._comp_env else 0.140
                alpha = 1.0 - math.exp(-block_sec / max(tau, 1e-4))
                self._comp_env += alpha * (block_rms - self._comp_env)

                env_db = 20.0 * math.log10(max(self._comp_env, 1e-7))
                thresh = -18.0 - 6.0 * p.punch_comp
                ratio = 1.0 + 2.5 * p.punch_comp
                if env_db > thresh:
                    target_gr = -((env_db - thresh) * (1.0 - 1.0 / ratio))
                else:
                    target_gr = 0.0
                # Compensate mild auto-makeup for perceived loudness consistency
                makeup = 1.6 * p.punch_comp
                g_start = _db_to_lin(self._comp_gain_db + makeup)
                g_end = _db_to_lin(target_gr + makeup)
                ramp = np.linspace(g_start, g_end, n, dtype=np.float64)[:, None]
                y = y * ramp
                self._comp_gain_db = target_gr
                self.metrics.comp_gain_reduction_db = -target_gr
            else:
                self.metrics.comp_gain_reduction_db = 0.0

            # 5. Output Trim + Smooth True-Peak Limiter
            if abs(p.output_gain_db) > 1e-3:
                y = y * _db_to_lin(p.output_gain_db)
            ceiling = _db_to_lin(p.limiter_ceiling_db)
            peak = float(np.max(np.abs(y)))
            if peak > ceiling * 0.85:
                y = ceiling * np.tanh(y / ceiling)
            out = y

        out = np.clip(np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0), -1.0, 1.0).astype(
            np.float32, copy=False
        )

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        block_ms = (n / self.sample_rate) * 1000.0
        self.metrics.input_rms_db = in_rms
        self.metrics.input_peak_db = in_peak
        self.metrics.output_rms_db = max(20.0 * math.log10(float(np.sqrt(np.mean(out * out) + 1e-12))), -96.0)
        self.metrics.output_peak_db = max(20.0 * math.log10(float(np.max(np.abs(out))) + 1e-12), -96.0)
        self.metrics.process_ms = 0.85 * self.metrics.process_ms + 0.15 * elapsed_ms
        self.metrics.cpu_load_pct = min((self.metrics.process_ms / max(block_ms, 0.1)) * 100.0, 999.0)

        return out[:, 0] if was_mono else out
