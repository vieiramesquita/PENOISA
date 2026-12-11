"""Stateful real-time broadcast voice chain (HPF, calibration notches, 3-band EQ, de-esser, gate, compressor, limiter)."""

from __future__ import annotations

import math
import numpy as np
from scipy import signal

from penoisa.config import VoiceChainSettings
from penoisa.dsp.studio_enhancer import _lr4_highpass_sos, _lr4_lowpass_sos, soft_knee_limit


def _db_to_lin(db: float) -> float:
    return float(10.0 ** (db / 20.0))


def _biquad_peaking_sos(freq_hz: float, gain_db: float, q: float, sr: int) -> np.ndarray:
    """Design a standard Audio EQ Cookbook peaking biquad as a (1, 6) SOS array."""
    if abs(gain_db) < 1e-3:
        return np.array([[1.0, 0.0, 0.0, 1.0, 0.0, 0.0]], dtype=np.float64)
    freq_hz = float(np.clip(freq_hz, 20.0, sr * 0.45))
    a_amp = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * math.pi * freq_hz / sr
    cos_w0 = math.cos(w0)
    alpha = math.sin(w0) / (2.0 * max(q, 0.1))

    b0 = 1.0 + alpha * a_amp
    b1 = -2.0 * cos_w0
    b2 = 1.0 - alpha * a_amp
    a0 = 1.0 + alpha / a_amp
    a1 = -2.0 * cos_w0
    a2 = 1.0 - alpha / a_amp
    return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)


def _biquad_lowshelf_sos(freq_hz: float, gain_db: float, q: float, sr: int) -> np.ndarray:
    if abs(gain_db) < 1e-3:
        return np.array([[1.0, 0.0, 0.0, 1.0, 0.0, 0.0]], dtype=np.float64)
    freq_hz = float(np.clip(freq_hz, 20.0, sr * 0.45))
    a_amp = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * math.pi * freq_hz / sr
    cos_w0 = math.cos(w0)
    alpha = math.sin(w0) / (2.0 * max(q, 0.1))
    two_sqrt_a_alpha = 2.0 * math.sqrt(a_amp) * alpha

    b0 = a_amp * ((a_amp + 1.0) - (a_amp - 1.0) * cos_w0 + two_sqrt_a_alpha)
    b1 = 2.0 * a_amp * ((a_amp - 1.0) - (a_amp + 1.0) * cos_w0)
    b2 = a_amp * ((a_amp + 1.0) - (a_amp - 1.0) * cos_w0 - two_sqrt_a_alpha)
    a0 = (a_amp + 1.0) + (a_amp - 1.0) * cos_w0 + two_sqrt_a_alpha
    a1 = -2.0 * ((a_amp - 1.0) + (a_amp + 1.0) * cos_w0)
    a2 = (a_amp + 1.0) + (a_amp - 1.0) * cos_w0 - two_sqrt_a_alpha
    return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)


def _biquad_highshelf_sos(freq_hz: float, gain_db: float, q: float, sr: int) -> np.ndarray:
    if abs(gain_db) < 1e-3:
        return np.array([[1.0, 0.0, 0.0, 1.0, 0.0, 0.0]], dtype=np.float64)
    freq_hz = float(np.clip(freq_hz, 20.0, sr * 0.45))
    a_amp = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * math.pi * freq_hz / sr
    cos_w0 = math.cos(w0)
    alpha = math.sin(w0) / (2.0 * max(q, 0.1))
    two_sqrt_a_alpha = 2.0 * math.sqrt(a_amp) * alpha

    b0 = a_amp * ((a_amp + 1.0) + (a_amp - 1.0) * cos_w0 + two_sqrt_a_alpha)
    b1 = -2.0 * a_amp * ((a_amp - 1.0) + (a_amp + 1.0) * cos_w0)
    b2 = a_amp * ((a_amp + 1.0) + (a_amp - 1.0) * cos_w0 - two_sqrt_a_alpha)
    a0 = (a_amp + 1.0) - (a_amp - 1.0) * cos_w0 + two_sqrt_a_alpha
    a1 = 2.0 * ((a_amp - 1.0) - (a_amp + 1.0) * cos_w0)
    a2 = (a_amp + 1.0) - (a_amp - 1.0) * cos_w0 - two_sqrt_a_alpha
    return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)


class CalibrationNotchBank:
    """Applies narrow IIR notch filters for learned room/USB tonal hums (60 Hz, 120 Hz, fan whine)."""

    def __init__(self, sample_rate: int = 48000) -> None:
        self.sample_rate = sample_rate
        self._freqs: tuple[float, ...] = ()
        self._sos: np.ndarray | None = None
        self._zi: np.ndarray | None = None

    def set_frequencies(self, freqs_hz: list[float], q: float = 28.0) -> None:
        cleaned = tuple(
            sorted(
                {
                    round(float(f), 1)
                    for f in freqs_hz
                    if 40.0 <= float(f) <= self.sample_rate * 0.42
                }
            )[:8]
        )
        if cleaned == self._freqs:
            return
        self._freqs = cleaned
        if not cleaned:
            self._sos = None
            self._zi = None
            return

        sections = []
        for f in cleaned:
            b, a = signal.iirnotch(f, q, fs=self.sample_rate)
            sections.append(np.array([[b[0], b[1], b[2], a[0], a[1], a[2]]], dtype=np.float64))
        self._sos = np.vstack(sections)
        self._zi = np.zeros((self._sos.shape[0], 2), dtype=np.float64)

    def reset(self) -> None:
        if self._sos is not None:
            self._zi = np.zeros((self._sos.shape[0], 2), dtype=np.float64)

    def process(self, x: np.ndarray) -> np.ndarray:
        if self._sos is None or self._zi is None:
            return x
        y, self._zi = signal.sosfilt(self._sos, x.astype(np.float64, copy=False), zi=self._zi)
        return y.astype(np.float32, copy=False)


class VoiceChainProcessor:
    """Low-latency stateful broadcast voice chain operating on mono float32 blocks."""

    def __init__(self, sample_rate: int = 48000) -> None:
        self.sample_rate = sample_rate
        self._eq_sig: tuple[float, float, float, float] | None = None
        self._eq_sos: np.ndarray | None = None
        self._eq_zi: np.ndarray | None = None

        # Phase-coherent LR4 split-band De-Esser at 5.2 kHz (zero comb-filter notches!)
        self._deess_lp_sos = _lr4_lowpass_sos(5200.0, sample_rate)
        self._deess_hp_sos = _lr4_highpass_sos(5200.0, sample_rate)
        self._deess_lp_zi = np.zeros((self._deess_lp_sos.shape[0], 2), dtype=np.float64)
        self._deess_hp_zi = np.zeros((self._deess_hp_sos.shape[0], 2), dtype=np.float64)
        # De-esser sibilance sidechain detector (5.5 kHz - 9.5 kHz bandpass)
        self._sib_sos = signal.butter(
            2, [5500.0, 9500.0], btype="bandpass", fs=sample_rate, output="sos"
        )
        self._sib_zi = np.zeros((self._sib_sos.shape[0], 2), dtype=np.float64)
        self._deess_env = 0.0
        self._deess_gain = 1.0

        # Smooth gate (with 5 dB hysteresis + 160 ms hold) & compressor envelopes
        self._gate_gain = 1.0
        self._gate_is_open = False
        self._gate_hold_samples = 0
        self._comp_env = 0.0
        self._comp_gain_db = 0.0

        # Last block telemetry
        self.gain_reduction_db: float = 0.0
        self.gate_open: bool = True

    def reset(self) -> None:
        if self._eq_sos is not None:
            self._eq_zi = np.zeros((self._eq_sos.shape[0], 2), dtype=np.float64)
        self._deess_lp_zi = np.zeros((self._deess_lp_sos.shape[0], 2), dtype=np.float64)
        self._deess_hp_zi = np.zeros((self._deess_hp_sos.shape[0], 2), dtype=np.float64)
        self._sib_zi = np.zeros((self._sib_sos.shape[0], 2), dtype=np.float64)
        self._deess_env = 0.0
        self._deess_gain = 1.0
        self._gate_gain = 1.0
        self._gate_is_open = False
        self._gate_hold_samples = 0
        self._comp_env = 0.0
        self._comp_gain_db = 0.0

    def _rebuild_eq_if_needed(self, cfg: VoiceChainSettings) -> None:
        sig = (
            round(cfg.hpf_hz, 1),
            round(cfg.low_gain_db, 2),
            round(cfg.mid_gain_db, 2),
            round(cfg.high_gain_db, 2),
        )
        if sig == self._eq_sig and self._eq_sos is not None:
            return
        self._eq_sig = sig
        hpf = signal.butter(2, cfg.hpf_hz, btype="highpass", fs=self.sample_rate, output="sos")
        low = _biquad_lowshelf_sos(180.0, cfg.low_gain_db, 0.75, self.sample_rate)
        mid = _biquad_peaking_sos(2600.0, cfg.mid_gain_db, 1.0, self.sample_rate)
        high = _biquad_highshelf_sos(8000.0, cfg.high_gain_db, 0.75, self.sample_rate)
        self._eq_sos = np.vstack([hpf, low, mid, high])
        self._eq_zi = np.zeros((self._eq_sos.shape[0], 2), dtype=np.float64)

    def process(
        self,
        audio: np.ndarray,
        cfg: VoiceChainSettings,
        vad_prob: float | None = None,
        echo_gate_boost_db: float = 0.0,
    ) -> np.ndarray:
        if not cfg.enabled or audio.size == 0:
            self.gain_reduction_db = 0.0
            self.gate_open = True
            return audio

        self._rebuild_eq_if_needed(cfg)
        x = audio.astype(np.float64, copy=False)

        # 1. HPF + 3-band EQ
        if self._eq_sos is not None and self._eq_zi is not None:
            x, self._eq_zi = signal.sosfilt(self._eq_sos, x, zi=self._eq_zi)

        # 2. Phase-Coherent Split-Band LR4 Dynamic De-Esser (zero phase-comb notches!)
        if cfg.deesser_amount > 0.01:
            sib, self._sib_zi = signal.sosfilt(self._sib_sos, x, zi=self._sib_zi)
            de_low, self._deess_lp_zi = signal.sosfilt(self._deess_lp_sos, x, zi=self._deess_lp_zi)
            de_high, self._deess_hp_zi = signal.sosfilt(self._deess_hp_sos, x, zi=self._deess_hp_zi)
            sib_rms = float(np.sqrt(np.mean(sib * sib) + 1e-12))
            full_rms = float(np.sqrt(np.mean(x * x) + 1e-12))
            ratio = sib_rms / (full_rms + 1e-6)
            self._deess_env = 0.65 * self._deess_env + 0.35 * ratio
            if self._deess_env > 0.22 and sib_rms > 0.008:
                atten = min((self._deess_env - 0.22) * 2.2, 0.72) * cfg.deesser_amount
                target_de_gain = max(1.0 - atten, 0.28)
            else:
                target_de_gain = 1.0
            # Fast attack on sharp "S" bursts, smooth natural release
            alpha_de = 0.68 if target_de_gain < self._deess_gain else 0.30
            new_de_gain = self._deess_gain + alpha_de * (target_de_gain - self._deess_gain)
            de_ramp = np.linspace(self._deess_gain, new_de_gain, x.size, dtype=np.float64)
            self._deess_gain = new_de_gain
            x = de_low + de_high * de_ramp

        # 3. Hysteresis Noise Gate with 160 ms hold time & echo-aware adaptive threshold
        if cfg.gate_enabled:
            block_rms_db = 20.0 * math.log10(float(np.sqrt(np.mean(x * x) + 1e-12)))
            echo_guard = max(float(echo_gate_boost_db), 0.0)
            open_thresh = cfg.gate_threshold_db + echo_guard
            close_thresh = open_thresh - (4.0 if echo_guard > 0.5 else 5.0)
            # Do not let neural VAD reopen gate on leaked far-end speech while AEC reports echo_dominant
            vad_open = (echo_guard <= 0.5) and (vad_prob is not None and vad_prob > 0.45)

            if block_rms_db >= open_thresh or vad_open:
                self._gate_is_open = True
                self._gate_hold_samples = int(self.sample_rate * (0.090 if echo_guard > 0.5 else 0.160))
            elif self._gate_is_open:
                if block_rms_db >= close_thresh:
                    self._gate_hold_samples = int(self.sample_rate * (0.060 if echo_guard > 0.5 else 0.120))
                else:
                    self._gate_hold_samples -= x.size
                    if self._gate_hold_samples <= 0:
                        self._gate_is_open = False
                        self._gate_hold_samples = 0

            self.gate_open = self._gate_is_open
            # Deeper -54 dB floor during far-end echo periods ensures zero residual bleed leaks into Discord
            closed_floor = 0.002 if echo_guard > 0.5 else 0.012
            target_gate = 1.0 if self._gate_is_open else closed_floor
            block_sec = x.size / self.sample_rate
            tau = 0.004 if target_gate > self._gate_gain else (0.045 if echo_guard > 0.5 else 0.110)
            alpha = 1.0 - math.exp(-block_sec / max(tau, 1e-4))
            new_gate = self._gate_gain + alpha * (target_gate - self._gate_gain)
            ramp = np.linspace(self._gate_gain, new_gate, x.size, dtype=np.float64)
            x = x * ramp
            self._gate_gain = new_gate
        else:
            self.gate_open = True

        # 4. Broadcast Compressor (smooth block envelope with per-sample gain ramp)
        if cfg.compressor_enabled and cfg.comp_ratio > 1.01:
            block_rms = float(np.sqrt(np.mean(x * x) + 1e-12))
            block_sec = x.size / self.sample_rate
            tau = 0.008 if block_rms > self._comp_env else 0.110
            alpha = 1.0 - math.exp(-block_sec / max(tau, 1e-4))
            self._comp_env = self._comp_env + alpha * (block_rms - self._comp_env)

            env_db = 20.0 * math.log10(max(self._comp_env, 1e-7))
            knee = 6.0
            over = env_db - cfg.comp_threshold_db
            if over <= -knee / 2.0:
                target_gr_db = 0.0
            elif over < knee / 2.0:
                # Soft-knee quadratic transition
                slope = 1.0 - (1.0 / cfg.comp_ratio)
                target_gr_db = -slope * ((over + knee / 2.0) ** 2) / (2.0 * knee)
            else:
                target_gr_db = -(over * (1.0 - 1.0 / cfg.comp_ratio))

            g_start = _db_to_lin(self._comp_gain_db)
            g_end = _db_to_lin(target_gr_db)
            x = x * np.linspace(g_start, g_end, x.size, dtype=np.float64)
            self._comp_gain_db = target_gr_db
            self.gain_reduction_db = -target_gr_db
        else:
            self.gain_reduction_db = 0.0

        # 5. Makeup Gain + Smooth Soft-Clipper / Limiter
        if abs(cfg.makeup_gain_db) > 1e-3:
            x = x * _db_to_lin(cfg.makeup_gain_db)

        ceiling = _db_to_lin(cfg.limiter_ceiling_db)
        # C1-continuous transparent soft-knee limiter (zero discontinuity across threshold)
        x = soft_knee_limit(x, ceiling=ceiling, knee_ratio=0.75)

        return np.clip(x, -1.0, 1.0).astype(np.float32, copy=False)
