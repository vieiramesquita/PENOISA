"""Adaptive Speech-Gated Auto-Leveler & Dynamic Proximity/Distance Compensator.

Automatically compensates when the user leans back in their chair (far from the microphone):
  1. Speech-Gated Auto-Leveler (AGC): smoothly brings quiet/distant speech up to target loudness
     (e.g. -18 dBFS) and FREEZES gain during silence so room noise is never pumped up.
  2. Dynamic Proximity & Room-Distance EQ: as distance increases (more gain boost needed + reduced
     low-to-mid proximity ratio), dynamically restores cardioid warmth (150 Hz), trims distant room
     boxiness (480 Hz), and lifts consonant clarity (3.2 kHz).
  3. Gentle De-Reverb Tail Control: lightly tightens reverberant room tails when speaking far away.
"""

from __future__ import annotations

import math

import numpy as np
from scipy import signal

from penoisa.config import VoiceChainSettings
from penoisa.dsp.studio_enhancer import soft_knee_limit


class DistanceCompensator:
    """Low-latency stateful speech-gated auto-leveler + proximity compensator (<0.15 ms/block)."""

    def __init__(self, sample_rate: int = 48000) -> None:
        self.sample_rate = sample_rate

        # Fixed parallel tone-shaping bands (blended smoothly by live distance_score 0..1 — zero zipper noise!)
        self._warmth_sos = signal.butter(2, [95.0, 240.0], btype="bandpass", fs=sample_rate, output="sos")
        self._warmth_zi = np.zeros((self._warmth_sos.shape[0], 2), dtype=np.float64)

        self._boxy_sos = signal.butter(2, [340.0, 720.0], btype="bandpass", fs=sample_rate, output="sos")
        self._boxy_zi = np.zeros((self._boxy_sos.shape[0], 2), dtype=np.float64)

        self._clarity_sos = signal.butter(2, [2400.0, 5200.0], btype="bandpass", fs=sample_rate, output="sos")
        self._clarity_zi = np.zeros((self._clarity_sos.shape[0], 2), dtype=np.float64)

        # State variables
        self._speech_rms_env = 0.05  # Running estimate of active speech RMS (~ -26 dBFS initial)
        self._gain_db = 0.0
        self._distance_score = 0.0  # 0.0 (close to mic) .. 1.0 (reclined / far from mic)
        self._speech_hangover = 0
        self._dereverb_env = 0.0

        # Telemetry for UI & Penosa mascot
        self.applied_gain_db: float = 0.0
        self.distance_score: float = 0.0
        self.distance_label: str = "Perto"

    def reset(self) -> None:
        self._warmth_zi.fill(0.0)
        self._boxy_zi.fill(0.0)
        self._clarity_zi.fill(0.0)
        self._speech_rms_env = 0.05
        self._gain_db = 0.0
        self._distance_score = 0.0
        self._speech_hangover = 0
        self._dereverb_env = 0.0
        self.applied_gain_db = 0.0
        self.distance_score = 0.0
        self.distance_label = "Perto"

    def process(
        self,
        audio: np.ndarray,
        cfg: VoiceChainSettings,
        vad_prob: float | None = None,
        freeze_boost: bool = False,
    ) -> np.ndarray:
        if not cfg.distance_comp_enabled or audio.size == 0:
            self.applied_gain_db = 0.0
            self.distance_score = 0.0
            self.distance_label = "OFF"
            return audio

        x = audio.astype(np.float64, copy=False)
        n = x.size
        block_sec = n / self.sample_rate

        # Measure incoming denoised block energy
        rms = float(np.sqrt(np.mean(x * x) + 1e-12))
        rms_db = 20.0 * math.log10(max(rms, 1e-7))

        # Compute parallel proximity bands (always updated so filter states never click)
        warmth_band, self._warmth_zi = signal.sosfilt(self._warmth_sos, x, zi=self._warmth_zi)
        boxy_band, self._boxy_zi = signal.sosfilt(self._boxy_sos, x, zi=self._boxy_zi)
        clarity_band, self._clarity_zi = signal.sosfilt(self._clarity_sos, x, zi=self._clarity_zi)

        # Speech Activity Detection (strictly prevents pumping gain during silence or far-end echo!)
        # Post-denoiser distant speech is typically between -46 dBFS and -10 dBFS.
        speech_floor_db = max(cfg.gate_threshold_db + 3.0, -48.0)
        is_speech = (not freeze_boost) and (rms_db >= speech_floor_db)
        if vad_prob is not None and vad_prob < 0.30 and rms_db < -34.0:
            is_speech = False

        if is_speech:
            self._speech_hangover = int(self.sample_rate * 0.25)  # 250 ms speech memory
            # Smoothly track active speech RMS (faster when louder to prevent sudden clipping)
            tau_env = 0.09 if rms > self._speech_rms_env else 0.32
            alpha_env = 1.0 - math.exp(-block_sec / tau_env)
            self._speech_rms_env += alpha_env * (rms - self._speech_rms_env)

            # Desired gain to reach target loudness (e.g., -18 dBFS)
            env_db = 20.0 * math.log10(max(self._speech_rms_env, 1e-6))
            raw_needed_db = cfg.distance_target_db - env_db
            target_gain_db = float(np.clip(raw_needed_db, -8.0, cfg.distance_max_boost_db))

            # Estimate physical distance (0=close, 1=reclined/far) from boost needed + low/mid proximity ratio
            boost_factor = float(np.clip(target_gain_db / max(cfg.distance_max_boost_db, 1.0), 0.0, 1.0))
            low_rms = float(np.sqrt(np.mean(warmth_band * warmth_band) + 1e-12))
            mid_rms = float(np.sqrt(np.mean(boxy_band * boxy_band) + 1e-12))
            prox_ratio = low_rms / (mid_rms + 1e-6)
            # Cardioid close-up speech usually has prox_ratio >= 0.85; distant speech drops toward ~0.3-0.5
            prox_loss = float(np.clip((0.85 - prox_ratio) / 0.55, 0.0, 1.0))
            est_dist = 0.72 * boost_factor + 0.28 * prox_loss

            tau_dist = 0.22
            a_dist = 1.0 - math.exp(-block_sec / tau_dist)
            self._distance_score += a_dist * (est_dist - self._distance_score)
        elif freeze_boost:
            # Far-end speaker bleed detected: quickly drop positive boost back to 0 dB so residual
            # echo from friends on Discord is NEVER amplified!
            self._speech_hangover = 0
            target_gain_db = min(self._gain_db, 0.0)
            self._distance_score *= math.exp(-block_sec / 0.35)
        else:
            # FREEZE gain during silence — zero noise pumping!
            if self._speech_hangover > 0:
                self._speech_hangover -= n
                target_gain_db = self._gain_db
            else:
                # Very gentle drift down toward 0 dB only after long silence (>250 ms) so next phrase starts clean
                target_gain_db = self._gain_db * math.exp(-block_sec / 4.5)
                self._distance_score *= math.exp(-block_sec / 6.0)

        # Smooth gain transition (fast cut on echo or sudden loudness, smooth boost when leaning back)
        tau_gain = 0.035 if freeze_boost else (0.055 if target_gain_db < self._gain_db else 0.240)
        alpha_gain = 1.0 - math.exp(-block_sec / max(tau_gain, 1e-4))
        new_gain_db = self._gain_db + alpha_gain * (target_gain_db - self._gain_db)

        # 1. Dynamic Proximity & Room-Distance Tone Shaping (blended cleanly without filter coefficient pops)
        prox_amt = float(np.clip(cfg.distance_proximity_restore, 0.0, 1.0)) * self._distance_score
        if prox_amt > 0.02:
            # Restore cardioid warmth (+4.5 dB max at 150 Hz), cut distant room boxiness (-3.0 dB at 480 Hz),
            # lift consonant presence (+2.8 dB at 3.2 kHz)
            y = (
                x
                + (0.68 * prox_amt) * warmth_band
                - (0.32 * prox_amt) * boxy_band
                + (0.36 * prox_amt) * clarity_band
            )
        else:
            y = x

        # 2. Apply smooth per-sample Auto-Leveler gain ramp
        g_start = 10.0 ** (self._gain_db / 20.0)
        g_end = 10.0 ** (new_gain_db / 20.0)
        ramp = np.linspace(g_start, g_end, n, dtype=np.float64)
        y = y * ramp
        self._gain_db = new_gain_db

        # 3. Gentle De-Reverb / Room-Tail Expander when speaking far away (reduces distant roominess)
        if self._distance_score > 0.35 and cfg.distance_proximity_restore > 0.1:
            post_rms = float(np.sqrt(np.mean(y * y) + 1e-12))
            self._dereverb_env = (
                0.70 * self._dereverb_env + 0.30 * post_rms
                if post_rms > self._dereverb_env
                else 0.94 * self._dereverb_env + 0.06 * post_rms
            )
            # When trailing reverberant tail drops well below recent speech peak, tighten it slightly
            if self._dereverb_env > 0.02 and post_rms < self._dereverb_env * 0.42:
                tighten = 1.0 - 0.32 * self._distance_score * cfg.distance_proximity_restore
                y = y * max(tighten, 0.55)

        # C1-continuous soft safety protection before entering main broadcast compressor/limiter
        y = soft_knee_limit(y, ceiling=0.95, knee_ratio=0.78)

        self.applied_gain_db = new_gain_db
        self.distance_score = self._distance_score
        if self._distance_score >= 0.52:
            self.distance_label = "Longe"
        elif self._distance_score >= 0.24:
            self.distance_label = "Médio"
        else:
            self.distance_label = "Perto"

        return np.clip(y, -1.0, 1.0).astype(np.float32, copy=False)
