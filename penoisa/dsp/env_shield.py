"""Adaptive Environment Shield — real-time resilience to extra voices (kids/TV), sudden impacts (doors), and traffic.

Operates in two ultra-low-latency stages (< 0.5 ms total per 10 ms block on CPU):
  1. `pre_clean()` (Pre-Denoiser):
     - Sub-block (2 ms) Transient / Impact Suppressor: catches door slams, desk bumps, claps, and dropped
       objects BEFORE they saturate the neural denoiser or trigger AGC/Compressor pumping.
     - Dynamic Car/Truck Sub-Rumble Guard: detects non-stationary 30-185 Hz engine rumble surges (passing
       trucks, revving cars, motorcycles) and smoothly engages an adaptive 185 Hz HPF + low-band cut.
  2. `post_isolate()` (Post-Denoiser):
     - Target-Speaker Voice Isolation: matches live pitch (F0), 12-band normalized spectral voiceprint,
       and relative proximity level against the user's learned VoiceprintCalibration (or auto-learned
       primary speaker profile) to reject background children's voices, family/colleagues, and TV.
     - Continuous Minimum-Statistics Ambient Floor Tracker: auto-adjusts the downstream Noise Gate
       threshold as the room gets louder/quieter (rain, traffic, fans, changing rooms) and blocks
       non-harmonic street/traffic bursts.
     - Exports `intruder_detected` and `gate_boost_db` so downstream StudioVoiceEnhancer and
       DistanceCompensator NEVER adapt to or amplify kids' voices, door slams, or passing trucks!
"""

from __future__ import annotations

import math

import numpy as np
from scipy import signal

from penoisa.audio.calibration import (
    VOICEPRINT_BAND_EDGES_HZ,
    estimate_pitch_and_harmonicity,
)
from penoisa.config import EnvShieldSettings, VoiceprintCalibration


class AdaptiveEnvironmentShield:
    """Stateful real-time environmental resilience & target-speaker isolation processor."""

    def __init__(self, sample_rate: int = 48000) -> None:
        self.sample_rate = sample_rate

        # Pre-clean rolling buffer (1024 samples = 21.3 ms) for harmonicity protection on speech plosives
        self._pre_roll = np.zeros(1024, dtype=np.float64)
        # Post-denoiser rolling buffer (1024 samples) for clean F0 + 12-band voiceprint matching
        self._post_roll = np.zeros(1024, dtype=np.float64)

        # Precomputed 512-pt Hann FFT -> 12-band voiceprint projection matrix (~0.04 ms/block)
        self._vp_nfft = 512
        self._vp_win = np.hanning(self._vp_nfft).astype(np.float64)
        freqs = np.fft.rfftfreq(self._vp_nfft, d=1.0 / sample_rate)
        proj = np.zeros((12, freqs.size), dtype=np.float64)
        for i in range(12):
            lo, hi = VOICEPRINT_BAND_EDGES_HZ[i], VOICEPRINT_BAND_EDGES_HZ[i + 1]
            mask = (freqs >= lo) & (freqs < hi)
            if np.any(mask):
                proj[i, mask] = 1.0 / float(np.sum(mask))
            else:
                idx = int(np.argmin(np.abs(freqs - math.sqrt(lo * hi))))
                proj[i, idx] = 1.0
        self._vp_proj = proj

        # Pre-clean filters: sub-rumble detector (25-95 Hz, strictly below human male F0!), voice core (160-3200 Hz), dynamic 165 Hz HPF
        self._sub_sos = signal.butter(2, [25.0, 95.0], btype="bandpass", fs=sample_rate, output="sos")
        self._sub_zi = np.zeros((self._sub_sos.shape[0], 2), dtype=np.float64)

        self._core_sos = signal.butter(2, [160.0, 3200.0], btype="bandpass", fs=sample_rate, output="sos")
        self._core_zi = np.zeros((self._core_sos.shape[0], 2), dtype=np.float64)

        self._rumble_hpf_sos = signal.butter(4, 165.0, btype="highpass", fs=sample_rate, output="sos")
        self._rumble_hpf_zi = np.zeros((self._rumble_hpf_sos.shape[0], 2), dtype=np.float64)

        # Pre-clean state (transient & traffic rumble)
        self._slow_rms_env = 0.006
        self._trans_gain = 1.0
        self._rumble_blend = 0.0
        self._impact_hold_blocks = 0
        self._traffic_hold_blocks = 0

        # Post-isolate state (target speaker + continuous adaptive ambient floor)
        self._env_floor_db = -60.0
        self._iso_gain = 1.0
        self._user_hangover = 0
        self._auto_f0_hz = 155.0
        self._auto_speech_db = -22.0
        self._auto_vec = np.zeros(12, dtype=np.float64)
        self._auto_frames = 0

        # Live telemetry & downstream coordination flags
        self.intruder_detected: bool = False
        self.gate_boost_db: float = 0.0
        self.env_noise_floor_db: float = -60.0
        self.suppression_db: float = 0.0
        self.target_score: float = 1.0
        self.status_reason: str = "clean"  # "clean" | "voice" | "impact" | "traffic"

    def reset(self) -> None:
        self._pre_roll.fill(0.0)
        self._post_roll.fill(0.0)
        self._sub_zi.fill(0.0)
        self._core_zi.fill(0.0)
        self._rumble_hpf_zi.fill(0.0)
        self._slow_rms_env = 0.006
        self._trans_gain = 1.0
        self._rumble_blend = 0.0
        self._impact_hold_blocks = 0
        self._traffic_hold_blocks = 0
        self._env_floor_db = -60.0
        self._iso_gain = 1.0
        self._user_hangover = 0
        self._auto_f0_hz = 155.0
        self._auto_speech_db = -22.0
        self._auto_vec.fill(0.0)
        self._auto_frames = 0
        self.intruder_detected = False
        self.gate_boost_db = 0.0
        self.env_noise_floor_db = -60.0
        self.suppression_db = 0.0
        self.target_score = 1.0
        self.status_reason = "clean"

    def _fast_voiceprint_vec(self, buf: np.ndarray) -> np.ndarray:
        seg = buf[-self._vp_nfft :]
        spec = np.fft.rfft(seg * self._vp_win)
        pow_spec = spec.real * spec.real + spec.imag * spec.imag + 1e-12
        band_pow = self._vp_proj @ pow_spec
        v_db = 10.0 * np.log10(band_pow + 1e-12)
        v_c = v_db - float(np.mean(v_db))
        return v_c / (float(np.linalg.norm(v_c)) + 1e-6)

    def pre_clean(self, audio: np.ndarray, cfg: EnvShieldSettings) -> np.ndarray:
        """Stage A (Pre-Denoiser): suppress sudden impacts (door slams) & non-stationary truck/car rumble."""
        n = audio.size
        if not cfg.enabled or n == 0:
            self._impact_hold_blocks = 0
            self._traffic_hold_blocks = 0
            return audio

        x = audio.astype(np.float64, copy=False)
        # Update pre-clean rolling buffer for harmonicity check (protects voiced speech plosives)
        if n >= self._pre_roll.size:
            self._pre_roll[:] = x[-self._pre_roll.size :]
        else:
            self._pre_roll[:-n] = self._pre_roll[n:]
            self._pre_roll[-n:] = x

        sub_band, self._sub_zi = signal.sosfilt(self._sub_sos, x, zi=self._sub_zi)
        core_band, self._core_zi = signal.sosfilt(self._core_sos, x, zi=self._core_zi)
        hpf_x, self._rumble_hpf_zi = signal.sosfilt(self._rumble_hpf_sos, x, zi=self._rumble_hpf_zi)

        full_rms = float(np.sqrt(np.mean(x * x) + 1e-12))
        sub_rms = float(np.sqrt(np.mean(sub_band * sub_band) + 1e-12))
        core_rms = float(np.sqrt(np.mean(core_band * core_band) + 1e-12))
        rumble_ratio = sub_rms / (core_rms + 1e-6)

        _, harm = estimate_pitch_and_harmonicity(self._pre_roll, sample_rate=self.sample_rate)

        y = x.copy()
        trans_amt = float(np.clip(cfg.transient_suppress, 0.0, 1.0))
        traffic_amt = float(np.clip(cfg.traffic_adapt, 0.0, 1.0))

        # --- 1. Sub-block (2 ms = 96 samples) Door-Slam / Impact Suppressor ---
        impact_now = False
        if trans_amt > 0.01:
            sub_len = 96  # 2.0 ms at 48 kHz
            sub_sec = sub_len / self.sample_rate
            floor_g = max(0.06, 1.0 - 0.92 * trans_amt)
            out_gain = np.empty(n, dtype=np.float64)
            pos = 0
            while pos < n:
                end = min(pos + sub_len, n)
                seg = y[pos:end]
                seg_sub = sub_band[pos:end]
                r_seg = float(np.sqrt(np.mean(seg * seg) + 1e-12))
                p_seg = float(np.max(np.abs(seg)))
                crest = p_seg / (r_seg + 1e-7)
                seg_sub_ratio = float(np.sqrt(np.mean(seg_sub * seg_sub) + 1e-12)) / (r_seg + 1e-6)

                # Sudden impact: rapid >3.2x jump above local baseline with impulsive crest or heavy thump,
                # and low vocal periodicity (or sub-95 Hz door-slam/desk-bump thump!)
                is_jump = r_seg > max(self._slow_rms_env * 3.2, 0.032)
                is_impulsive = (crest > 3.1) or (seg_sub_ratio > 0.50) or (r_seg > max(self._slow_rms_env * 6.0, 0.14))
                is_non_vocal = (harm < 0.48) or (seg_sub_ratio > 0.45 and r_seg > max(self._slow_rms_env * 4.5, 0.06))

                if is_jump and is_impulsive and is_non_vocal:
                    impact_now = True
                    # Cap spike smoothly relative to local baseline
                    target_g = max(floor_g, min(self._slow_rms_env * 1.2 / (r_seg + 1e-7), 0.25))
                    target_g = (1.0 - trans_amt) + trans_amt * target_g
                else:
                    target_g = 1.0
                    # Only update slow baseline when not inside a sharp impact spike
                    tau_env = 0.045 if r_seg > self._slow_rms_env else 0.090
                    alpha_e = 1.0 - math.exp(-sub_sec / tau_env)
                    self._slow_rms_env += alpha_e * (r_seg - self._slow_rms_env)

                if target_g < self._trans_gain:
                    # Ultra-fast 0.25 ms (~12-sample) click-free attack catches the leading edge of door slams!
                    atk_n = min(12, end - pos)
                    new_g = target_g
                    out_gain[pos : pos + atk_n] = np.linspace(self._trans_gain, new_g, atk_n, dtype=np.float64)
                    if end - pos > atk_n:
                        out_gain[pos + atk_n : end] = new_g
                else:
                    alpha_g = 1.0 - math.exp(-sub_sec / 0.045)
                    new_g = self._trans_gain + alpha_g * (target_g - self._trans_gain)
                    out_gain[pos:end] = np.linspace(self._trans_gain, new_g, end - pos, dtype=np.float64)
                self._trans_gain = new_g
                pos = end

            y = y * out_gain

        if impact_now:
            self._impact_hold_blocks = 8  # ~80 ms slam tail protection
        elif self._impact_hold_blocks > 0:
            self._impact_hold_blocks -= 1

        # --- 2. Dynamic Car / Truck / Traffic Sub-Rumble Guard (25-165 Hz) ---
        traffic_now = False
        if traffic_amt > 0.01:
            # Passing truck / revving car: strong sub-95 Hz engine rumble without harmonic human speech
            heavy_rumble = (sub_rms > 0.010) and (rumble_ratio > 0.45) and (harm < 0.52)
            extreme_rumble = (sub_rms > 0.025) and (rumble_ratio > 1.15) and (harm < 0.65)
            if heavy_rumble or extreme_rumble or self._impact_hold_blocks > 0:
                traffic_now = heavy_rumble or extreme_rumble
                target_blend = traffic_amt if traffic_now else min(trans_amt, 0.85)
            else:
                target_blend = 0.0

            block_sec = n / self.sample_rate
            tau_r = 0.018 if target_blend > self._rumble_blend else 0.160
            alpha_r = 1.0 - math.exp(-block_sec / tau_r)
            new_blend = self._rumble_blend + alpha_r * (target_blend - self._rumble_blend)
            if new_blend > 0.01:
                blend_ramp = np.linspace(self._rumble_blend, new_blend, n, dtype=np.float64)
                # Blend in 185 Hz 4th-order HPF; if pure non-vocal truck rumble, also trim residual energy
                y = (1.0 - blend_ramp) * y + blend_ramp * (hpf_x * self._trans_gain)
                if traffic_now and core_rms < sub_rms * 0.95:
                    y = y * max(1.0 - 0.55 * traffic_amt, 0.30)
            self._rumble_blend = new_blend

        if traffic_now:
            self._traffic_hold_blocks = 12  # ~120 ms smooth traffic memory
        elif self._traffic_hold_blocks > 0:
            self._traffic_hold_blocks -= 1

        return np.clip(y, -1.0, 1.0).astype(np.float32, copy=False)

    def post_isolate(
        self,
        audio: np.ndarray,
        cfg: EnvShieldSettings,
        voiceprint: VoiceprintCalibration | None = None,
        vad_prob: float | None = None,
        freeze_adapt: bool = False,
    ) -> np.ndarray:
        """Stage B (Post-Denoiser): target-speaker voice isolation & continuous ambient floor adaptation."""
        n = audio.size
        if not cfg.enabled or n == 0:
            self.intruder_detected = False
            self.gate_boost_db = 0.0
            self.suppression_db = 0.0
            self.target_score = 1.0
            self.status_reason = "clean"
            return audio

        x = audio.astype(np.float64, copy=False)
        block_sec = n / self.sample_rate

        if n >= self._post_roll.size:
            self._post_roll[:] = x[-self._post_roll.size :]
        else:
            self._post_roll[:-n] = self._post_roll[n:]
            self._post_roll[-n:] = x

        rms = float(np.sqrt(np.mean(x * x) + 1e-12))
        in_db = 20.0 * math.log10(max(rms, 1e-7))

        f0_hz, harm = estimate_pitch_and_harmonicity(self._post_roll, sample_rate=self.sample_rate)
        v_vec = self._fast_voiceprint_vec(self._post_roll)

        iso_amt = float(np.clip(cfg.voice_isolation, 0.0, 1.0))
        traffic_amt = float(np.clip(cfg.traffic_adapt, 0.0, 1.0))
        has_vp = (
            voiceprint is not None
            and voiceprint.calibrated
            and len(voiceprint.spectral_profile) == 12
        )

        # --- 1. Evaluate Target-Speaker Score S in [0, 1] ---
        is_audible = in_db > -52.0
        reason = "clean"
        score = 1.0

        if is_audible and not freeze_adapt:
            if has_vp and voiceprint is not None:
                ref_f0 = max(float(voiceprint.f0_hz), 75.0)
                ref_db = float(voiceprint.speech_rms_db)
                ref_vec = np.asarray(voiceprint.spectral_profile, dtype=np.float64)

                cos_sim = float(np.dot(v_vec, ref_vec))
                spec_score = float(np.clip((cos_sim - 0.25) / 0.52, 0.0, 1.0))

                db_below = ref_db - in_db
                lvl_score = float(np.clip(1.0 - max(0.0, db_below - 7.5) / 14.0, 0.0, 1.0))

                if harm >= 0.40 and f0_hz >= 75.0:
                    st_diff = abs(12.0 * math.log2(f0_hz / ref_f0))
                    # Natural speech variation fits inside +-5.5 semitones; children/other voices diverge > 8-15 st
                    p_score = float(np.clip(1.0 - max(0.0, st_diff - 5.2) / 4.8, 0.0, 1.0))
                    score = 0.48 * p_score + 0.30 * spec_score + 0.22 * lvl_score
                    # Hard intruder guard: even a LOUD child screaming nearby (> 9 st pitch mismatch!) is blocked
                    if p_score < 0.18:
                        score = min(score, 0.18)
                        reason = "voice"
                    elif lvl_score < 0.18 and spec_score < 0.65:
                        score = min(score, 0.22)
                        reason = "voice"
                else:
                    # Unvoiced consonants vs non-harmonic random noise/traffic/impacts
                    if self._user_hangover > 0:
                        score = max(0.76, spec_score)
                    else:
                        score = 0.45 * spec_score + 0.45 * lvl_score
                        if harm < 0.30 and (self._traffic_hold_blocks > 0 or self._impact_hold_blocks > 0):
                            score = min(score, 0.15)
                            reason = "impact" if self._impact_hold_blocks > 0 else "traffic"
                        elif harm < 0.32 and score < 0.52:
                            reason = "traffic"
            else:
                # Zero-setup Auto-Adaptive Mode: locks onto the loudest close-mic'd harmonic speaker
                if harm >= 0.50 and in_db > max(self._env_floor_db + 10.0, -34.0):
                    if self._auto_frames < 25:
                        # Initial fast lock-on during first ~0.25 s of speech
                        a_init = 0.15
                        self._auto_f0_hz = (1.0 - a_init) * self._auto_f0_hz + a_init * f0_hz if self._auto_frames > 0 else f0_hz
                        self._auto_speech_db = (1.0 - a_init) * self._auto_speech_db + a_init * in_db if self._auto_frames > 0 else in_db
                        self._auto_vec = (1.0 - a_init) * self._auto_vec + a_init * v_vec if self._auto_frames > 0 else v_vec.copy()
                        self._auto_vec /= float(np.linalg.norm(self._auto_vec)) + 1e-6
                        self._auto_frames += 1
                        score = 1.0
                    else:
                        st_diff = abs(12.0 * math.log2(max(f0_hz, 75.0) / max(self._auto_f0_hz, 75.0)))
                        db_below = self._auto_speech_db - in_db
                        cos_sim = float(np.dot(v_vec, self._auto_vec))
                        p_score = float(np.clip(1.0 - max(0.0, st_diff - 6.5) / 5.5, 0.0, 1.0))
                        lvl_score = float(np.clip(1.0 - max(0.0, db_below - 9.0) / 13.0, 0.0, 1.0))
                        spec_score = float(np.clip((cos_sim - 0.20) / 0.55, 0.0, 1.0))
                        score = 0.42 * p_score + 0.33 * lvl_score + 0.25 * spec_score
                        if p_score < 0.15 and f0_hz > self._auto_f0_hz * 1.65:
                            # Clearly higher-pitched background voice (e.g. child) vs auto-learned adult
                            score = min(score, 0.22)
                            reason = "voice"
                        elif db_below > 14.0 and spec_score < 0.60:
                            score = min(score, 0.25)
                            reason = "voice"
                        elif score >= 0.65:
                            # Gently track primary speaker drift
                            self._auto_f0_hz = 0.985 * self._auto_f0_hz + 0.015 * f0_hz
                            self._auto_speech_db = 0.985 * self._auto_speech_db + 0.015 * in_db
                            self._auto_vec = 0.985 * self._auto_vec + 0.015 * v_vec
                            self._auto_vec /= float(np.linalg.norm(self._auto_vec)) + 1e-6
                elif harm >= 0.42 and self._auto_frames >= 25:
                    # Quieter voiced signal (likely background chatter / child in next room)
                    db_below = self._auto_speech_db - in_db
                    st_diff = abs(12.0 * math.log2(max(f0_hz, 75.0) / max(self._auto_f0_hz, 75.0)))
                    if db_below > 11.0 or st_diff > 9.5:
                        score = 0.22
                        reason = "voice"
                elif self._user_hangover > 0:
                    score = 0.80
                else:
                    # Non-harmonic noise burst (street/traffic/door tail) while user is silent
                    if self._impact_hold_blocks > 0:
                        score = 0.12
                        reason = "impact"
                    elif self._traffic_hold_blocks > 0:
                        score = 0.15
                        reason = "traffic"
                    elif harm < 0.32 and (vad_prob is None or vad_prob < 0.45):
                        score = 0.25
                        reason = "traffic"
        elif freeze_adapt:
            score = 0.25

        # --- 2. Update User Speech Hangover (190 ms protects soft consonants & word endings) ---
        is_target_now = is_audible and (score >= 0.48) and (self._impact_hold_blocks == 0)
        if is_target_now:
            self._user_hangover = int(self.sample_rate * 0.19)
            reason = "clean"
        elif self._user_hangover > 0:
            self._user_hangover = max(0, self._user_hangover - n)

        # --- 3. Continuous Minimum-Statistics Adaptive Environmental Floor ---
        # Tracks changing ambient noise (sudden rain, passing trucks, moving to noisy room)
        if (not is_target_now) and (self._user_hangover == 0) and (not freeze_adapt):
            if in_db < self._env_floor_db:
                tau_f = 0.35  # Drop quickly when street/room quiets down
            else:
                tau_f = 1.20  # Adapt upward smoothly when persistent ambient noise rises
            alpha_f = 1.0 - math.exp(-block_sec / tau_f)
            self._env_floor_db += alpha_f * (float(np.clip(in_db, -72.0, -24.0)) - self._env_floor_db)

        self.env_noise_floor_db = self._env_floor_db

        # Auto-adjust downstream noise gate offset whenever ambient floor exceeds quiet baseline (-52 dB)
        ambient_excess = max(0.0, self._env_floor_db - (-52.0))
        adaptive_gate = float(np.clip(ambient_excess * 0.85 * traffic_amt, 0.0, 16.0))

        # --- 4. Smooth Intruder / Impact / Traffic Attenuation ---
        suppress_active = (
            is_audible
            and (score < 0.48)
            and (self._user_hangover == 0)
            and (not freeze_adapt)
        )

        if suppress_active:
            if reason == "voice":
                strength = iso_amt * (1.0 if has_vp else 0.78)
            elif reason == "impact":
                strength = float(np.clip(cfg.transient_suppress, 0.0, 1.0))
            else:
                strength = max(traffic_amt, iso_amt * 0.65)
            # Deeper suppression when score is very low (confident intruder / kid / truck)
            depth = float(np.clip((0.48 - score) / 0.28, 0.0, 1.0)) * strength
            target_g = max(0.03, 1.0 - 0.96 * depth)
        else:
            target_g = 1.0

        # Fast 6 ms attack-open when user begins talking; smooth 16 ms ducking on background intruders
        tau_iso = 0.006 if target_g > self._iso_gain else 0.016
        alpha_iso = 1.0 - math.exp(-block_sec / max(tau_iso, 1e-4))
        new_iso = self._iso_gain + alpha_iso * (target_g - self._iso_gain)
        if abs(new_iso - 1.0) > 1e-4 or abs(self._iso_gain - 1.0) > 1e-4:
            ramp = np.linspace(self._iso_gain, new_iso, n, dtype=np.float64)
            y = x * ramp
        else:
            y = x
        self._iso_gain = new_iso

        # Coordinate downstream modules so intruders NEVER get boosted (+14 dB) or learned by Auto-EQ!
        self.intruder_detected = bool(
            suppress_active or self._impact_hold_blocks > 0 or self._traffic_hold_blocks > 0
        )
        intruder_gate_extra = (12.0 * max(iso_amt, traffic_amt)) if suppress_active else 0.0
        self.gate_boost_db = max(adaptive_gate, intruder_gate_extra)
        self.target_score = float(score)
        self.status_reason = reason if self.intruder_detected else "clean"
        inst_supp_db = max(0.0, -20.0 * math.log10(max(self._iso_gain, 0.01)))
        self.suppression_db = 0.78 * self.suppression_db + 0.22 * inst_supp_db

        return np.clip(y, -1.0, 1.0).astype(np.float32, copy=False)
