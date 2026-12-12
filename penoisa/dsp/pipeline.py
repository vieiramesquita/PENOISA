"""Unified real-time audio pipelines (InputPipeline now, extensible BasePipeline for OutputPipeline v0.2)."""

from __future__ import annotations

import math
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import numpy as np

from penoisa.config import PeripheralProfile
from penoisa.dsp.aec import AcousticEchoCanceller
from penoisa.dsp.denoisers import DenoiserManager
from penoisa.dsp.distance import DistanceCompensator
from penoisa.dsp.env_shield import AdaptiveEnvironmentShield
from penoisa.dsp.studio_enhancer import StudioVoiceEnhancer
from penoisa.dsp.voice_chain import CalibrationNotchBank, VoiceChainProcessor
from penoisa.dsp.voice_fx import VoiceFXProcessor


def _rms_db(x: np.ndarray) -> float:
    rms = float(np.sqrt(np.mean(x.astype(np.float64) ** 2) + 1e-12))
    return max(20.0 * math.log10(rms), -96.0)


def _peak_db(x: np.ndarray) -> float:
    peak = float(np.max(np.abs(x))) if x.size else 0.0
    return max(20.0 * math.log10(peak + 1e-12), -96.0)


class _FastSpectrumAnalyzer:
    """Precomputed matrix-projection log-band FFT analyzer (~8x faster than per-band masking)."""

    def __init__(self, n_fft: int = 480, n_bands: int = 48, sr: int = 48000) -> None:
        self.n_fft = n_fft
        self._win = np.hanning(n_fft).astype(np.float32)
        freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
        edges = np.geomspace(50.0, min(sr * 0.45, 18000.0), n_bands + 1)
        proj = np.zeros((n_bands, freqs.size), dtype=np.float32)
        for i in range(n_bands):
            mask = (freqs >= edges[i]) & (freqs < edges[i + 1])
            if np.any(mask):
                proj[i, mask] = 1.0 / float(np.sum(mask))
            else:
                proj[i, min(i + 1, freqs.size - 1)] = 1.0
        self._proj = proj
        self._scale = np.float32(2.0 / n_fft)

    def compute(self, x: np.ndarray) -> np.ndarray:
        if x.size == self.n_fft:
            buf = x
        elif x.size > self.n_fft:
            buf = x[: self.n_fft]
        else:
            buf = np.zeros(self.n_fft, dtype=np.float32)
            buf[: x.size] = x
        mag = np.abs(np.fft.rfft(buf * self._win)).astype(np.float32) * self._scale
        band_mag = self._proj @ mag
        return np.maximum(20.0 * np.log10(band_mag + 1e-7), -80.0).astype(np.float32)


@dataclass
class PipelineMetrics:
    """Thread-safe snapshot of real-time telemetry for the desktop UI."""

    input_rms_db: float = -96.0
    input_peak_db: float = -96.0
    output_rms_db: float = -96.0
    output_peak_db: float = -96.0
    noise_reduction_db: float = 0.0
    aec_erle_db: float = 0.0
    aec_far_active: bool = False
    distance_gain_db: float = 0.0
    distance_score: float = 0.0
    distance_label: str = "Perto"
    dereverb_db: float = 0.0
    tone_correction_db: float = 0.0
    env_suppression_db: float = 0.0
    env_intruder: bool = False
    env_reason: str = "clean"
    env_floor_db: float = -60.0
    comp_gain_reduction_db: float = 0.0
    gate_open: bool = True
    vad_prob: float | None = None
    process_ms: float = 0.0
    cpu_load_pct: float = 0.0
    input_spectrum: np.ndarray = field(default_factory=lambda: np.full(48, -80.0, dtype=np.float32))
    output_spectrum: np.ndarray = field(default_factory=lambda: np.full(48, -80.0, dtype=np.float32))


class BaseAudioPipeline(ABC):
    """Base contract for PENOISA input and future output DSP pipelines."""

    def __init__(self, sample_rate: int = 48000) -> None:
        self.sample_rate = sample_rate
        self.metrics = PipelineMetrics()

    @abstractmethod
    def process_block(self, audio: np.ndarray) -> np.ndarray:
        """Process one audio block and return processed audio of identical shape."""

    @abstractmethod
    def reset(self) -> None:
        """Clear stateful buffers and filter histories."""


class InputPipeline(BaseAudioPipeline):
    """Full microphone enhancement pipeline:
    Input Gain -> Room Calibration Notches -> Spectral Pre-Clean + Neural Denoiser
    -> Broadcast Voice Chain -> Creative Voice FX.
    """

    def __init__(self, profile: PeripheralProfile, sample_rate: int = 48000) -> None:
        super().__init__(sample_rate)
        self.profile = profile
        self.aec = AcousticEchoCanceller(sample_rate=sample_rate)
        self.notches = CalibrationNotchBank(sample_rate=sample_rate)
        self.env_shield = AdaptiveEnvironmentShield(sample_rate=sample_rate)
        self.denoiser = DenoiserManager(sample_rate=sample_rate)
        self.studio_enhancer = StudioVoiceEnhancer(sample_rate=sample_rate)
        self.distance = DistanceCompensator(sample_rate=sample_rate)
        self.voice_chain = VoiceChainProcessor(sample_rate=sample_rate)
        self.voice_fx = VoiceFXProcessor(sample_rate=sample_rate)
        self._spec_analyzer = _FastSpectrumAnalyzer(n_fft=480, n_bands=48, sr=sample_rate)
        self._apply_profile_calibration(profile)
        self._frame_counter = 0

    def _apply_profile_calibration(self, profile: PeripheralProfile) -> None:
        cal = profile.calibration
        if cal.calibrated and profile.denoiser.use_calibration_notches:
            self.notches.set_frequencies(cal.notch_freqs_hz)
        else:
            self.notches.set_frequencies([])
        self.denoiser.apply_calibration(cal)

    def update_profile(self, profile: PeripheralProfile) -> None:
        self.profile = profile
        self._apply_profile_calibration(profile)

    def preload(self) -> None:
        """Preload active denoiser model before starting the live audio stream."""
        self.denoiser.preload(self.profile.denoiser.backend)

    def reset_tone_profile(self) -> None:
        """Reset only the adaptive microphone tone-matcher fingerprint."""
        self.studio_enhancer.reset_tone_profile()

    def reset(self) -> None:
        self.aec.reset()
        self.notches.reset()
        self.env_shield.reset()
        self.denoiser.reset()
        self.studio_enhancer.reset()
        self.distance.reset()
        self.voice_chain.reset()
        self.voice_fx.reset()

    def process_block(self, audio: np.ndarray, far_end: np.ndarray | None = None) -> np.ndarray:
        t0 = time.perf_counter()
        raw = np.asarray(audio, dtype=np.float32).reshape(-1)
        if raw.size == 0:
            return raw

        prof = self.profile
        # Input trim gain
        if abs(prof.input_gain_db) > 1e-3:
            gain = float(10.0 ** (prof.input_gain_db / 20.0))
            x = np.clip(raw * gain, -1.0, 1.0)
        else:
            x = raw

        in_rms = _rms_db(x)
        in_peak = _peak_db(x)

        if prof.muted:
            out = np.zeros_like(x)
            nr_db = 0.0
            aec_db = 0.0
            aec_active = False
            gr_db = 0.0
            gate_open = False
            vad = 0.0
        elif prof.bypass:
            out = x
            nr_db = 0.0
            aec_db = 0.0
            aec_active = False
            gr_db = 0.0
            gate_open = True
            vad = None
        else:
            # 0. Acoustic Echo Cancellation (cancels Discord/speaker bleed before denoiser)
            if prof.denoiser.aec_enabled and far_end is not None:
                y = self.aec.process(x, far_end, strength=prof.denoiser.aec_strength)
                aec_db = self.aec.last_erle_db
                aec_active = self.aec.far_end_active
                aec_echo_dom = self.aec.echo_dominant
            else:
                y = x
                aec_db = 0.0
                aec_active = False
                aec_echo_dom = False

            # 1. Learned room/USB tonal hum notches
            y = self.notches.process(y) if prof.denoiser.use_calibration_notches else y

            # 1b. Adaptive Environment Shield Pre-Clean (catches door slams & truck rumble BEFORE neural denoiser!)
            if prof.env_shield.enabled:
                y = self.env_shield.pre_clean(y, prof.env_shield)

            # 2. Neural + spectral noise suppression
            y = self.denoiser.process(y, prof.denoiser, calibration=prof.calibration)
            denoised_rms = _rms_db(y)
            nr_db = max(0.0, in_rms - denoised_rms)
            vad = self.denoiser.last_vad_prob

            # 2a-pre. Adaptive Environment Shield Post-Isolate (blocks background kids/voices & adapts ambient gate)
            if prof.env_shield.enabled:
                y = self.env_shield.post_isolate(
                    y,
                    prof.env_shield,
                    voiceprint=prof.voiceprint,
                    vad_prob=vad,
                    freeze_adapt=aec_echo_dom,
                )
                env_intruder = self.env_shield.intruder_detected
                env_gate_boost = self.env_shield.gate_boost_db
            else:
                env_intruder = False
                env_gate_boost = 0.0

            freeze_downstream = aec_echo_dom or env_intruder

            # 2a. Studio Voice Restorer (De-Reverb + Adaptive Tone Matcher + Warmth/Air Exciter + Multiband)
            # Runs right after denoiser so compression/AGC never pumps up room reverb tails!
            if prof.studio_enhancer.enabled:
                y = self.studio_enhancer.process(
                    y,
                    prof.studio_enhancer,
                    vad_prob=vad,
                    freeze_adapt=freeze_downstream,
                )

            # 2b. Adaptive Distance / Reclined-Chair Auto-Leveler & Proximity Restore (post-denoiser!)
            # Strictly freeze boost on AEC far-end bleed OR background voices/impacts/traffic!
            if prof.voice_chain.enabled and prof.voice_chain.distance_comp_enabled:
                y = self.distance.process(y, prof.voice_chain, vad_prob=vad, freeze_boost=freeze_downstream)

            # 3. Broadcast vocal chain (HPF, EQ, De-Esser, Echo/Env-Aware Gate, Compressor, Limiter)
            echo_gate_boost = (16.0 * prof.denoiser.aec_strength) if aec_echo_dom else 0.0
            total_gate_boost = max(echo_gate_boost, env_gate_boost)
            y = self.voice_chain.process(
                y, prof.voice_chain, vad_prob=vad, echo_gate_boost_db=total_gate_boost
            )
            gr_db = self.voice_chain.gain_reduction_db
            gate_open = self.voice_chain.gate_open

            # 4. Creative voice FX (Radio, Robot, Cyborg, Megaphone, Studio, Clean)
            out = self.voice_fx.process(y, prof.voice_fx)

        # Safety guard against any non-finite values
        if not np.all(np.isfinite(out)):
            out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        block_ms = (raw.size / self.sample_rate) * 1000.0

        # Update spectrum every 3rd block (~33 Hz, matching 30 FPS UI) using precomputed matrix projection
        self._frame_counter += 1
        if self._frame_counter % 3 == 0:
            in_spec = self._spec_analyzer.compute(x)
            out_spec = self._spec_analyzer.compute(out)
            self.metrics.input_spectrum = 0.55 * self.metrics.input_spectrum + 0.45 * in_spec
            self.metrics.output_spectrum = 0.55 * self.metrics.output_spectrum + 0.45 * out_spec

        self.metrics.input_rms_db = in_rms
        self.metrics.input_peak_db = in_peak
        self.metrics.output_rms_db = _rms_db(out)
        self.metrics.output_peak_db = _peak_db(out)
        self.metrics.noise_reduction_db = 0.8 * self.metrics.noise_reduction_db + 0.2 * nr_db
        self.metrics.aec_erle_db = aec_db
        self.metrics.aec_far_active = aec_active
        self.metrics.distance_gain_db = self.distance.applied_gain_db if not prof.bypass else 0.0
        self.metrics.distance_score = self.distance.distance_score if not prof.bypass else 0.0
        self.metrics.distance_label = self.distance.distance_label if not prof.bypass else "OFF"
        self.metrics.dereverb_db = (
            self.studio_enhancer.last_dereverb_db
            if (not prof.bypass and not prof.muted and prof.studio_enhancer.enabled)
            else 0.0
        )
        self.metrics.tone_correction_db = (
            self.studio_enhancer.last_tone_correction_db
            if (not prof.bypass and not prof.muted and prof.studio_enhancer.enabled)
            else 0.0
        )
        env_on = not prof.bypass and not prof.muted and prof.env_shield.enabled
        self.metrics.env_suppression_db = self.env_shield.suppression_db if env_on else 0.0
        self.metrics.env_intruder = self.env_shield.intruder_detected if env_on else False
        self.metrics.env_reason = self.env_shield.status_reason if env_on else "clean"
        self.metrics.env_floor_db = self.env_shield.env_noise_floor_db if env_on else -60.0
        self.metrics.comp_gain_reduction_db = gr_db
        self.metrics.gate_open = gate_open
        self.metrics.vad_prob = vad
        self.metrics.process_ms = 0.85 * self.metrics.process_ms + 0.15 * elapsed_ms
        self.metrics.cpu_load_pct = min((self.metrics.process_ms / max(block_ms, 0.1)) * 100.0, 999.0)

        return out
