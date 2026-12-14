"""Configuration models, peripheral profiles, and built-in presets for PENOISA."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

CONFIG_DIR = Path.home() / ".penoisa"
PROFILES_DIR = CONFIG_DIR / "profiles"
APP_STATE_FILE = CONFIG_DIR / "state.json"
CUSTOM_PRESETS_FILE = CONFIG_DIR / "custom_presets.json"

DenoiserBackend = Literal["deepfilternet3", "rnnoise", "spectral_gate", "off"]
VoiceFXMode = Literal[
    "clean",
    "studio",
    "radio",
    "robot",
    "cyborg",
    "megaphone",
    "telephone",
    "anime",
    "demon",
    "space",
    "cave",
]


class NoiseCalibration(BaseModel):
    """Learned acoustic noise profile for a specific microphone + room."""

    calibrated: bool = False
    calibrated_at: str = ""
    noise_floor_db: float = -60.0
    notch_freqs_hz: list[float] = Field(default_factory=list)
    spectral_noise_mag: list[float] = Field(default_factory=list)
    sample_rate: int = 48000


class VoiceprintCalibration(BaseModel):
    """Learned personal vocal fingerprint for target-speaker isolation (blocks kids / background voices)."""

    calibrated: bool = False
    calibrated_at: str = ""
    f0_hz: float = 145.0
    f0_std_hz: float = 28.0
    speech_rms_db: float = -22.0
    low_mid_ratio: float = 0.85
    spectral_profile: list[float] = Field(default_factory=list)  # 12 normalized log-band voiceprint


class EnvShieldSettings(BaseModel):
    """Adaptive environment resilience: rejects extra voices (kids/TV), sudden impacts (doors), and traffic."""

    enabled: bool = True
    voice_isolation: float = Field(default=0.65, ge=0.0, le=1.0)     # Target-speaker isolation vs background voices
    transient_suppress: float = Field(default=0.70, ge=0.0, le=1.0)  # Door slams, desk bumps, claps, sharp impacts
    traffic_adapt: float = Field(default=0.65, ge=0.0, le=1.0)       # Trucks, revving cars, dynamic ambient floor


class DenoiserSettings(BaseModel):
    backend: DenoiserBackend = "deepfilternet3"
    strength: float = Field(default=1.0, ge=0.0, le=1.0)
    atten_lim_db: float = Field(default=40.0, ge=6.0, le=100.0)
    aec_enabled: bool = True
    aec_strength: float = Field(default=0.80, ge=0.0, le=1.0)
    use_calibration_notches: bool = True
    use_spectral_preclean: bool = True
    spectral_preclean_strength: float = Field(default=0.45, ge=0.0, le=1.0)


class VoiceChainSettings(BaseModel):
    enabled: bool = True
    hpf_hz: float = Field(default=80.0, ge=20.0, le=220.0)
    low_gain_db: float = Field(default=-1.5, ge=-12.0, le=12.0)
    mid_gain_db: float = Field(default=1.8, ge=-12.0, le=12.0)
    high_gain_db: float = Field(default=1.2, ge=-12.0, le=12.0)
    deesser_amount: float = Field(default=0.35, ge=0.0, le=1.0)
    gate_enabled: bool = True
    gate_threshold_db: float = Field(default=-50.0, ge=-75.0, le=-15.0)
    compressor_enabled: bool = True
    comp_threshold_db: float = Field(default=-20.0, ge=-45.0, le=-3.0)
    comp_ratio: float = Field(default=3.0, ge=1.0, le=12.0)
    makeup_gain_db: float = Field(default=3.5, ge=-12.0, le=18.0)
    limiter_ceiling_db: float = Field(default=-1.0, ge=-6.0, le=-0.1)
    # Adaptive Distance / Reclined-Chair Compensator
    distance_comp_enabled: bool = True
    distance_target_db: float = Field(default=-18.0, ge=-28.0, le=-10.0)
    distance_max_boost_db: float = Field(default=14.0, ge=0.0, le=20.0)
    distance_proximity_restore: float = Field(default=0.75, ge=0.0, le=1.0)


class VoiceFXSettings(BaseModel):
    mode: VoiceFXMode = "clean"
    mix: float = Field(default=1.0, ge=0.0, le=1.0)
    radio_static: float = Field(default=0.18, ge=0.0, le=1.0)
    radio_drive: float = Field(default=0.45, ge=0.0, le=1.0)
    radio_roger_beep: bool = True
    robot_freq_hz: float = Field(default=78.0, ge=25.0, le=220.0)
    robot_metallic: float = Field(default=0.65, ge=0.0, le=1.0)
    pitch_semitones: float = Field(default=0.0, ge=-12.0, le=12.0)


class StudioEnhancerSettings(BaseModel):
    """Studio-grade vocal restoration for cheap, thin, boxy, or reverberant microphones."""

    enabled: bool = True
    dereverb_amount: float = Field(default=0.45, ge=0.0, le=1.0)
    tone_match_amount: float = Field(default=0.60, ge=0.0, le=1.0)
    warmth_amount: float = Field(default=0.45, ge=0.0, le=1.0)
    clarity_air_amount: float = Field(default=0.45, ge=0.0, le=1.0)
    multiband_polish: float = Field(default=0.45, ge=0.0, le=1.0)


class PeripheralProfile(BaseModel):
    """Per-microphone saved configuration and learned noise fingerprint."""

    device_key: str
    device_name: str
    preset_name: str = "Studio Cristalino"
    bypass: bool = False
    muted: bool = False
    input_gain_db: float = Field(default=0.0, ge=-18.0, le=24.0)
    denoiser: DenoiserSettings = Field(default_factory=DenoiserSettings)
    env_shield: EnvShieldSettings = Field(default_factory=EnvShieldSettings)
    studio_enhancer: StudioEnhancerSettings = Field(default_factory=StudioEnhancerSettings)
    voice_chain: VoiceChainSettings = Field(default_factory=VoiceChainSettings)
    voice_fx: VoiceFXSettings = Field(default_factory=VoiceFXSettings)
    calibration: NoiseCalibration = Field(default_factory=NoiseCalibration)
    voiceprint: VoiceprintCalibration = Field(default_factory=VoiceprintCalibration)


class AppState(BaseModel):
    """Global persisted UI and routing state."""

    input_device: str = ""
    output_device: str = ""
    monitor_device: str = ""
    monitor_enabled: bool = False
    monitor_gain_db: float = Field(default=-6.0, ge=-30.0, le=6.0)
    # Output (Music/System) pipeline routing
    sys_capture_device: str = ""
    sys_playback_device: str = ""
    sample_rate: int = 48000
    block_size: int = 480  # 10 ms at 48 kHz
    auto_start_engine: bool = True
    always_start_studio: bool = True
    hotkeys_enabled: bool = True
    start_minimized: bool = False
    language: str = "en"
    check_updates_on_startup: bool = True
    skipped_update_version: str = ""


class OutputProfile(BaseModel):
    """Stereo output enhancement settings (Electronic music, Gaming, Discord Calls, AutoEQ)."""

    preset_name: str = "Eletrônica / Club Punch"
    bypass: bool = False
    autoeq_name: str = "Desligado (Flat)"
    autoeq_custom_path: str = ""
    sub_db: float = Field(default=3.5, ge=-12.0, le=12.0)       # 60 Hz low shelf
    kick_db: float = Field(default=2.0, ge=-12.0, le=12.0)      # 115 Hz peaking
    mid_db: float = Field(default=-0.8, ge=-12.0, le=12.0)      # 1 kHz peaking
    presence_db: float = Field(default=1.2, ge=-12.0, le=12.0)  # 4 kHz peaking
    air_db: float = Field(default=2.5, ge=-12.0, le=12.0)       # 11 kHz high shelf
    psycho_bass: float = Field(default=0.52, ge=0.0, le=1.0)    # Harmonic sub-bass punch
    bass_mono: bool = True                                       # Keep <130 Hz mono
    stereo_width: float = Field(default=1.25, ge=0.5, le=1.8)   # Mid/Side width for highs
    punch_comp: float = Field(default=0.35, ge=0.0, le=1.0)     # Bus glue/punch
    output_gain_db: float = Field(default=0.0, ge=-12.0, le=12.0)
    limiter_ceiling_db: float = Field(default=-0.5, ge=-6.0, le=-0.1)


OUTPUT_PROFILE_FILE = CONFIG_DIR / "output_profile.json"

OUTPUT_PRESETS: dict[str, dict] = {
    "Eletrônica / Club Punch": {
        "bypass": False,
        "sub_db": 3.5,
        "kick_db": 2.2,
        "mid_db": -0.8,
        "presence_db": 1.2,
        "air_db": 2.6,
        "psycho_bass": 0.55,
        "bass_mono": True,
        "stereo_width": 1.28,
        "punch_comp": 0.40,
        "output_gain_db": 0.5,
    },
    "Deep Bass Boost": {
        "bypass": False,
        "sub_db": 5.5,
        "kick_db": 3.0,
        "mid_db": -1.2,
        "presence_db": 0.5,
        "air_db": 1.5,
        "psycho_bass": 0.72,
        "bass_mono": True,
        "stereo_width": 1.15,
        "punch_comp": 0.45,
        "output_gain_db": 0.0,
    },
    "FPS / Passos (Jogos)": {
        "bypass": False,
        "sub_db": -2.5,
        "kick_db": -1.0,
        "mid_db": 1.0,
        "presence_db": 3.8,
        "air_db": 2.2,
        "psycho_bass": 0.0,
        "bass_mono": False,
        "stereo_width": 1.22,
        "punch_comp": 0.35,
        "output_gain_db": 1.0,
    },
    "Discord / Calls Claras": {
        "bypass": False,
        "sub_db": -3.0,
        "kick_db": -1.0,
        "mid_db": 2.2,
        "presence_db": 2.8,
        "air_db": 0.5,
        "psycho_bass": 0.0,
        "bass_mono": True,
        "stereo_width": 1.0,
        "punch_comp": 0.50,
        "output_gain_db": 1.5,
    },
    "Flat (Bypass)": {
        "bypass": True,
        "sub_db": 0.0,
        "kick_db": 0.0,
        "mid_db": 0.0,
        "presence_db": 0.0,
        "air_db": 0.0,
        "psycho_bass": 0.0,
        "bass_mono": False,
        "stereo_width": 1.0,
        "punch_comp": 0.0,
        "output_gain_db": 0.0,
    },
}


def load_output_profile() -> OutputProfile:
    ensure_config_dirs()
    if OUTPUT_PROFILE_FILE.exists():
        try:
            return OutputProfile.model_validate_json(OUTPUT_PROFILE_FILE.read_text(encoding="utf-8"))
        except Exception:
            pass
    return OutputProfile()


def save_output_profile(profile: OutputProfile) -> Path:
    ensure_config_dirs()
    OUTPUT_PROFILE_FILE.write_text(profile.model_dump_json(indent=2), encoding="utf-8")
    return OUTPUT_PROFILE_FILE


def apply_output_preset(profile: OutputProfile, preset_name: str) -> OutputProfile:
    spec = OUTPUT_PRESETS.get(preset_name)
    if not spec:
        return profile
    profile.preset_name = preset_name
    for k, v in spec.items():
        setattr(profile, k, v)
    return profile


def device_slug(device_name: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", device_name.strip().lower()).strip("_")
    return slug or "default_device"


def ensure_config_dirs() -> None:
    PROFILES_DIR.mkdir(parents=True, exist_ok=True)


def load_app_state() -> AppState:
    ensure_config_dirs()
    if APP_STATE_FILE.exists():
        try:
            return AppState.model_validate_json(APP_STATE_FILE.read_text(encoding="utf-8"))
        except Exception:
            pass
    return AppState()


def save_app_state(state: AppState) -> None:
    ensure_config_dirs()
    APP_STATE_FILE.write_text(state.model_dump_json(indent=2), encoding="utf-8")


def default_profile_for_device(device_name: str) -> PeripheralProfile:
    """Create a smart baseline profile tailored to the detected microphone — always defaulting to Studio Cristalino."""
    key = device_slug(device_name)
    lower = device_name.lower()

    profile = PeripheralProfile(device_key=key, device_name=device_name, preset_name="Studio Cristalino")
    apply_preset(profile, "Studio Cristalino")
    if "fifine" in lower:
        # Mild proximity trim + sibilance control tailored for USB Fifine microphones
        profile.voice_chain.low_gain_db = -1.5
        profile.voice_chain.deesser_amount = 0.40
        profile.studio_enhancer.tone_match_amount = 0.45
        profile.studio_enhancer.warmth_amount = 0.35
    elif any(
        tok in lower
        for tok in (
            "xwf",
            "webcam",
            "camera",
            "realtek",
            "headset",
            "hands-free",
            "bluetooth",
            "array",
            "laptop",
            "internal",
            "built-in",
        )
    ):
        # Automatically engage stronger studio restoration for thin/boxy/roomy built-in or budget mics
        profile.denoiser.atten_lim_db = 48.0
        profile.voice_chain.hpf_hz = 90.0
        profile.voice_chain.low_gain_db = 1.5
        profile.voice_chain.high_gain_db = 1.0
        profile.studio_enhancer.enabled = True
        profile.studio_enhancer.dereverb_amount = 0.65
        profile.studio_enhancer.tone_match_amount = 0.80
        profile.studio_enhancer.warmth_amount = 0.65
        profile.studio_enhancer.clarity_air_amount = 0.60
        profile.studio_enhancer.multiband_polish = 0.65

    return profile


def load_profile(device_name: str) -> PeripheralProfile:
    ensure_config_dirs()
    key = device_slug(device_name)
    path = PROFILES_DIR / f"{key}.json"
    if path.exists():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return PeripheralProfile.model_validate(data)
        except Exception:
            pass
    return default_profile_for_device(device_name)


def save_profile(profile: PeripheralProfile) -> Path:
    ensure_config_dirs()
    path = PROFILES_DIR / f"{profile.device_key}.json"
    path.write_text(profile.model_dump_json(indent=2), encoding="utf-8")
    return path


BUILTIN_PRESETS: dict[str, dict] = {
    "Studio Cristalino": {
        "denoiser": {"backend": "deepfilternet3", "strength": 1.0, "atten_lim_db": 38.0},
        "studio_enhancer": {
            "enabled": True,
            "dereverb_amount": 0.45,
            "tone_match_amount": 0.60,
            "warmth_amount": 0.45,
            "clarity_air_amount": 0.45,
            "multiband_polish": 0.45,
        },
        "voice_chain": {
            "enabled": True,
            "hpf_hz": 80.0,
            "low_gain_db": 0.5,
            "mid_gain_db": 1.5,
            "high_gain_db": 1.2,
            "deesser_amount": 0.35,
            "compressor_enabled": True,
            "comp_threshold_db": -20.0,
            "comp_ratio": 2.8,
            "makeup_gain_db": 3.0,
        },
        "voice_fx": {"mode": "clean", "mix": 1.0, "pitch_semitones": 0.0},
    },
    "Resgate Mic Precário": {
        "denoiser": {"backend": "deepfilternet3", "strength": 1.0, "atten_lim_db": 42.0},
        "studio_enhancer": {
            "enabled": True,
            "dereverb_amount": 0.72,
            "tone_match_amount": 0.88,
            "warmth_amount": 0.72,
            "clarity_air_amount": 0.68,
            "multiband_polish": 0.72,
        },
        "voice_chain": {
            "enabled": True,
            "hpf_hz": 82.0,
            "low_gain_db": 1.5,
            "mid_gain_db": 1.2,
            "high_gain_db": 1.5,
            "deesser_amount": 0.42,
            "compressor_enabled": True,
            "comp_threshold_db": -22.0,
            "comp_ratio": 3.2,
            "makeup_gain_db": 3.5,
            "distance_comp_enabled": True,
            "distance_max_boost_db": 16.0,
            "distance_proximity_restore": 0.85,
        },
        "voice_fx": {"mode": "studio", "mix": 0.35, "pitch_semitones": 0.0},
    },
    "Podcast / Broadcast": {
        "denoiser": {"backend": "deepfilternet3", "strength": 1.0, "atten_lim_db": 40.0},
        "studio_enhancer": {
            "enabled": True,
            "dereverb_amount": 0.55,
            "tone_match_amount": 0.70,
            "warmth_amount": 0.68,
            "clarity_air_amount": 0.55,
            "multiband_polish": 0.65,
        },
        "voice_chain": {
            "enabled": True,
            "hpf_hz": 72.0,
            "low_gain_db": 2.2,
            "mid_gain_db": 1.8,
            "high_gain_db": 1.8,
            "deesser_amount": 0.45,
            "compressor_enabled": True,
            "comp_threshold_db": -24.0,
            "comp_ratio": 3.8,
            "makeup_gain_db": 4.5,
        },
        "voice_fx": {"mode": "studio", "mix": 0.65, "pitch_semitones": 0.0},
    },
    "Ultra-Leve (Eco)": {
        "denoiser": {"backend": "rnnoise", "strength": 1.0, "atten_lim_db": 35.0},
        "studio_enhancer": {
            "enabled": True,
            "dereverb_amount": 0.30,
            "tone_match_amount": 0.45,
            "warmth_amount": 0.35,
            "clarity_air_amount": 0.35,
            "multiband_polish": 0.30,
        },
        "voice_chain": {
            "enabled": True,
            "hpf_hz": 85.0,
            "low_gain_db": 0.0,
            "mid_gain_db": 1.5,
            "high_gain_db": 1.0,
            "deesser_amount": 0.25,
            "compressor_enabled": True,
            "comp_threshold_db": -20.0,
            "comp_ratio": 2.8,
            "makeup_gain_db": 3.0,
        },
        "voice_fx": {"mode": "clean", "mix": 1.0, "pitch_semitones": 0.0},
    },
    "Rádio / Walkie-Talkie": {
        "denoiser": {"backend": "deepfilternet3", "strength": 1.0, "atten_lim_db": 45.0},
        "voice_chain": {
            "enabled": True,
            "hpf_hz": 120.0,
            "low_gain_db": -4.0,
            "mid_gain_db": 3.0,
            "high_gain_db": -2.0,
            "deesser_amount": 0.2,
            "compressor_enabled": True,
            "comp_threshold_db": -24.0,
            "comp_ratio": 5.0,
            "makeup_gain_db": 4.0,
        },
        "voice_fx": {
            "mode": "radio",
            "mix": 1.0,
            "radio_static": 0.16,
            "radio_drive": 0.50,
            "radio_roger_beep": True,
            "pitch_semitones": 0.0,
        },
    },
    "Robô / Androide": {
        "denoiser": {"backend": "deepfilternet3", "strength": 1.0, "atten_lim_db": 45.0},
        "voice_chain": {
            "enabled": True,
            "hpf_hz": 90.0,
            "low_gain_db": 0.0,
            "mid_gain_db": 2.0,
            "high_gain_db": 1.5,
            "deesser_amount": 0.2,
            "compressor_enabled": True,
            "comp_threshold_db": -22.0,
            "comp_ratio": 4.0,
            "makeup_gain_db": 3.5,
        },
        "voice_fx": {
            "mode": "robot",
            "mix": 0.95,
            "robot_freq_hz": 78.0,
            "robot_metallic": 0.68,
            "pitch_semitones": 0.0,
        },
    },
    "Ciborgue Grave": {
        "denoiser": {"backend": "deepfilternet3", "strength": 1.0, "atten_lim_db": 45.0},
        "voice_chain": {
            "enabled": True,
            "hpf_hz": 70.0,
            "low_gain_db": 3.0,
            "mid_gain_db": 1.5,
            "high_gain_db": 1.0,
            "deesser_amount": 0.2,
            "compressor_enabled": True,
            "comp_threshold_db": -22.0,
            "comp_ratio": 4.5,
            "makeup_gain_db": 4.0,
        },
        "voice_fx": {
            "mode": "cyborg",
            "mix": 1.0,
            "robot_freq_hz": 55.0,
            "robot_metallic": 0.55,
            "pitch_semitones": -3.5,
        },
    },
    "Megafone": {
        "denoiser": {"backend": "deepfilternet3", "strength": 1.0, "atten_lim_db": 45.0},
        "voice_chain": {
            "enabled": True,
            "hpf_hz": 140.0,
            "low_gain_db": -6.0,
            "mid_gain_db": 4.0,
            "high_gain_db": -1.0,
            "deesser_amount": 0.1,
            "compressor_enabled": True,
            "comp_threshold_db": -26.0,
            "comp_ratio": 6.0,
            "makeup_gain_db": 4.0,
        },
        "voice_fx": {
            "mode": "megaphone",
            "mix": 1.0,
            "radio_drive": 0.72,
            "radio_static": 0.05,
            "pitch_semitones": 0.0,
        },
    },
    "Anime Kawaii": {
        "denoiser": {"backend": "deepfilternet3", "strength": 1.0, "atten_lim_db": 45.0},
        "voice_chain": {
            "enabled": True,
            "hpf_hz": 160.0,
            "low_gain_db": -4.0,
            "mid_gain_db": 2.5,
            "high_gain_db": 3.5,
            "deesser_amount": 0.40,
            "compressor_enabled": True,
            "comp_threshold_db": -22.0,
            "comp_ratio": 3.5,
            "makeup_gain_db": 4.0,
        },
        "voice_fx": {
            "mode": "anime",
            "mix": 1.0,
            "pitch_semitones": 6.5,
        },
    },
    "Demônio / Boss": {
        "denoiser": {"backend": "deepfilternet3", "strength": 1.0, "atten_lim_db": 45.0},
        "voice_chain": {
            "enabled": True,
            "hpf_hz": 55.0,
            "low_gain_db": 4.5,
            "mid_gain_db": 1.0,
            "high_gain_db": -1.5,
            "deesser_amount": 0.15,
            "compressor_enabled": True,
            "comp_threshold_db": -24.0,
            "comp_ratio": 5.0,
            "makeup_gain_db": 4.5,
        },
        "voice_fx": {
            "mode": "demon",
            "mix": 1.0,
            "pitch_semitones": -6.5,
        },
    },
    "Astronauta / Apollo": {
        "denoiser": {"backend": "deepfilternet3", "strength": 1.0, "atten_lim_db": 45.0},
        "voice_chain": {
            "enabled": True,
            "hpf_hz": 130.0,
            "low_gain_db": -3.0,
            "mid_gain_db": 2.5,
            "high_gain_db": -1.5,
            "deesser_amount": 0.20,
            "compressor_enabled": True,
            "comp_threshold_db": -24.0,
            "comp_ratio": 5.0,
            "makeup_gain_db": 4.0,
        },
        "voice_fx": {
            "mode": "space",
            "mix": 1.0,
            "radio_static": 0.12,
            "radio_roger_beep": True,
            "pitch_semitones": 0.0,
        },
    },
    "Caverna / Eco Épico": {
        "denoiser": {"backend": "deepfilternet3", "strength": 1.0, "atten_lim_db": 42.0},
        "voice_chain": {
            "enabled": True,
            "hpf_hz": 85.0,
            "low_gain_db": 1.5,
            "mid_gain_db": 2.0,
            "high_gain_db": 1.5,
            "deesser_amount": 0.30,
            "compressor_enabled": True,
            "comp_threshold_db": -22.0,
            "comp_ratio": 3.5,
            "makeup_gain_db": 3.5,
        },
        "voice_fx": {
            "mode": "cave",
            "mix": 0.90,
            "pitch_semitones": 0.0,
        },
    },
    "Cru (Bypass)": {
        "denoiser": {"backend": "off", "strength": 0.0},
        "env_shield": {"enabled": False},
        "studio_enhancer": {"enabled": False},
        "voice_chain": {"enabled": False},
        "voice_fx": {"mode": "clean", "mix": 0.0, "pitch_semitones": 0.0},
    },
}


def load_custom_presets() -> dict[str, dict]:
    ensure_config_dirs()
    if CUSTOM_PRESETS_FILE.exists():
        try:
            data = json.loads(CUSTOM_PRESETS_FILE.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
        except Exception:
            pass
    return {}


def save_custom_presets(presets: dict[str, dict]) -> Path:
    ensure_config_dirs()
    CUSTOM_PRESETS_FILE.write_text(json.dumps(presets, indent=2, ensure_ascii=False), encoding="utf-8")
    return CUSTOM_PRESETS_FILE


def save_profile_as_custom_preset(profile: PeripheralProfile, preset_name: str) -> dict[str, dict]:
    """Snapshot current denoiser, voice_chain, and voice_fx into a reusable user preset."""
    name = preset_name.strip()
    if not name:
        raise ValueError("Nome do preset não pode ser vazio.")
    presets = load_custom_presets()
    presets[name] = {
        "denoiser": profile.denoiser.model_dump(),
        "env_shield": profile.env_shield.model_dump(),
        "studio_enhancer": profile.studio_enhancer.model_dump(),
        "voice_chain": profile.voice_chain.model_dump(),
        "voice_fx": profile.voice_fx.model_dump(),
    }
    save_custom_presets(presets)
    return presets


def delete_custom_preset(preset_name: str) -> dict[str, dict]:
    presets = load_custom_presets()
    if preset_name in presets:
        del presets[preset_name]
        save_custom_presets(presets)
    return presets


def all_presets() -> dict[str, dict]:
    merged = dict(BUILTIN_PRESETS)
    merged.update(load_custom_presets())
    return merged


def apply_preset(profile: PeripheralProfile, preset_name: str) -> PeripheralProfile:
    """Apply a built-in or user-custom preset while preserving the microphone's learned calibration."""
    spec = all_presets().get(preset_name)
    if not spec:
        return profile
    profile.preset_name = preset_name
    profile.bypass = preset_name == "Cru (Bypass)"
    if "denoiser" in spec:
        for k, v in spec["denoiser"].items():
            if hasattr(profile.denoiser, k):
                setattr(profile.denoiser, k, v)
    if "env_shield" in spec:
        for k, v in spec["env_shield"].items():
            if hasattr(profile.env_shield, k):
                setattr(profile.env_shield, k, v)
    else:
        profile.env_shield.enabled = True
    if "studio_enhancer" in spec:
        for k, v in spec["studio_enhancer"].items():
            if hasattr(profile.studio_enhancer, k):
                setattr(profile.studio_enhancer, k, v)
    else:
        # Creative FX presets keep clean de-reverb/tone matching off by default unless specified
        profile.studio_enhancer.enabled = False
    if "voice_chain" in spec:
        for k, v in spec["voice_chain"].items():
            if hasattr(profile.voice_chain, k):
                setattr(profile.voice_chain, k, v)
    if "voice_fx" in spec:
        for k, v in spec["voice_fx"].items():
            if hasattr(profile.voice_fx, k):
                setattr(profile.voice_fx, k, v)
    return profile
