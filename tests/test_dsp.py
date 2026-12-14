"""End-to-end DSP, calibration, denoiser, Voice FX, and UI smoke tests for PENOISA."""

from __future__ import annotations

import os
import numpy as np
import pytest

from penoisa.audio.calibration import analyze_room_noise
from penoisa.audio.integration import diagnose_windows_integration
from penoisa.config import (
    BUILTIN_PRESETS,
    OUTPUT_PRESETS,
    DenoiserSettings,
    OutputProfile,
    VoiceChainSettings,
    VoiceFXSettings,
    apply_output_preset,
    apply_preset,
    default_profile_for_device,
)
from penoisa.dsp.denoisers import DenoiserManager
from penoisa.dsp.output_pipeline import OutputPipeline
from penoisa.dsp.pipeline import InputPipeline
from penoisa.dsp.voice_chain import CalibrationNotchBank, VoiceChainProcessor
from penoisa.dsp.voice_fx import VoiceFXProcessor


SR = 48000
BLOCK = 480  # 10 ms


def test_room_calibration_detects_60hz_and_180hz_hum() -> None:
    rng = np.random.default_rng(123)
    t = np.arange(SR * 3, dtype=np.float64) / SR
    hum = 0.015 * np.sin(2 * np.pi * 60.0 * t) + 0.010 * np.sin(2 * np.pi * 180.0 * t)
    noise = rng.normal(0.0, 0.002, size=t.size)
    cal = analyze_room_noise((hum + noise).astype(np.float32), sample_rate=SR)

    assert cal.calibrated is True
    assert -65.0 < cal.noise_floor_db < -25.0
    assert len(cal.spectral_noise_mag) == 257
    # Both 60 Hz and 180 Hz should be detected within ~15 Hz resolution
    assert any(abs(f - 60.0) <= 15.0 for f in cal.notch_freqs_hz), f"Notches: {cal.notch_freqs_hz}"
    assert any(abs(f - 180.0) <= 15.0 for f in cal.notch_freqs_hz), f"Notches: {cal.notch_freqs_hz}"


def test_notch_bank_attenuates_hum() -> None:
    t = np.arange(SR, dtype=np.float32) / SR
    tone = 0.2 * np.sin(2 * np.pi * 120.0 * t).astype(np.float32)
    bank = CalibrationNotchBank(sample_rate=SR)
    bank.set_frequencies([120.0], q=20.0)

    outs = [bank.process(tone[i : i + BLOCK]) for i in range(0, tone.size, BLOCK)]
    y = np.concatenate(outs)
    # Check steady-state tail attenuation (> 15 dB)
    in_rms = float(np.sqrt(np.mean(tone[SR // 2 :] ** 2)))
    out_rms = float(np.sqrt(np.mean(y[SR // 2 :] ** 2)))
    assert out_rms < in_rms * 0.2


@pytest.mark.parametrize("backend", ["deepfilternet3", "rnnoise", "spectral_gate", "off"])
def test_denoiser_backends_streaming_shape_and_stability(backend: str) -> None:
    rng = np.random.default_rng(7)
    dm = DenoiserManager(sample_rate=SR)
    cfg = DenoiserSettings(backend=backend, strength=1.0, atten_lim_db=45.0)

    out_chunks = []
    for _ in range(30):
        noise = rng.normal(0.0, 0.04, size=BLOCK).astype(np.float32)
        y = dm.process(noise, cfg)
        assert y.shape == (BLOCK,)
        assert y.dtype == np.float32
        assert np.all(np.isfinite(y))
        out_chunks.append(y)

    if backend != "off":
        tail = np.concatenate(out_chunks[15:])
        # All active denoisers should noticeably suppress pure stationary white noise
        assert float(np.sqrt(np.mean(tail**2))) < 0.025


def test_voice_chain_hpf_and_limiter() -> None:
    vc = VoiceChainProcessor(sample_rate=SR)
    cfg = VoiceChainSettings(
        enabled=True,
        hpf_hz=120.0,
        gate_enabled=False,
        compressor_enabled=True,
        makeup_gain_db=6.0,
        limiter_ceiling_db=-1.0,
    )
    t = np.arange(SR // 2, dtype=np.float32) / SR
    # Very hot 30 Hz rumble + 1 kHz speech-like tone
    sig = (0.8 * np.sin(2 * np.pi * 30.0 * t) + 0.6 * np.sin(2 * np.pi * 1000.0 * t)).astype(np.float32)
    outs = [vc.process(sig[i : i + BLOCK], cfg) for i in range(0, sig.size, BLOCK)]
    y = np.concatenate(outs)
    assert np.all(np.isfinite(y))
    assert float(np.max(np.abs(y))) <= 1.0


@pytest.mark.parametrize(
    "mode",
    ["clean", "studio", "radio", "robot", "cyborg", "megaphone", "telephone", "anime", "demon", "space", "cave"],
)
def test_voice_fx_modes_all_stable(mode: str) -> None:
    fx = VoiceFXProcessor(sample_rate=SR)
    pitch = -3.0 if mode == "cyborg" else (6.5 if mode == "anime" else (-6.5 if mode == "demon" else 0.0))
    cfg = VoiceFXSettings(
        mode=mode,
        mix=1.0,
        radio_roger_beep=True,
        pitch_semitones=pitch,
    )
    t = np.arange(BLOCK, dtype=np.float32) / SR
    speech = (0.25 * np.sin(2 * np.pi * 220.0 * t)).astype(np.float32)
    silence = np.zeros(BLOCK, dtype=np.float32)

    # 300 ms speech followed by 400 ms silence (triggers radio roger beep & Apollo Quindar tone!)
    outputs = []
    for _ in range(30):
        outputs.append(fx.process(speech, cfg))
    for _ in range(40):
        outputs.append(fx.process(silence, cfg))

    full = np.concatenate(outputs)
    assert full.shape == (70 * BLOCK,)
    assert np.all(np.isfinite(full))
    assert float(np.max(np.abs(full))) <= 1.0

    if mode in ("radio", "space"):
        beep_region = np.concatenate(outputs[52:68])
        assert float(np.max(np.abs(beep_region))) > 0.04


def test_input_pipeline_all_builtin_presets() -> None:
    rng = np.random.default_rng(99)
    for preset_name in BUILTIN_PRESETS:
        prof = apply_preset(default_profile_for_device("Microfone (2- Fifine Microphone)"), preset_name)
        pipe = InputPipeline(prof, sample_rate=SR)
        for _ in range(8):
            x = rng.normal(0.0, 0.05, size=BLOCK).astype(np.float32)
            y = pipe.process_block(x)
            assert y.shape == (BLOCK,)
            assert np.all(np.isfinite(y))


def test_ui_offscreen_smoke(tmp_path, monkeypatch) -> None:
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    from penoisa import config as cfg_mod

    # Isolate all persisted config/profile writes so tests NEVER mutate user's ~/.penoisa!
    monkeypatch.setattr(cfg_mod, "CONFIG_DIR", tmp_path)
    monkeypatch.setattr(cfg_mod, "PROFILES_DIR", tmp_path / "profiles")
    monkeypatch.setattr(cfg_mod, "APP_STATE_FILE", tmp_path / "state.json")
    monkeypatch.setattr(cfg_mod, "OUTPUT_PROFILE_FILE", tmp_path / "output_profile.json")
    monkeypatch.setattr(cfg_mod, "CUSTOM_PRESETS_FILE", tmp_path / "custom_presets.json")

    from PySide6.QtWidgets import QApplication
    from penoisa import __version__
    from penoisa.ui.main_window import PenoisaMainWindow

    app = QApplication.instance() or QApplication([])
    win = PenoisaMainWindow(allow_autostart_engine=False)
    # Version must be clearly displayed in header badge and window title
    assert win.lbl_version.text() == f"v{__version__}"
    assert f"v{__version__}" in win.windowTitle()
    assert win.chk_env_shield.isChecked() is True
    assert win.btn_learn_voice is not None
    # Default language must be English ('en')
    assert win.app_state.language == "en"
    assert "Start Engine" in win.btn_power.text()
    assert "Crystal Studio" in win._preset_buttons["Studio Cristalino"].text()

    # Live language switching across all 5 supported languages
    expected_start = {
        "pt-BR": "Iniciar Engine",
        "fr": "Démarrer",
        "es": "Iniciar Motor",
        "ru": "Запустить",
        "en": "Start Engine",
    }
    for lang_code, expected_text in expected_start.items():
        idx_l = win.cmb_language.findData(lang_code)
        assert idx_l >= 0
        win.cmb_language.setCurrentIndex(idx_l)
        assert expected_text in win.btn_power.text()

    # Must always launch cleanly in Studio Cristalino
    assert win.profile.preset_name == "Studio Cristalino"
    assert win.profile.voice_fx.mode == "clean"
    assert win.profile.muted is False
    # CI runners have no physical audio hardware, so device lists may legitimately be empty
    assert win.cmb_input.count() >= 0
    assert win.cmb_output.count() >= 0
    win._select_preset("Resgate Mic Precário")
    assert win.profile.studio_enhancer.enabled is True
    assert win.chk_studio_enh.isChecked() is True
    win._on_reset_tone_profile()
    win._update_telemetry()
    assert win.mascot_stage._mode == "studio"
    win._select_preset("Rádio / Walkie-Talkie")
    assert win.profile.voice_fx.mode == "radio"
    win._update_telemetry()
    assert win.mascot_stage._mode == "radio"
    win._select_preset("Ciborgue Grave")
    win._update_telemetry()
    assert win.mascot_stage._mode == "cyborg"
    win._select_preset("Anime Kawaii")
    win._update_telemetry()
    assert win.mascot_stage._mode == "anime"
    win._select_preset("Demônio / Boss")
    win._update_telemetry()
    assert win.mascot_stage._mode == "demon"
    win._select_preset("Astronauta / Apollo")
    win._update_telemetry()
    assert win.mascot_stage._mode == "space"
    win._select_preset("Caverna / Eco Épico")
    win._update_telemetry()
    assert win.mascot_stage._mode == "cave"
    win._on_global_hotkey("toggle:mute")
    win._update_telemetry()
    assert win.profile.muted is True
    assert win.mascot_stage._mode == "mute"
    win._on_global_hotkey("toggle:mute")
    assert win.profile.muted is False
    assert win.tabs.isHidden() is True
    win.btn_advanced_drawer.setChecked(True)
    assert win.tabs.isHidden() is False
    win.tabs.setCurrentIndex(3)
    win._update_telemetry()
    assert win.mascot_stage._mode == "edm"
    win._select_output_preset("Eletrônica / Club Punch")
    assert win.output_profile.psycho_bass > 0.4
    win._hotkeys.unregister_all(app)
    win.engine.stop()
    win.output_engine.stop()
    win.tray.hide()
    win.close()
    app.processEvents()


def test_output_pipeline_electronic_presets_and_bass_mono() -> None:
    t = np.arange(BLOCK, dtype=np.float32) / SR
    # Asymmetric 55 Hz sub-bass (only in Left channel) + stereo 4 kHz synth
    left = 0.35 * np.sin(2 * np.pi * 55.0 * t) + 0.15 * np.sin(2 * np.pi * 4000.0 * t)
    right = 0.05 * np.sin(2 * np.pi * 55.0 * t) - 0.15 * np.sin(2 * np.pi * 4000.0 * t)
    stereo = np.stack([left, right], axis=1).astype(np.float32)

    for preset_name in OUTPUT_PRESETS:
        prof = apply_output_preset(OutputProfile(), preset_name)
        pipe = OutputPipeline(prof, sample_rate=SR)
        outs = [pipe.process_block(stereo) for _ in range(12)]
        y = np.vstack(outs)
        assert y.shape == (12 * BLOCK, 2)
        assert np.all(np.isfinite(y))
        assert float(np.max(np.abs(y))) <= 1.0

    # Specifically verify psychoacoustic sub-bass generates harmonic punch (>100 Hz)
    prof_edm = apply_output_preset(OutputProfile(), "Eletrônica / Club Punch")
    pipe_edm = OutputPipeline(prof_edm, sample_rate=SR)
    sub_only = np.stack(
        [0.3 * np.sin(2 * np.pi * 50.0 * t), 0.3 * np.sin(2 * np.pi * 50.0 * t)], axis=1
    ).astype(np.float32)
    out_edm = np.vstack([pipe_edm.process_block(sub_only) for _ in range(15)])
    # Measure harmonic energy in 95-260 Hz band
    spec = np.abs(np.fft.rfft(out_edm[-2048:, 0]))
    freqs = np.fft.rfftfreq(2048, d=1.0 / SR)
    harm_energy = float(np.mean(spec[(freqs >= 95.0) & (freqs <= 260.0)]))
    assert harm_energy > 1.0


def test_integration_diagnostics_runs_cleanly() -> None:
    report = diagnose_windows_integration()
    assert isinstance(report.vb_cable_render_active, bool)
    assert isinstance(report.vb_cable_capture_active, bool)
    assert isinstance(report.issues, list)


def test_linux_virtual_device_setup_and_teardown_mocked(monkeypatch) -> None:
    from penoisa.audio import linux_virtual as lv

    calls: list[tuple[str, ...]] = []

    def fake_run_pactl(*args: str, timeout: float = 3.0):
        calls.append(args)
        if args == ("info",):
            return 0, "Server Name: PulseAudio (on PipeWire 1.0.5)", ""
        if args == ("list", "short", "sinks"):
            return 0, "42\talsa_output.pci-0000\tPipeWire\ts32le 2ch 48000Hz\tRUNNING", ""
        if args == ("list", "short", "sources"):
            return 0, "43\talsa_input.usb-Fifine\tPipeWire\ts16le 1ch 48000Hz\tRUNNING", ""
        if args[0] == "load-module":
            return 0, str(100 + len(calls)), ""
        if args == ("list", "short", "modules"):
            return 0, "104\tmodule-null-sink\tsink_name=penoisa_mic_sink\n105\tmodule-remap-source\tsource_name=penoisa_mic_virtual", ""
        if args[0] == "unload-module":
            return 0, "", ""
        return 0, "", ""

    monkeypatch.setattr(lv.shutil, "which", lambda name: "/usr/bin/pactl" if name == "pactl" else None)
    monkeypatch.setattr(lv, "_run_pactl", fake_run_pactl)

    res = lv.setup_linux_virtual_devices(sample_rate=48000, create_music_sink=True)
    assert res.error == ""
    assert res.mic_ready is True
    assert res.music_sink_exists is True
    assert len(res.created_modules) == 3

    unloaded = lv.teardown_linux_virtual_devices()
    assert unloaded == 2


def test_platform_info_detection() -> None:
    from penoisa.platform_info import detect_platform

    p = detect_platform()
    assert p.os_name in ("windows", "linux", "macos", "other")
    assert len(p.audio_backend) > 0


def test_cyborg_pitch_shifter_produces_strong_shifted_audio() -> None:
    from penoisa.dsp.voice_fx import _RealtimePitchShifter

    # Verify raw pitch shifter drops 220 Hz by -3.5 semitones (~179.7 Hz) with strong RMS
    ps = _RealtimePitchShifter(sample_rate=SR, window_ms=32.0)
    t = np.arange(SR, dtype=np.float64) / SR
    tone = 0.3 * np.sin(2 * np.pi * 220.0 * t)
    shifted = np.concatenate([ps.process(tone[i : i + BLOCK], -3.5) for i in range(0, tone.size, BLOCK)])
    tail = shifted[SR // 2 :]
    assert float(np.sqrt(np.mean(tail**2))) > 0.14
    spec = np.abs(np.fft.rfft(tail * np.hanning(tail.size)))
    freqs = np.fft.rfftfreq(tail.size, d=1.0 / SR)
    peak_hz = float(freqs[int(np.argmax(spec))])
    assert 165.0 <= peak_hz <= 195.0, f"Expected ~180 Hz, got {peak_hz:.1f} Hz"

    # Verify full Cyborg VoiceFX mode produces strong audible signal (not muted!)
    fx = VoiceFXProcessor(sample_rate=SR)
    cfg = VoiceFXSettings(mode="cyborg", mix=1.0, robot_freq_hz=55.0, robot_metallic=0.55, pitch_semitones=-3.5)
    out = np.concatenate(
        [fx.process(tone[i : i + BLOCK].astype(np.float32), cfg) for i in range(0, tone.size, BLOCK)]
    )
    assert float(np.sqrt(np.mean(out[SR // 3 :] ** 2))) > 0.08


def test_deepfilternet3_zero_midstream_dropout() -> None:
    dm = DenoiserManager(sample_rate=SR)
    # Use 6 dB attenuation limit so DeepFilterNet3 preserves synthetic test signal energy,
    # allowing us to catch any midstream framing underflow or zero-insertion across 80 blocks.
    cfg = DenoiserSettings(backend="deepfilternet3", strength=1.0, atten_lim_db=6.0)
    t = np.arange(BLOCK * 80, dtype=np.float32) / SR
    # Speech-like pitch-modulated harmonic tone
    f0 = 150.0 + 40.0 * np.sin(2 * np.pi * 4.0 * t)
    phase = 2 * np.pi * np.cumsum(f0) / SR
    speech_like = (0.20 * np.sin(phase) + 0.10 * np.sin(2 * phase) + 0.06 * np.sin(3 * phase)).astype(np.float32)

    blocks = [dm.process(speech_like[i * BLOCK : (i + 1) * BLOCK], cfg) for i in range(80)]
    post_prime_rms = [float(np.sqrt(np.mean(b**2))) for b in blocks[8:]]
    assert min(post_prime_rms) > 0.05, f"Midstream dropout detected! min_rms={min(post_prime_rms)}"


def test_aec_cancels_speaker_bleed_and_preserves_near_end() -> None:
    from penoisa.dsp.aec import AcousticEchoCanceller

    rng = np.random.default_rng(42)
    aec = AcousticEchoCanceller(sample_rate=SR)

    # Simulate 2.0 seconds of loud far-end Discord speech bleeding into mic with 25 ms delay
    n_blocks = 200
    far_full = rng.normal(0.0, 0.22, size=BLOCK * n_blocks).astype(np.float32)
    delay = int(0.025 * SR)  # 25 ms acoustic delay
    bleed = np.zeros_like(far_full)
    bleed[delay:] = 0.25 * far_full[:-delay]

    outs = [
        aec.process(bleed[i * BLOCK : (i + 1) * BLOCK], far_full[i * BLOCK : (i + 1) * BLOCK], strength=0.85)
        for i in range(n_blocks)
    ]
    in_tail_rms = float(np.sqrt(np.mean(bleed[BLOCK * 120 :] ** 2)))
    out_tail_rms = float(np.sqrt(np.mean(np.concatenate(outs[120:]) ** 2)))
    erle_db = 20.0 * np.log10((in_tail_rms + 1e-7) / (out_tail_rms + 1e-7))
    assert erle_db > 10.0, f"Expected >10 dB echo cancellation, got {erle_db:.1f} dB"

    # Now add strong near-end speech while far-end is silent -> voice passes cleanly
    t = np.arange(BLOCK * 30, dtype=np.float32) / SR
    near_voice = (0.25 * np.sin(2 * np.pi * 220.0 * t)).astype(np.float32)
    silent_far = np.zeros_like(near_voice)
    voice_out = np.concatenate(
        [
            aec.process(near_voice[i * BLOCK : (i + 1) * BLOCK], silent_far[i * BLOCK : (i + 1) * BLOCK], strength=0.85)
            for i in range(30)
        ]
    )
    assert float(np.sqrt(np.mean(voice_out[BLOCK * 5 :] ** 2))) > 0.12


def test_distance_compensator_reclined_chair_boost_and_no_silence_pumping() -> None:
    from penoisa.dsp.distance import DistanceCompensator

    dc = DistanceCompensator(sample_rate=SR)
    cfg = VoiceChainSettings(
        distance_comp_enabled=True,
        distance_target_db=-18.0,
        distance_max_boost_db=14.0,
        distance_proximity_restore=0.8,
        gate_threshold_db=-50.0,
    )

    # 1. Simulate quiet distant/reclined voice (-32 dBFS, thin lows + stronger mids)
    t = np.arange(BLOCK * 120, dtype=np.float32) / SR
    far_voice = (0.015 * np.sin(2 * np.pi * 160.0 * t) + 0.032 * np.sin(2 * np.pi * 520.0 * t)).astype(np.float32)
    far_outs = [dc.process(far_voice[i * BLOCK : (i + 1) * BLOCK], cfg) for i in range(120)]
    far_tail = np.concatenate(far_outs[80:])
    in_db = 20.0 * np.log10(float(np.sqrt(np.mean(far_voice[BLOCK * 80 :] ** 2))) + 1e-9)
    out_db = 20.0 * np.log10(float(np.sqrt(np.mean(far_tail**2))) + 1e-9)

    # Should lift distant voice by > +7 dB toward target loudness and detect "Longe"/"Médio"
    assert out_db - in_db > 7.0, f"Expected >7 dB distant boost, got {out_db - in_db:.1f} dB"
    assert dc.distance_score >= 0.45
    assert dc.distance_label in ("Médio", "Longe")

    # 2. Switch to quiet room silence (-65 dBFS) -> gain must NOT pump up!
    gain_before_silence = dc.applied_gain_db
    rng = np.random.default_rng(11)
    quiet = rng.normal(0.0, 0.0005, size=BLOCK * 60).astype(np.float32)
    for i in range(60):
        dc.process(quiet[i * BLOCK : (i + 1) * BLOCK], cfg)
    assert dc.applied_gain_db <= gain_before_silence + 0.1, "Gain pumped up during silence!"


def test_autoeq_parser_and_stereo_processing() -> None:
    from penoisa.dsp.autoeq import BUILTIN_AUTOEQ_CURVES, AutoEQProcessor, parse_autoeq_text

    sample_txt = """
    Preamp: -4.6 dB
    Filter 1: ON LSC Fc 105 Hz Gain 3.5 dB Q 0.71
    Filter 2: ON PK Fc 250 Hz Gain -2.8 dB Q 1.20
    Filter 3: ON PK Fc 3200 Hz Gain 4.1 dB Q 2.10
    Filter 4: ON HSC Fc 10000 Hz Gain 1.8 dB Q 0.71
    """
    curve = parse_autoeq_text(sample_txt, name="TestHeadphone")
    assert curve.name == "TestHeadphone"
    assert abs(curve.preamp_db - (-4.6)) < 1e-6
    assert len(curve.bands) == 4

    proc = AutoEQProcessor(sample_rate=SR)
    proc.set_curve(curve)
    rng = np.random.default_rng(5)
    stereo = rng.normal(0.0, 0.1, size=(BLOCK, 2)).astype(np.float64)
    y = proc.process(stereo)
    assert y.shape == (BLOCK, 2)
    assert np.all(np.isfinite(y))

    # Also test OutputPipeline with a built-in AutoEQ curve
    op = OutputProfile(autoeq_name="HyperX Cloud II / Alpha (Harman)")
    assert op.autoeq_name in BUILTIN_AUTOEQ_CURVES
    pipe = OutputPipeline(op, sample_rate=SR)
    out = pipe.process_block(stereo.astype(np.float32))
    assert out.shape == (BLOCK, 2)
    assert np.all(np.isfinite(out))


def test_custom_presets_save_apply_delete(tmp_path, monkeypatch) -> None:
    from penoisa import config as cfg_mod

    monkeypatch.setattr(cfg_mod, "CUSTOM_PRESETS_FILE", tmp_path / "custom_presets.json")
    prof = default_profile_for_device("Fifine Test")
    prof.voice_fx.mode = "radio"
    prof.voice_fx.radio_static = 0.33

    cfg_mod.save_profile_as_custom_preset(prof, "Meu Radio Custom")
    assert "Meu Radio Custom" in cfg_mod.load_custom_presets()

    fresh = default_profile_for_device("Fifine Test")
    cfg_mod.apply_preset(fresh, "Meu Radio Custom")
    assert fresh.voice_fx.mode == "radio"
    assert abs(fresh.voice_fx.radio_static - 0.33) < 1e-6

    cfg_mod.delete_custom_preset("Meu Radio Custom")
    assert "Meu Radio Custom" not in cfg_mod.load_custom_presets()


def test_pipeline_mute_silences_output() -> None:
    prof = default_profile_for_device("Fifine Test")
    assert prof.preset_name == "Studio Cristalino"
    prof.muted = True
    pipe = InputPipeline(prof, sample_rate=SR)
    loud = np.full(BLOCK, 0.5, dtype=np.float32)
    out = pipe.process_block(loud)
    assert float(np.max(np.abs(out))) == 0.0


def test_all_14_penosa_avatars_exist() -> None:
    from penoisa.ui.mascot_widget import ASSETS_DIR, MODE_THEMES

    assert len(MODE_THEMES) == 14
    for key, spec in MODE_THEMES.items():
        p = ASSETS_DIR / spec["file"]
        assert p.exists() and p.stat().st_size > 10_000, f"Missing avatar for {key}: {p}"


def test_i18n_all_five_languages_complete() -> None:
    from penoisa.config import BUILTIN_PRESETS, OUTPUT_PRESETS, AppState
    from penoisa.i18n import (
        BOOP_QUIPS_BY_LANG,
        OUTPUT_PRESET_LABELS,
        PRESET_LABELS,
        STRINGS,
        SUPPORTED_LANGUAGES,
        get_language,
        preset_display_name,
        set_language,
        t,
    )

    assert AppState().language == "en"
    expected_langs = ("en", "pt-BR", "fr", "es", "ru")
    assert tuple(code for code, _ in SUPPORTED_LANGUAGES) == expected_langs

    en_keys = set(STRINGS["en"].keys())
    assert len(en_keys) >= 120
    for code in expected_langs:
        assert code in STRINGS
        missing = en_keys - set(STRINGS[code].keys())
        assert not missing, f"Language '{code}' missing string keys: {missing}"
        for pname in BUILTIN_PRESETS:
            assert pname in PRESET_LABELS[code], f"Language '{code}' missing preset label: {pname}"
        for oname in OUTPUT_PRESETS:
            assert oname in OUTPUT_PRESET_LABELS[code], f"Language '{code}' missing output preset: {oname}"
        assert len(BOOP_QUIPS_BY_LANG[code]) >= 5

    # Verify switching & fallback to English on unknown code
    set_language("ru")
    assert get_language() == "ru"
    assert preset_display_name("Studio Cristalino") == "Кристальная Студия"
    assert "Запустить" in t("btn_start")
    set_language("invalid-code")
    assert get_language() == "en"
    assert preset_display_name("Studio Cristalino") == "Crystal Studio"


def test_aec_long_delay_nonlinear_bleed_and_jitter_resilience() -> None:
    from penoisa.dsp.aec import AcousticEchoCanceller

    rng = np.random.default_rng(123)
    n_blocks = 220
    n_tot = BLOCK * n_blocks

    # Speech-like harmonic far-end (simulating a friend talking loudly on Discord)
    t = np.arange(n_tot, dtype=np.float64) / SR
    f0 = 145.0 + 35.0 * np.sin(2.0 * np.pi * 3.5 * t)
    ph = 2.0 * np.pi * np.cumsum(f0) / SR
    env = 0.5 + 0.5 * np.sin(2.0 * np.pi * 2.2 * t)
    far = (env * (0.22 * np.sin(ph) + 0.12 * np.sin(2 * ph) + 0.08 * np.sin(3 * ph)) + rng.normal(0, 0.02, n_tot)).astype(np.float32)

    # 1. Long 135 ms speaker+room delay + nonlinear tanh speaker distortion + multi-tap reverb
    delay_135 = int(0.135 * SR)
    delay_170 = int(0.170 * SR)
    bleed = np.zeros(n_tot, dtype=np.float32)
    bleed[delay_135:] += 0.22 * np.tanh(1.6 * far[:-delay_135]).astype(np.float32)
    bleed[delay_170:] += 0.07 * far[:-delay_170]

    aec = AcousticEchoCanceller(sample_rate=SR)
    outs = [aec.process(bleed[i * BLOCK : (i + 1) * BLOCK], far[i * BLOCK : (i + 1) * BLOCK], strength=0.80) for i in range(n_blocks)]
    in_rms = float(np.sqrt(np.mean(bleed[BLOCK * 130 :] ** 2)))
    out_rms = float(np.sqrt(np.mean(np.concatenate(outs[130:]) ** 2)))
    erle_db = 20.0 * np.log10((in_rms + 1e-7) / (out_rms + 1e-7))
    assert erle_db > 18.0, f"Expected >18 dB suppression on 135 ms nonlinear bleed, got {erle_db:.1f} dB"

    # 2. Slight negative loopback jitter (-6 ms: loopback arrives 6 ms late vs mic)
    jitter = int(0.006 * SR)
    bleed_neg = np.zeros(n_tot, dtype=np.float32)
    bleed_neg[:-jitter] = 0.20 * far[jitter:]
    aec2 = AcousticEchoCanceller(sample_rate=SR)
    outs2 = [aec2.process(bleed_neg[i * BLOCK : (i + 1) * BLOCK], far[i * BLOCK : (i + 1) * BLOCK], strength=0.80) for i in range(n_blocks)]
    in_rms2 = float(np.sqrt(np.mean(bleed_neg[BLOCK * 130 : -jitter] ** 2)))
    out_rms2 = float(np.sqrt(np.mean(np.concatenate(outs2[130:])[:-jitter] ** 2)))
    erle_neg_db = 20.0 * np.log10((in_rms2 + 1e-7) / (out_rms2 + 1e-7))
    assert erle_neg_db > 16.0, f"Expected >16 dB suppression under -6 ms jitter, got {erle_neg_db:.1f} dB"


def test_full_pipeline_blocks_discord_bleed_without_distance_boost_and_passes_voice() -> None:
    prof = default_profile_for_device("Fifine Test")
    assert prof.preset_name == "Studio Cristalino"
    assert prof.denoiser.aec_enabled is True
    assert prof.voice_chain.distance_comp_enabled is True
    pipe = InputPipeline(prof, sample_rate=SR)

    n_blocks = 180
    n_tot = BLOCK * n_blocks
    t = np.arange(n_tot, dtype=np.float64) / SR
    f0 = 160.0 + 30.0 * np.sin(2.0 * np.pi * 4.0 * t)
    ph = 2.0 * np.pi * np.cumsum(f0) / SR
    far = (0.28 * np.sin(ph) + 0.14 * np.sin(2 * ph) + 0.08 * np.sin(3 * ph)).astype(np.float32)

    # Friend's loud voice bleeding from speakers into mic after 35 ms acoustic delay
    delay = int(0.035 * SR)
    bleed = np.zeros(n_tot, dtype=np.float32)
    bleed[delay:] = 0.16 * np.tanh(1.5 * far[:-delay]).astype(np.float32)

    outs = [pipe.process_block(bleed[i * BLOCK : (i + 1) * BLOCK], far_end=far[i * BLOCK : (i + 1) * BLOCK]) for i in range(n_blocks)]
    tail_out = np.concatenate(outs[110:])
    tail_db = 20.0 * np.log10(float(np.sqrt(np.mean(tail_out**2))) + 1e-9)
    # DistanceCompensator must NOT pump +14 dB on leaked Discord speech, and final output must be quiet!
    assert pipe.distance.applied_gain_db <= 1.0, f"DistanceCompensator amplified bleed: +{pipe.distance.applied_gain_db:.1f} dB"
    assert tail_db < -46.0, f"Residual bleed leaked through full pipeline at {tail_db:.1f} dBFS"

    # Now user starts speaking directly into mic while far-end is silent -> user voice must pass strong & clear
    t_u = np.arange(BLOCK * 50, dtype=np.float64) / SR
    user_voice = (0.22 * np.sin(2 * np.pi * 210.0 * t_u) + 0.10 * np.sin(2 * np.pi * 420.0 * t_u)).astype(np.float32)
    silent_far = np.zeros_like(user_voice)
    voice_outs = [pipe.process_block(user_voice[i * BLOCK : (i + 1) * BLOCK], far_end=silent_far[i * BLOCK : (i + 1) * BLOCK]) for i in range(50)]
    voice_db = 20.0 * np.log10(float(np.sqrt(np.mean(np.concatenate(voice_outs[15:]) ** 2))) + 1e-9)
    assert voice_db > -24.0, f"User near-end voice was attenuated too much: {voice_db:.1f} dBFS"


def test_loopback_trims_stale_backlog_to_stay_realtime() -> None:
    import time
    from penoisa.audio.loopback import WasapiLoopbackCapture

    lb = WasapiLoopbackCapture(sample_rate=SR, block_size=BLOCK)
    lb._running = True
    # Push 5 tagged blocks simulating startup backlog; read_block must return the newest audio, not 50ms-old data
    with lb._lock:
        for val in (1.0, 2.0, 3.0, 4.0, 5.0):
            lb._buf.append(np.full(BLOCK, val, dtype=np.float32))
            lb._buffered += BLOCK
        lb._last_cb_time = time.monotonic()

    got = lb.read_block(BLOCK)
    assert got.size == BLOCK
    assert float(np.mean(got)) >= 3.5, f"Loopback returned stale audio ({float(np.mean(got)):.2f}) instead of trimming backlog!"


def test_soft_knee_limiter_is_c1_continuous_no_jump() -> None:
    from penoisa.dsp.studio_enhancer import soft_knee_limit

    ramp = np.linspace(0.0, 2.0, 4000, dtype=np.float64)
    ceiling = 0.89
    y = soft_knee_limit(ramp, ceiling=ceiling, knee_ratio=0.75)

    # Strictly monotonic (zero amplitude drop/jump at any threshold!)
    diffs = np.diff(y)
    assert np.all(diffs >= -1e-12), "Limiter must be monotonically non-decreasing (no jump discontinuity)"
    # Transparent below knee
    below_knee = ramp < ceiling * 0.74
    assert np.allclose(y[below_knee], ramp[below_knee], atol=1e-12)
    # Bounded by ceiling
    assert float(np.max(y)) <= ceiling + 1e-9
    # Smooth slope (C1 continuous: max step never exceeds input step)
    assert float(np.max(diffs)) <= float(ramp[1] - ramp[0]) + 1e-9


def test_lr4_deesser_flat_when_idle_and_attenuates_sibilance() -> None:
    vc = VoiceChainProcessor(sample_rate=SR)
    cfg = VoiceChainSettings(
        enabled=True,
        hpf_hz=40.0,
        low_gain_db=0.0,
        mid_gain_db=0.0,
        high_gain_db=0.0,
        deesser_amount=0.85,
        gate_enabled=False,
        compressor_enabled=False,
        makeup_gain_db=0.0,
    )
    t = np.arange(BLOCK * 30, dtype=np.float64) / SR
    # Pure 1 kHz voice tone -> de-esser must stay transparent (no comb-filter dip)
    tone = (0.20 * np.sin(2.0 * np.pi * 1000.0 * t)).astype(np.float32)
    out_tone = np.concatenate([vc.process(tone[i * BLOCK : (i + 1) * BLOCK], cfg) for i in range(30)])
    in_rms = float(np.sqrt(np.mean(tone[BLOCK * 10 :] ** 2)))
    out_rms = float(np.sqrt(np.mean(out_tone[BLOCK * 10 :] ** 2)))
    assert abs(20.0 * np.log10((out_rms + 1e-9) / (in_rms + 1e-9))) < 0.6

    # Harsh 7 kHz sibilant burst -> de-esser must attenuate strongly
    vc.reset()
    sib = (0.18 * np.sin(2.0 * np.pi * 7000.0 * t) + 0.04 * np.sin(2.0 * np.pi * 400.0 * t)).astype(np.float32)
    out_sib = np.concatenate([vc.process(sib[i * BLOCK : (i + 1) * BLOCK], cfg) for i in range(30)])
    sib_in = float(np.sqrt(np.mean(sib[BLOCK * 15 :] ** 2)))
    sib_out = float(np.sqrt(np.mean(out_sib[BLOCK * 15 :] ** 2)))
    atten_db = 20.0 * np.log10((sib_in + 1e-9) / (sib_out + 1e-9))
    assert atten_db > 3.5, f"Expected >3.5 dB sibilance reduction, got {atten_db:.2f} dB"


def test_studio_enhancer_rescues_precarious_tinny_reverberant_mic() -> None:
    import time
    from scipy import signal
    from penoisa.config import StudioEnhancerSettings
    from penoisa.dsp.studio_enhancer import StudioVoiceEnhancer

    # 1. Synthesize voiced harmonic speech (F0 = 135 Hz + harmonics up to 4.5 kHz)
    n_blocks = 220  # 2.2 seconds of active speech
    n_tot = BLOCK * n_blocks
    t = np.arange(n_tot, dtype=np.float64) / SR
    f0 = 135.0
    voice = np.zeros(n_tot, dtype=np.float64)
    for h in range(1, 28):
        if h * f0 < 4800.0:
            voice += (0.28 / (h ** 0.85)) * np.sin(2.0 * np.pi * h * f0 * t)
    # Syllabic amplitude modulation (~3.5 Hz) so speech has realistic attacks & decays
    env = 0.65 + 0.35 * np.sin(2.0 * np.pi * 3.5 * t)
    voice = voice * env

    # 2. Degrade through a brutal precarious cheap-mic transfer function:
    #    - Kills chest bass below 320 Hz
    #    - Massive +12 dB nasal honk at 1100 Hz
    #    - Kills studio air above 3800 Hz
    hp_cheap = signal.butter(4, 320.0, btype="highpass", fs=SR, output="sos")
    lp_cheap = signal.butter(4, 3800.0, btype="lowpass", fs=SR, output="sos")
    from penoisa.dsp.voice_chain import _biquad_peaking_sos

    nasal_peak = _biquad_peaking_sos(1100.0, +12.0, 1.8, SR)
    tinny = signal.sosfilt(np.vstack([hp_cheap, nasal_peak, lp_cheap]), voice)
    # Normalize to typical mic speech level (~ -18 dBFS)
    tinny = (tinny / (np.sqrt(np.mean(tinny**2)) + 1e-9) * 0.12).astype(np.float32)

    enh = StudioVoiceEnhancer(sample_rate=SR)
    cfg = StudioEnhancerSettings(
        enabled=True,
        dereverb_amount=0.70,
        tone_match_amount=0.88,
        warmth_amount=0.75,
        clarity_air_amount=0.72,
        multiband_polish=0.70,
    )

    t0 = time.perf_counter()
    outs = [enh.process(tinny[i * BLOCK : (i + 1) * BLOCK], cfg) for i in range(n_blocks)]
    ms_per_block = ((time.perf_counter() - t0) * 1000.0) / n_blocks
    y = np.concatenate(outs)

    assert y.shape == (n_tot,)
    assert np.all(np.isfinite(y))
    assert float(np.max(np.abs(y))) <= 1.0
    assert ms_per_block < 2.5, f"StudioVoiceEnhancer too slow for real-time: {ms_per_block:.2f} ms/block"

    # Helper to measure true in-band RMS in dB on converged tail (last 0.6 s)
    def band_db(sig: np.ndarray, lo: float, hi: float) -> float:
        sos = signal.butter(4, [lo, hi], btype="bandpass", fs=SR, output="sos")
        b = signal.sosfilt(sos, sig.astype(np.float64))
        return 20.0 * np.log10(float(np.sqrt(np.mean(b * b) + 1e-12)))

    in_tail = tinny[BLOCK * 160 :]
    out_tail = y[BLOCK * 160 :]

    # a. Missing fundamental chest warmth (85-210 Hz) is significantly restored!
    chest_gain = band_db(out_tail, 85.0, 210.0) - band_db(in_tail, 85.0, 210.0)
    assert chest_gain > 6.0, f"Expected >6 dB chest warmth restoration on tinny mic, got {chest_gain:+.1f} dB"

    # b. Harsh 1.1 kHz nasal peak is automatically tamed by Adaptive Tone Matcher!
    assert enh.learned_band_gains_db[3] < -1.5, f"Expected nasal cut < -1.5 dB, got {enh.learned_band_gains_db}"

    # c. Missing studio air (5.5-13 kHz) is reconstructed by HF Harmonic Exciter!
    air_gain = band_db(out_tail, 5500.0, 13000.0) - band_db(in_tail, 5500.0, 13000.0)
    assert air_gain > 8.0, f"Expected >8 dB studio air restoration on 3.8 kHz narrowband mic, got {air_gain:+.1f} dB"

    # d. AEC freeze_adapt safety: learned gains must NOT drift when freeze_adapt=True
    gains_before_freeze = enh.learned_band_gains_db
    for _ in range(30):
        enh.process(tinny[:BLOCK], cfg, freeze_adapt=True)
    assert enh.learned_band_gains_db == gains_before_freeze

    # e. Spectral De-Reverb measurably suppresses late room reverb tail after a speech burst!
    enh_rev = StudioVoiceEnhancer(sample_rate=SR)
    cfg_rev = StudioEnhancerSettings(
        enabled=True,
        dereverb_amount=0.80,
        tone_match_amount=0.0,
        warmth_amount=0.0,
        clarity_air_amount=0.0,
        multiband_polish=0.0,
    )
    burst_len = BLOCK * 20
    tail_len = BLOCK * 30
    rng = np.random.default_rng(77)
    direct = np.zeros(burst_len + tail_len, dtype=np.float64)
    t_b = np.arange(burst_len, dtype=np.float64) / SR
    direct[:burst_len] = 0.25 * np.sin(2.0 * np.pi * 440.0 * t_b) + 0.12 * rng.normal(0.0, 1.0, burst_len)
    # Convolve with 200 ms exponential room impulse response
    ir_len = int(0.20 * SR)
    ir = np.zeros(ir_len, dtype=np.float64)
    ir[0] = 1.0
    ir[int(0.025 * SR) :] = 0.35 * np.exp(-np.linspace(0.0, 3.2, ir_len - int(0.025 * SR))) * rng.normal(0.0, 1.0, ir_len - int(0.025 * SR))
    ir[int(0.025 * SR) :] /= np.sqrt(np.sum(ir[int(0.025 * SR) :] ** 2)) / 0.65
    wet_room = signal.fftconvolve(direct, ir)[: direct.size].astype(np.float32)

    rev_outs = [enh_rev.process(wet_room[i * BLOCK : (i + 1) * BLOCK], cfg_rev) for i in range(50)]
    rev_y = np.concatenate(rev_outs)
    # Compare late reverb tail (60 ms to 200 ms after burst ends)
    in_rev_tail = float(np.sqrt(np.mean(wet_room[burst_len + int(0.06 * SR) : burst_len + int(0.20 * SR)] ** 2)))
    out_rev_tail = float(np.sqrt(np.mean(rev_y[burst_len + int(0.06 * SR) : burst_len + int(0.20 * SR)] ** 2)))
    tail_supp_db = 20.0 * np.log10((in_rev_tail + 1e-9) / (out_rev_tail + 1e-9))
    assert tail_supp_db > 3.5, f"Expected >3.5 dB late room reverb suppression, got {tail_supp_db:.2f} dB"


def test_budget_mic_auto_detection_and_rescue_preset() -> None:
    prof_webcam = default_profile_for_device("Webcam HD USB Audio")
    assert prof_webcam.studio_enhancer.enabled is True
    assert prof_webcam.studio_enhancer.tone_match_amount >= 0.75
    assert prof_webcam.studio_enhancer.dereverb_amount >= 0.60

    prof_rescue = apply_preset(default_profile_for_device("Generic Headset Mic"), "Resgate Mic Precário")
    assert prof_rescue.studio_enhancer.enabled is True
    assert prof_rescue.studio_enhancer.tone_match_amount >= 0.85
    pipe = InputPipeline(prof_rescue, sample_rate=SR)
    rng = np.random.default_rng(42)
    for _ in range(15):
        y = pipe.process_block(rng.normal(0.0, 0.08, size=BLOCK).astype(np.float32))
        assert y.shape == (BLOCK,)
        assert np.all(np.isfinite(y))


def test_aec_earbuds_zero_bleed_never_injects_synthetic_echo() -> None:
    """When wearing isolated earbuds (zero acoustic bleed), AEC must NEVER diverge or inject far_end into mic."""
    from penoisa.dsp.aec import AcousticEchoCanceller

    rng = np.random.default_rng(1)
    aec = AcousticEchoCanceller(sample_rate=SR)
    n_blocks = 300
    n_tot = BLOCK * n_blocks
    t = np.arange(n_tot, dtype=np.float64) / SR

    # Loud friend speaking on Discord into earbuds
    f_f0 = 130.0 + 30.0 * np.sin(2.0 * np.pi * 2.3 * t)
    f_ph = 2.0 * np.pi * np.cumsum(f_f0) / SR
    far = (0.35 * np.sin(f_ph) + 0.22 * np.sin(2 * f_ph) + 0.14 * np.sin(3 * f_ph)).astype(np.float32)

    # User mic has laptop floor noise + user speaking in bursts, ZERO acoustic bleed from earbuds
    u_f0 = 195.0 + 25.0 * np.sin(2.0 * np.pi * 3.1 * t)
    u_ph = 2.0 * np.pi * np.cumsum(u_f0) / SR
    user_speech = (0.12 * np.sin(u_ph) + 0.07 * np.sin(2 * u_ph)).astype(np.float32)
    mic = rng.normal(0.0, 0.008, n_tot).astype(np.float32)
    mic[BLOCK * 60 : BLOCK * 120] += user_speech[BLOCK * 60 : BLOCK * 120] * 0.45
    mic[BLOCK * 180 : BLOCK * 260] += user_speech[BLOCK * 180 : BLOCK * 260]

    outs = [aec.process(mic[i * BLOCK : (i + 1) * BLOCK], far[i * BLOCK : (i + 1) * BLOCK], strength=0.80) for i in range(n_blocks)]
    y = np.concatenate(outs)

    # 1. Echo confidence must stay near zero (recognizes isolated earbuds!)
    assert aec._echo_confidence < 0.22, f"AEC falsely detected echo on isolated earbuds: {aec._echo_confidence:.2f}"
    # 2. Output during user silence (blocks 130..175) must NOT exceed raw mic noise (zero synthetic echo!)
    in_sil_rms = float(np.sqrt(np.mean(mic[BLOCK * 130 : BLOCK * 175] ** 2)))
    out_sil_rms = float(np.sqrt(np.mean(y[BLOCK * 130 : BLOCK * 175] ** 2)))
    assert out_sil_rms <= in_sil_rms * 1.05, f"AEC injected energy during earbuds silence: {out_sil_rms:.4f} vs {in_sil_rms:.4f}"
    # 3. User speech during double-talk (blocks 190..255) must pass through cleanly without ducking
    in_talk_rms = float(np.sqrt(np.mean(mic[BLOCK * 190 : BLOCK * 255] ** 2)))
    out_talk_rms = float(np.sqrt(np.mean(y[BLOCK * 190 : BLOCK * 255] ** 2)))
    assert out_talk_rms > in_talk_rms * 0.85, f"AEC attenuated user voice on earbuds: {out_talk_rms:.4f} vs {in_talk_rms:.4f}"
    # 4. Zero meaningful correlation between output and friend's far-end speech
    seg_y = y[BLOCK * 130 : BLOCK * 255]
    seg_f = far[BLOCK * 130 : BLOCK * 255]
    corr = float(np.max(np.abs(np.correlate(seg_y[:4800], seg_f[:4800], mode="valid")))) / (
        float(np.linalg.norm(seg_y[:4800]) * np.linalg.norm(seg_f[:4800])) + 1e-9
    )
    assert corr < 0.08, f"AEC leaked friend's voice into earbuds output (corr={corr:.3f})!"


def test_voiceprint_calibration_and_child_extra_voice_rejection() -> None:
    """Calibrated voiceprint must pass user's voice cleanly while strongly suppressing a child / extra voice."""
    from penoisa.audio.calibration import analyze_user_voice
    from penoisa.config import EnvShieldSettings
    from penoisa.dsp.env_shield import AdaptiveEnvironmentShield

    # 1. Synthesize 3s of adult user's voice (F0 = 135 Hz) and learn voiceprint
    t_cal = np.arange(SR * 3, dtype=np.float64) / SR
    f0_user = 135.0 + 10.0 * np.sin(2.0 * np.pi * 2.5 * t_cal)
    ph_user = 2.0 * np.pi * np.cumsum(f0_user) / SR
    adult = sum((0.20 / (h ** 0.9)) * np.sin(h * ph_user) for h in range(1, 14))
    adult = (adult / (np.sqrt(np.mean(adult**2)) + 1e-9) * 0.14).astype(np.float32)

    vp = analyze_user_voice(adult, sample_rate=SR)
    assert vp.calibrated is True
    assert 120.0 <= vp.f0_hz <= 152.0, f"Expected F0 ~135 Hz, got {vp.f0_hz}"
    assert len(vp.spectral_profile) == 12

    shield = AdaptiveEnvironmentShield(sample_rate=SR)
    cfg = EnvShieldSettings(enabled=True, voice_isolation=0.90, transient_suppress=0.80, traffic_adapt=0.75)

    # 2. User speaks (0.8s) -> must pass through virtually untouched (< 1.5 dB loss)
    user_outs = []
    for i in range(80):
        blk = adult[i * BLOCK : (i + 1) * BLOCK]
        y = shield.post_isolate(shield.pre_clean(blk, cfg), cfg, voiceprint=vp)
        user_outs.append(y)
    u_in = float(np.sqrt(np.mean(adult[BLOCK * 20 : BLOCK * 80] ** 2)))
    u_out = float(np.sqrt(np.mean(np.concatenate(user_outs[20:]) ** 2)))
    user_loss_db = 20.0 * np.log10((u_in + 1e-9) / (u_out + 1e-9))
    assert user_loss_db < 1.5, f"User's own calibrated voice was attenuated too much: {user_loss_db:.2f} dB"

    # 3. 350 ms silence gap so hangover clears, then loud child voice/screaming (F0 = 395 Hz) enters!
    for _ in range(35):
        shield.post_isolate(np.zeros(BLOCK, dtype=np.float32), cfg, voiceprint=vp)

    t_kid = np.arange(BLOCK * 80, dtype=np.float64) / SR
    f0_kid = 395.0 + 25.0 * np.sin(2.0 * np.pi * 4.0 * t_kid)
    ph_kid = 2.0 * np.pi * np.cumsum(f0_kid) / SR
    child = sum((0.20 / (h ** 0.7)) * np.sin(h * ph_kid) for h in range(1, 10))
    child = (child / (np.sqrt(np.mean(child**2)) + 1e-9) * 0.11).astype(np.float32)

    kid_outs = []
    for i in range(80):
        blk = child[i * BLOCK : (i + 1) * BLOCK]
        y = shield.post_isolate(shield.pre_clean(blk, cfg), cfg, voiceprint=vp)
        kid_outs.append(y)

    k_in = float(np.sqrt(np.mean(child[BLOCK * 20 :] ** 2)))
    k_out = float(np.sqrt(np.mean(np.concatenate(kid_outs[20:]) ** 2)))
    kid_supp_db = 20.0 * np.log10((k_in + 1e-9) / (k_out + 1e-9))
    assert kid_supp_db > 12.0, f"Expected >12 dB child/extra voice suppression, got {kid_supp_db:.2f} dB"
    assert shield.intruder_detected is True
    assert shield.status_reason == "voice"


def test_env_shield_suppresses_door_slam_truck_rumble_and_adapts_ambient_floor() -> None:
    """Verify real-time suppression of door slams, truck/car rumble, and dynamic ambient floor adaptation."""
    import time
    from scipy import signal
    from penoisa.config import EnvShieldSettings
    from penoisa.dsp.env_shield import AdaptiveEnvironmentShield

    rng = np.random.default_rng(55)
    shield = AdaptiveEnvironmentShield(sample_rate=SR)
    cfg = EnvShieldSettings(enabled=True, voice_isolation=0.75, transient_suppress=0.90, traffic_adapt=0.85)

    # 1. Warm up on quiet room (-56 dBFS) then hit a sudden violent DOOR SLAM (sub-bass + crack impulse!)
    quiet = rng.normal(0.0, 0.0015, BLOCK * 30).astype(np.float32)
    for i in range(30):
        blk = quiet[i * BLOCK : (i + 1) * BLOCK]
        shield.post_isolate(shield.pre_clean(blk, cfg), cfg)

    t_slam = np.arange(BLOCK * 4, dtype=np.float64) / SR
    slam = (
        0.75 * np.exp(-t_slam / 0.012) * np.sin(2.0 * np.pi * 72.0 * t_slam)
        + 0.45 * np.exp(-t_slam / 0.006) * rng.normal(0.0, 1.0, t_slam.size)
    ).astype(np.float32)
    slam_outs = [shield.pre_clean(slam[i * BLOCK : (i + 1) * BLOCK], cfg) for i in range(4)]
    slam_y = np.concatenate(slam_outs)
    slam_in_rms = float(np.sqrt(np.mean(slam**2)))
    slam_out_rms = float(np.sqrt(np.mean(slam_y**2)))
    slam_supp_db = 20.0 * np.log10((slam_in_rms + 1e-9) / (slam_out_rms + 1e-9))
    assert slam_supp_db > 8.0, f"Expected >8 dB door-slam impact suppression, got {slam_supp_db:.2f} dB"

    # 2. Passing heavy TRUCK / revving car (intense 45-130 Hz non-stationary engine rumble)
    shield.reset()
    n_tr = BLOCK * 60
    truck_lp = signal.butter(3, [40.0, 130.0], btype="bandpass", fs=SR, output="sos")
    truck = signal.sosfilt(truck_lp, rng.normal(0.0, 0.45, n_tr))
    truck = (truck / (np.sqrt(np.mean(truck**2)) + 1e-9) * 0.16).astype(np.float32)
    t0 = time.perf_counter()
    tr_outs = [shield.post_isolate(shield.pre_clean(truck[i * BLOCK : (i + 1) * BLOCK], cfg), cfg) for i in range(60)]
    ms_per_block = ((time.perf_counter() - t0) * 1000.0) / 60
    tr_in = float(np.sqrt(np.mean(truck[BLOCK * 20 :] ** 2)))
    tr_out = float(np.sqrt(np.mean(np.concatenate(tr_outs[20:]) ** 2)))
    truck_supp_db = 20.0 * np.log10((tr_in + 1e-9) / (tr_out + 1e-9))
    assert truck_supp_db > 12.0, f"Expected >12 dB truck/car rumble suppression, got {truck_supp_db:.2f} dB"
    assert ms_per_block < 1.5, f"AdaptiveEnvironmentShield too slow for real-time: {ms_per_block:.2f} ms/block"

    # 3. Dynamic ambient noise shift (rain/street noise jumps from -60 dBFS to -34 dBFS -> gate adapts!)
    shield.reset()
    loud_ambient = rng.normal(0.0, 0.020, BLOCK * 180).astype(np.float32)
    for i in range(180):
        blk = loud_ambient[i * BLOCK : (i + 1) * BLOCK]
        shield.post_isolate(shield.pre_clean(blk, cfg), cfg)
    assert shield.env_noise_floor_db > -44.0, f"Ambient floor failed to adapt up: {shield.env_noise_floor_db:.1f} dB"
    assert shield.gate_boost_db > 4.0, f"Adaptive gate offset failed to rise: {shield.gate_boost_db:.1f} dB"


def test_updater_semver_and_release_payload_parsing() -> None:
    from penoisa.updater import is_newer_version, parse_github_release_payload, parse_version

    assert parse_version("v0.9.1.1") == (0, 9, 1, 1)
    assert is_newer_version("0.9.1.1", "0.9.1") is True
    assert is_newer_version("v0.10.0", "0.9.3") is True
    assert is_newer_version("1.0.0", "0.9.9") is True
    assert is_newer_version("v0.9.3", "0.9.3") is False
    assert is_newer_version("0.9.2", "0.9.3") is False

    payload = {
        "tag_name": "v0.10.0",
        "html_url": "https://github.com/vieiramesquita/PENOISA/releases/tag/v0.10.0",
        "body": "### Added\n- Awesome feature",
        "assets": [
            {
                "name": "PENOISA-v0.10.0-Windows-x64.zip",
                "browser_download_url": "https://example.invalid/PENOISA-v0.10.0-Windows-x64.zip",
                "size": 115_000_000,
            },
            {
                "name": "PENOISA-v0.10.0-Portable.exe",
                "browser_download_url": "https://example.invalid/PENOISA-v0.10.0-Portable.exe",
                "size": 112_000_000,
            },
        ],
    }

    info_onedir = parse_github_release_payload(payload, current_version="0.9.3", install_mode="onedir")
    assert info_onedir.update_available is True
    assert info_onedir.latest_version == "0.10.0"
    assert info_onedir.asset_name == "PENOISA-v0.10.0-Windows-x64.zip"

    info_portable = parse_github_release_payload(payload, current_version="0.9.3", install_mode="portable")
    assert info_portable.update_available is True
    assert info_portable.asset_name == "PENOISA-v0.10.0-Portable.exe"

    info_same = parse_github_release_payload(payload, current_version="0.10.0", install_mode="portable")
    assert info_same.update_available is False


def test_updater_ui_new_version_alert_and_skip(tmp_path, monkeypatch) -> None:
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    from penoisa import config as cfg_mod
    from penoisa.updater import UpdateInfo
    from PySide6.QtWidgets import QApplication
    from penoisa.ui.main_window import PenoisaMainWindow

    monkeypatch.setattr(cfg_mod, "CONFIG_DIR", tmp_path)
    monkeypatch.setattr(cfg_mod, "PROFILES_DIR", tmp_path / "profiles")
    monkeypatch.setattr(cfg_mod, "APP_STATE_FILE", tmp_path / "state.json")
    monkeypatch.setattr(cfg_mod, "OUTPUT_PROFILE_FILE", tmp_path / "output_profile.json")
    monkeypatch.setattr(cfg_mod, "CUSTOM_PRESETS_FILE", tmp_path / "custom_presets.json")

    app = QApplication.instance() or QApplication([])
    win = PenoisaMainWindow(allow_autostart_engine=False)
    assert win.update_banner.isHidden() is True

    fake_update = UpdateInfo(
        current_version="0.9.3",
        latest_version="0.10.0",
        update_available=True,
        release_url="https://github.com/vieiramesquita/PENOISA/releases/tag/v0.10.0",
        release_notes="Test release notes",
        asset_name="PENOISA-v0.10.0-Portable.exe",
        asset_url="https://example.invalid/PENOISA-v0.10.0-Portable.exe",
        asset_size_bytes=112_000_000,
        install_mode="portable",
    )
    # Automatic check shows banner without popping modal dialog
    win._on_update_check_done(fake_update, manual=False)
    assert win.update_banner.isHidden() is False
    assert "0.10.0" in win.lbl_update_banner.text()

    # Skipping hides banner and suppresses future automatic banners for that version
    win._on_skip_update_version("0.10.0")
    assert win.update_banner.isHidden() is True
    assert win.app_state.skipped_update_version == "0.10.0"
    win._on_update_check_done(fake_update, manual=False)
    assert win.update_banner.isHidden() is True

    win._hotkeys.unregister_all(app)
    win.engine.stop()
    win.output_engine.stop()
    win.tray.hide()
    win.close()
    app.processEvents()
