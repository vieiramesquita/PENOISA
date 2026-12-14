# Changelog

All notable changes to **PENOISA** will be documented in this file.
Versioning follows [Semantic Versioning](https://semver.org/).

## [0.9.3] - 2026-12-14

### Added
- **Built-in Version Check, New Version Alert & Self-Updater (`penoisa/updater.py`, `penoisa/ui/main_window.py`):**
  - **Silent Background Version Check:** queries GitHub Releases (`/releases/latest`) asynchronously on startup (configurable via `🔄 Check for updates on startup` in **System & Hotkeys**) using Python stdlib only (zero extra binary bloat).
  - **New Version Alert Banner & Clickable Version Badge:** displays a clean neon alert bar (`🚀 New PENOISA update available: vX.Y.Z`) with **`⬇ Update Now`**, **`📋 Notes`**, and dismiss/skip controls, plus System Tray notification and a clickable header `vX.Y.Z` badge (and tray menu shortcut) for on-demand checks.
  - **1-Click Interactive Self-Updater (`_UpdateDialog`):** renders Markdown release notes, streams the matching Windows package (`-Windows-x64.zip` for fast-launch folder installs or `-Portable.exe` for single-file installs) with live MB/% progress and binary header (`PK`/`MZ`) verification, safely swaps files after exit and relaunches the new version automatically (and supports `git pull --ff-only` when running from a clean source checkout).
  - Added full 5-language translations (`en`, `pt-BR`, `fr`, `es`, `ru`) and unit tests covering semver parsing, asset matching, update banner visibility, and version skipping (`45/45` passing).

### Changed
- Increased default collapsed window height slightly (`675px → 725px`) so the 13-pad Soundboard has comfortable breathing room on launch.

## [0.9.2] - 2026-12-12

### Added
- **Adaptive Environment Shield (`penoisa/dsp/env_shield.py`):** continuous real-time environmental resilience (< 0.65 ms/block CPU) engineered to protect calls against unpredictable real-world disturbances:
  - **Target-Speaker Voiceprint Isolation (`🗣 Learn My Voice (4s)` + Auto-Adaptive Mode):** learns the user's personal vocal fundamental ($F_0$), 12-band normalized spectral voiceprint, and close-mic level (`analyze_user_voice` in `calibration.py`) to reject extra background voices (children talking/screaming, family, TV, office chatter) while keeping the primary speaker's consonants and endings intact via 190 ms hangover.
  - **Sub-Block (2 ms) Transient / Impact Suppressor (Pre-Denoiser):** catches sudden door slams, desk bumps, dropped objects, and loud claps with 0.25 ms click-free attack before they can saturate DeepFilterNet3 or trigger compressor/AGC pumping.
  - **Dynamic Car / Truck Sub-Rumble Guard & Continuous Ambient Floor Tracker:** detects non-stationary 25–95 Hz engine rumble surges (passing trucks, revving cars, motorcycles) to crossfade an adaptive 165 Hz HPF, while continuously tracking shifting ambient noise (rain, open windows, busy streets) to auto-adjust the Noise Gate threshold in real time.
  - **Downstream Protection:** automatically freezes `StudioVoiceEnhancer` Auto-EQ and `DistanceCompensator` (+14 dB auto-leveler) whenever background voices, door slams, or passing trucks are detected so intruders are never amplified.
- **UI & 5-Language i18n:** added `🗣 Learn My Voice (4s)` button in the calibration bar, full **Adaptive Environment Shield** controls inside the scrollable **Denoise & AEC** tab, `ENV` live telemetry in the LCD strip, and reactive Penosa mascot alerts across all 5 languages (`en`, `pt-BR`, `fr`, `es`, `ru`).
- **Acoustic Resilience Tests (`tests/test_dsp.py`):** added regression tests for voiceprint calibration, loud child/extra voice rejection, door-slam impact clamping, truck/car rumble suppression, and dynamic ambient floor adaptation (`43/43` passing).

## [0.9.1.1] - 2026-12-11

### Added
- **Visible App Version in Desktop UI (`penoisa/ui/main_window.py`):** added a dynamic `vX.Y.Z` badge next to the `PENOISA` title in the top header bar, plus the active version in the window title bar and System Tray tooltip so users can always see which release they are running.

## [0.9.1] - 2026-12-10

### Fixed
- **Critical Earbuds / Isolated Headphones Synthetic Echo Fix (`penoisa/dsp/aec.py`):**
  - **Root cause:** When wearing sealed earbuds/headphones (zero physical speaker bleed), the unconstrained NLMS filter `W` could adapt onto uncorrelated mic noise/speech and then subtract `y = W * far_end` from silence (`e = d - y`), paradoxically **injecting the remote friends' voices back into the microphone** (up to `-28 dBFS` before downstream Auto-Distance/Studio gain!).
  - **Shadow-Filter + Online Coherence / Echo-Presence Detector:** `AcousticEchoCanceller` now runs `W` as a shadow filter and continuously measures normalized mic-to-prediction correlation and true energy reduction during far-end-only frames.
  - **Strict Energy-Reduction Safety Invariant (`||e|| <= ||d||`):** linear subtraction and residual Wiener suppression only engage when real acoustic speaker bleed is confirmed (`_echo_confidence > 0.24`, `e_pow < 0.94 * d_pow`, `dot(d, y) > 0`). On isolated earbuds/headphones, AEC stays 100% transparent (`e = d`) with zero synthetic echo injection and zero double-talk voice ducking, while preserving full >18 dB speaker-bleed cancellation when speakers are actually leaking.
  - Added regression test `test_aec_earbuds_zero_bleed_never_injects_synthetic_echo` (`41/41` passing).

## [0.9.0] - 2026-12-10

### Added
- **Studio Voice Restorer Engine (`penoisa/dsp/studio_enhancer.py`):** real-time 48 kHz vocal restoration DSP designed to deliver studio-grade broadcast audio even on cheap, thin, nasal, muffled, or reverberant microphones (webcams, built-in laptop mics, budget headsets):
  - **STFT Spectral De-Reverb:** physical room-tail decay tracker with a direct-sound deadzone that suppresses hollow bathroom/empty-room reverberation without dulling sustained vowels.
  - **Adaptive Studio Tone Matcher (Auto-EQ for Microphones):** speech-gated 7-band perceptual profiler (`85 Hz – 13.5 kHz`) that learns the microphone's tonal flaws in ~2 seconds of talking and smoothly sculpts phase-linear STFT corrections toward a Shure SM7B / broadcast studio reference curve (taming nasal 1 kHz honk and boxiness while freezing during silence or AEC echo).
  - **Psychoacoustic Bandwidth Extender:** missing-fundamental chest warmth synthesizer (`82–215 Hz` via harmonic intermodulation + even-order tube warmth) and level-independent Aphex-style Studio Air exciter (`5–14 kHz` with automatic sibilance protection) that reconstruct frequencies budget capsules physically fail to capture.
  - **3-Band Broadcast Multiband Dynamics:** exact 4th-order Linkwitz-Riley (`LR4`) crossovers at `280 Hz` and `2.8 kHz` leveling chest body, midrange presence, and crisp consonants independently.
- **New Soundboard Preset — `Budget Mic Rescue` / `Resgate Mic Precário` (`🛠`):** 1-click aggressive studio restoration preset across all 5 languages (`en`, `pt-BR`, `fr`, `es`, `ru`), plus automatic baseline tuning for detected webcam/laptop/headset/Realtek/Bluetooth microphones.
- **Advanced UI Controls & Telemetry:** added Studio Voice Restorer enable toggle, `Reset Auto-Tone` button, 5 fine-tuning sliders inside the scrollable **Voice Chain** tab, and live `ST` tone-correction readout in the LCD status bar.
- **Objective Acoustic Regression Tests (`tests/test_dsp.py`):** added 4 new tests verifying precarious narrowband/reverberant mic restoration (+16 dB chest warmth, -7 dB nasal taming, +17 dB studio air, room-tail suppression), C¹-continuous limiter monotonicity, LR4 de-esser phase transparency, and budget-mic auto-detection (`40/40` passing).

### Fixed
- **C¹-Continuous Soft-Knee Limiter (`voice_chain.py`, `distance.py`):** replaced threshold-switched `if peak > 0.85 * ceiling: tanh(...)` limiter with a strictly continuous soft-knee limiter, eliminating ~1.8 dB amplitude jumps and crackle on loud vocal peaks.
- **Phase-Coherent LR4 De-Esser (`voice_chain.py`):** replaced subtractive Butterworth bandpass de-essing (which caused metallic phase-cancellation comb notches) with a flat-summing LR4 split-band crossover at `5.2 kHz` and per-sample gain ramping.
- **Exact COLA `sqrt-Hann` STFT Windowing (`denoisers.py`):** upgraded `SpectralPreCleaner` and `SpectralGateDenoiser` to matched analysis + synthesis `sqrt-Hann` windows, removing 94 Hz frame-boundary roughness.

## [0.8.2] - 2026-12-10

### Fixed
- **Major Acoustic Echo Cancellation (AEC) & Discord Bleed Overhaul (`loopback.py`, `aec.py`, `distance.py`, `voice_chain.py`, `pipeline.py`, `engine.py`):**
  - **Fixed non-causal loopback lag (~70 ms backlog):** `WasapiLoopbackCapture` now caps buffer latency at ~20 ms, trims stale backlog automatically on clock drift, and flushes after the microphone stream starts so the far-end reference always arrives time-aligned with live mic capture.
  - **Fixed Auto-Distance amplifying residual echo (+14 dB bug):** `DistanceCompensator` now freezes and drops positive boost immediately whenever AEC detects far-end-only bleed (`echo_dominant`), stopping residual Discord voices from ever being boosted back up to speaking volume.
  - **Upgraded `AcousticEchoCanceller` (0.78 ms/block CPU):** doubled echo tail from 106 ms to **213 ms** (20 overlap-save partitions), added a **1-frame (10.7 ms) causal mic alignment cushion** (resilient to negative driver jitter), online acoustic-coupling tracking, improved Double-Talk Detection, and a **50%-overlap Spectral Wiener Residual Echo Suppressor (RES)** with 213 ms reverb hangover for nonlinear headphone/speaker bleed.
  - **Echo-Aware Noise Gate:** dynamically raises the gate threshold and deepens the closed floor (`-54 dB`) during far-end-only bleed while keeping instant 4 ms attack when the user speaks.
  - Added 3 regression tests covering 135 ms nonlinear bleed, negative loopback jitter, full-pipeline bleed blocking without Auto-Distance boost, and loopback backlog trimming (`36/36` passing).

## [0.8.1] - 2026-12-09

### Changed
- **Smooth Dual-Curve Spectrum Analyzer (`penoisa/ui/meters.py`):**
  - Replaced segmented spectrum bars with two silky-smooth Catmull-Rom cubic spline curves (**Raw Mic** in translucent amber vs. **PENOISA** in mode-synced neon glow with gradient fill).
  - Added gentle spatial (`[0.22, 0.56, 0.22]`) and asymmetric temporal smoothing (fast attack, fluid release) + subtle horizontal dB grid lines inside the glass LCD frame.
  - Updated legend icon (`— PENOISA`) across all 5 languages and refreshed the official GitHub screenshot (`docs/screenshot.png`).

## [0.8.0] - 2026-12-08

### Added
- **Multi-Language Support / Live Internationalization (`penoisa/i18n.py`):**
  - **English (`en`)** is now the default application language (and default `README.md` language).
  - Added full live translations for **Português (Brasil) (`pt-BR`)**, **Français (`fr`)**, **Español (`es`)**, and **Русский (`ru`)**.
  - Added a live **Language selector** (`🌐 Language`) inside **Advanced Settings → System & Hotkeys** that instantaneously updates all buttons, tabs, sliders, tooltips, Soundboard preset labels, Penosa mascot speech bubbles/boops, spectrum legend, LCD telemetry, and System Tray menus without restarting the audio engine.
  - Internal preset keys remain stable across all languages so existing saved microphone profiles and global hotkeys never break when switching languages.
  - Added unit tests verifying 100% key parity across all 5 languages and live switching in `PenoisaMainWindow`.
- **Documentation & Visual Polish:**
  - Added official high-resolution desktop interface screenshot (`docs/screenshot.png`) showcased in `README.md` and linked `CHANGELOG.md` directly from the repository homepage.

### Fixed
- Fixed Qt mnemonic ampersand escaping (`&` → `&&`) in the collapsible `Advanced Settings` drawer button across all 5 languages and explicitly listed `penoisa.i18n` in `penoisa.spec`.

## [0.7.0] - 2026-12-08

### Changed
- **Neo-Winamp / WMP 2000s Hi-Fi Deck Redesign (`theme.py`, `meters.py`, `mascot_widget.py`, `main_window.py`):**
  - Brushed dark gunmetal 3D-beveled chassis, glossy Aqua/WMP-style sculpted buttons, chrome porthole bezel around Penosa, and recessed phosphor-glass LCD bar.
  - Classic **Winamp segmented LED spectrum analyzer** (32 columns × 14 LED rows with green → neon-accent → red gradient and gravity peak-hold caps) + segmented LED VU meters.
  - **Collapsible `⚙ Configurações Avançadas` drawer** (collapsed by default for a clean, compact deck; expands smoothly to reveal all 5 advanced tabs).
  - Fixed squashed/overlapping Soundboard pads with fixed comfortable height (`38px`) and crisp spacing.
  - Fixed Qt mnemonic underscores (`&` → `&&`) in tab titles and replaced clipped header pills with a single clean monospace LCD telemetry strip.

## [0.6.4] - 2026-12-08

### Fixed
- Enforced launching cleanly in `Crystal Studio` (`Studio Cristalino`) on every startup (`always_start_studio = True`, keeping learned room calibration intact) and isolated all UI smoke tests to `tmp_path` so running `pytest` never overwrites `~/.penoisa`.

## [0.6.3] - 2026-12-08

### Fixed
- Updated offscreen UI smoke test to accept zero audio devices on headless GitHub Actions `windows-latest` runners, enabling green automated Windows `.zip` and `-Portable.exe` builds.

## [0.6.1] - 2026-12-08

### Added
- **Standalone Windows Executables (`.exe`) — zero Python or `uv` required!**
  - Added frozen-mode path resolver (`penoisa/paths.py`) and updated autostart/desktop-shortcut creation (`penoisa/system_integration.py`) to point directly to `PENOISA.exe`.
  - Added lean PyInstaller spec (`penoisa.spec`, ~109 MB excluding unused QtWebEngine/matplotlib/av) + local build script (`scripts/build_windows.ps1`).
  - Added automated **GitHub Actions Release workflow** (`.github/workflows/release.yml`) that builds and publishes both `PENOISA-vX.Y.Z-Windows-x64.zip` (fast-launch folder) and `PENOISA-vX.Y.Z-Portable.exe` (single-file portable) directly to GitHub Releases on every `v*` tag.

## [0.6.0] - 2026-12-08

### Added
- **4 new Voice FX presets on the Soundboard (now 12 pads, 3×4 grid):**
  - 🌸 **Anime Kawaii** (`+6.5 st` pitch shift + bright airy female-formant sculpting + subtle shimmer chorus)
  - 😈 **Demônio / Boss** (`-6.5 st` main + `-11.5 st` sub-octave layer + dark saturation + cavern resonance)
  - 🚀 **Astronauta / Apollo** (NASA communications bandpass + helmet micro-reverb + automatic **2475 Hz Quindar Tone** beep)
  - 🎤 **Caverna / Eco Épico** (multi-tap 145/285/430 ms canyon echo with progressive lowpass damping)
- **Dedicated Penosa avatar for every single Soundboard profile + Mute (14 total avatars):** including custom Nano Banana renders for **Mute** (zipped beak + red X eyes), **Anime Kawaii** (pink bow + sakura petals), **Demônio Boss** (flaming horns), **Astronauta Apollo** (glass space helmet + Saturn), and **Caverna** (bioluminescent crystals), plus dedicated neon variations for Podcast, Eco, Robot, Megaphone, and Raw Bypass.
- Expanded global hotkeys to `Ctrl+Alt+1..8` + `Ctrl+Alt+B` (Bypass) + `Ctrl+Alt+M` (Mute).

### Changed
- Enforced **`Studio Cristalino`** as the strict default preset across all microphones (including Fifine and Webcams).

## [0.5.0] - 2026-12-08

### Added
- **Global Keyboard Hotkeys (`penoisa/ui/hotkeys.py`):** native Win32 `RegisterHotKey` support (works inside games and Discord without Alt+Tab, zero keylogger overhead): `Ctrl+Alt+1..5` for presets, `Ctrl+Alt+B` for A/B Bypass, and `Ctrl+Alt+M` for instant Mic Mute.
- **Daily-Driver OS Integration (`penoisa/system_integration.py`, `scripts/PENOISA_Silent.vbs`):** auto-start engine on launch, start minimized on Windows/Linux login (`--minimized`), 1-click Desktop shortcut creation with the official Penosa icon, and silent `.vbs` launcher (zero terminal window).
- **Quick 5-Second Voice Test Recorder (`⏺ Testar 5s`):** records 5 s of the final processed signal (post-AEC, DeepFilterNet3, Auto-Distance, Voice FX) and replays it on your headphones so you hear exactly what your friends hear on Discord.
- **Hot-Plug & Sleep/Wake Auto-Reconnect:** 2-second watchdog detects stalled/disconnected USB microphones and automatically refreshes devices and reconnects the engine.
- **User Custom Presets (Save / Delete / Export / Import JSON)** stored in `~/.penoisa/custom_presets.json`.
- **Headphone & Speaker AutoEQ (`penoisa/dsp/autoeq.py`):** 8 built-in Harman-inspired corrective curves plus full `.txt` importer for standard AutoEQ.app / Equalizer APO `ParametricEQ.txt` files.

## [0.4.0] - 2026-12-08

### Added
- **Adaptive Distance / Reclined-Chair Compensator ("Modo Cadeira Deitada")** (`penoisa/dsp/distance.py`):
  - **Speech-Gated Auto-Leveler (post-DeepFilterNet3):** smoothly brings quiet/distant speech up to target loudness (`-18 dBFS`, up to `+14 dB` boost) while freezing gain during silence (zero noise pumping).
  - **Dynamic Proximity & Room-Distance EQ:** estimates speaker distance continuously from required gain + low/mid proximity ratio, automatically restoring cardioid warmth (`150 Hz`), trimming distant room boxiness (`480 Hz`), lifting consonant clarity (`3.2 kHz`), and tightening reverberant tails.
  - **Live UI telemetry & Penosa reaction:** added `Dist: Perto / Médio / Longe (+X dB)` pill, max boost & proximity restore sliders, and Penosa's `"🪑 Cadeira deitada!"` reaction.

### Performance
- Replaced per-band boolean-masking spectrum analyzer with a precomputed matrix-projection FFT analyzer (`_FastSpectrumAnalyzer`), noticeably cutting overall per-block DSP latency even with Distance Compensation enabled.

## [0.3.1] - 2026-12-08

### Changed
- Replaced the mascot with **Penosa** 🐔🎧 — our futuristic acoustic robo-chicken with a holographic equalizer comb across all 4 pixel-consistent reactive modes (`Penosa Studio`, `Penosa Rádio`, `Cyber-Penosa`, `DJ Penosa Bass`), updated app/tray icon, playful speech bubbles, and GitHub README showcase.

## [0.3.0] - 2026-12-08

### Added
- **Official PENOISA Mascot ("Peno")** generated with Nano Banana in 4 pixel-aligned reactive poses (`mascot_studio.png`, `mascot_radio.png`, `mascot_cyborg.png`, `mascot_edm.png`) plus multi-resolution app/tray icon (`app_icon.png`, `app_icon.ico`).
- **Playful Live-Reactive Studio UI (`MascotStageWidget`):** animated neon aura & bounce synced to voice/music RMS at 30 FPS, reactive status speech bubble (Studio, Radio, Cyborg Overclock, Club Bass Drop, AEC Echo Shield), clickable mascot "boop" easter egg, emoji soundboard presets, and mode-synced FFT spectrum colors.

## [0.2.0] - 2026-12-08

### Added
- **Acoustic Echo Cancellation (AEC)** via Windows WASAPI Loopback (`pyaudiowpatch`) + Partitioned Frequency-Domain Adaptive Filter (FDAF NLMS) and double-talk-safe Residual Echo Suppressor (`penoisa/dsp/aec.py`, `penoisa/audio/loopback.py`), eliminating Discord/speaker bleed into sensitive microphones.
- **Stereo Output Pipeline** (`penoisa/dsp/output_pipeline.py`, `penoisa/audio/output_engine.py`) with 5-band mastering EQ, psychoacoustic sub-bass harmonic punch, Bass Mono (<130 Hz), Mid/Side Stereo Widener, bus glue compressor, and true-peak limiter.
- **Linux (PipeWire / PulseAudio) & WSL2 (WSLg) support** (`penoisa/platform_info.py`, `penoisa/audio/linux_virtual.py`, `scripts/setup_linux.sh`), including 1-click creation of `PENOISA_Virtual_Mic` and `PENOISA_Music_Enhancer` via `pactl`.
- **Cross-platform Integration Diagnostics** (`--diagnose` + UI alert banner + Discord/OBS setup guide).

### Fixed
- **Ciborgue Grave silent output:** replaced `pedalboard.PitchShift` (which returned 0 samples on 10 ms blocks) with a zero-priming dual-tap modulated delay-line real-time pitch shifter (`_RealtimePitchShifter`).
- **End-of-sentence word duplication / slapback echo:** fixed `DeepFilterNet3Denoiser` framing buffer priming (`512` samples) and exact `1536`-sample dry-delay phase alignment, defaulted DeepFilterNet3 presets to `strength=1.0` (controlled via native `atten_lim_db`), and added 5 dB hysteresis + 160 ms hold time to the Noise Gate.

## [0.1.0] - 2026-12-08

### Added
- Initial MVP: 48 kHz real-time input DSP pipeline (DeepFilterNet3 ONNX, RNNoise + VAD, Spectral Gate), 3-second room/microphone calibration with automatic tonal notch filters, broadcast voice chain, creative Voice FX (Studio, Radio with Roger Beep, Robot, Megaphone, Telephone), and PySide6 dark-studio desktop UI with live FFT visualizer and System Tray.
