<p align="center">
  <img src="penoisa/assets/mascot_studio.png" width="230" alt="Penosa — Official PENOISA Mascot" />
</p>

<h1 align="center">PENOISA — Personal Noise Filtering & Audio Improvement</h1>

<p align="center">
  <b>SOTA 48 kHz Real-Time Noise Filtering (Lightweight CPU, 0 MB VRAM) • Studio Voice Restorer (Budget Mic → Studio) • Per-Microphone Acoustic Calibration • Anti-Bleed AEC • 13-Pad Voice FX Soundboard • Stereo Output & AutoEQ</b>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/version-0.9.3-00d4ff?style=for-the-badge" alt="Version 0.9.3" />
  <img src="https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.12" />
  <img src="https://img.shields.io/badge/Windows%20%7C%20Linux%20%7C%20WSL2-WASAPI%20%2F%20PipeWire-22c55e?style=for-the-badge" alt="Cross-Platform" />
  <img src="https://img.shields.io/badge/Languages-EN%20%7C%20PT--BR%20%7C%20FR%20%7C%20ES%20%7C%20RU-f59e0b?style=for-the-badge" alt="5 Languages" />
  <img src="https://img.shields.io/badge/VRAM-0%20MB-a855f7?style=for-the-badge" alt="0 MB VRAM" />
</p>

<p align="center">
  <img src="docs/screenshot.png" width="900" alt="PENOISA Desktop Interface — 48 kHz Neo-Winamp Hi-Fi Deck" />
</p>

---

## Meet Penosa 🐔🎧 (14 Dedicated Live-Reactive Avatars)

**Penosa** — our futuristic acoustic robo-chicken with a holographic equalizer crest — features a **dedicated avatar for every Soundboard preset + Mute + DJ Bass**, reacting live at 30 FPS to your voice and music:

| ✨ Penosa Studio | 🌸 Penosa Kawaii | 😈 Penosa Boss | 🚀 Penosa Apollo |
| :---: | :---: | :---: | :---: |
| <img src="penoisa/assets/mascot_studio.png" width="160" /> | <img src="penoisa/assets/mascot_anime.png" width="160" /> | <img src="penoisa/assets/mascot_demon.png" width="160" /> | <img src="penoisa/assets/mascot_space.png" width="160" /> |

| 📻 Penosa Radio | 👾 Cyber-Penosa | 🎤 Penosa Cave | 🔇 Mic Muted |
| :---: | :---: | :---: | :---: |
| <img src="penoisa/assets/mascot_radio.png" width="160" /> | <img src="penoisa/assets/mascot_cyborg.png" width="160" /> | <img src="penoisa/assets/mascot_cave.png" width="160" /> | <img src="penoisa/assets/mascot_mute.png" width="160" /> |

*(+ **🔊 DJ Penosa Bass**, **🎙 Podcast**, **⚡ Eco**, **🤖 Android**, **📢 Megaphone**, and **🔌 Raw Bypass**!)*

---

## Features

- **Multi-Language Live UI (5 Languages):**
  - **English (Default)**, **Português (Brasil)**, **Français**, **Español**, and **Русский** — switchable live inside **Advanced Settings → System & Hotkeys** without interrupting audio.
- **Neo-Winamp / 2000s Hi-Fi Deck UI:**
  - Brushed dark gunmetal 3D-beveled chassis, smooth dual-curve Catmull-Rom neon spectrum analyzer (Raw Mic vs. PENOISA), monospace LCD telemetry strip, 13-pad Soundboard, and a collapsible **Advanced Settings** drawer (collapsed by default).
- **Lightweight SOTA Noise Suppression (Native 48 kHz, ~1.1 ms per 10 ms block on CPU):**
  - **DeepFilterNet 3** via ONNX Runtime on CPU (0 MB VRAM, crystal-clear full-band 48 kHz voice with zero muffling).
  - **RNNoise** (ultra-lightweight with built-in neural VAD).
  - **Adaptive Spectral Gate** (zero-ML) + **Room Spectral Pre-Clean**.
- **Adaptive Environment Shield (Extra Voices, Doors & Traffic):**
  - **Target-Speaker Voiceprint (`🗣 Learn My Voice 4s` + Auto Mode):** learns your personal pitch ($F_0$) and 12-band voiceprint to block children, family, TV, or coworkers in the background while keeping your voice crystal-clear.
  - **2 ms Impact & Door-Slam Suppressor:** catches sudden slams, desk bumps, and claps before they hit the denoiser or compressor.
  - **Dynamic Traffic & Auto-Room Adaptation:** automatically filters passing trucks/revving cars and dynamically adjusts the noise gate as ambient noise rises or falls.
- **Anti-Bleed Acoustic Echo Cancellation (AEC):**
  - Captures speaker/headphone reference via **Windows WASAPI Loopback** (`pyaudiowpatch`) with no extra cables and applies a **Partitioned FDAF NLMS** adaptive filter + double-talk-safe Residual Echo Suppressor — stopping people on Discord from hearing themselves through your mic.
- **Per-Microphone Room Calibration (3s):**
  - Individual profiles automatically saved per microphone in `~/.penoisa/profiles/`.
  - Learns stationary room noise floor and generates surgical notch filters for tonal hums (50/60 Hz, 120 Hz, 180 Hz, PC fans, USB coil whine).
- **Auto-Distance ("Reclined Chair Mode"):**
  - Speech-gated auto-leveler (freezes in silence — zero noise pumping) + dynamic proximity restoration (restores vocal warmth at 150 Hz, trims room boxiness at 480 Hz, and lifts clarity at 3.2 kHz when you lean back from the mic).
- **Studio Voice Restorer (Any Budget Mic → Broadcast Studio):**
  - **STFT Spectral De-Reverb:** suppresses hollow "bathroom / empty room" reflections on omnidirectional laptop & webcam mics while keeping direct speech untouched.
  - **Adaptive Studio Tone Matcher (Auto-EQ):** continuously learns your microphone's tonal flaws across 7 vocal bands (`85 Hz – 13.5 kHz`) and neutralizes nasal honk, cardboard boxiness, and muffled highs automatically.
  - **Psychoacoustic Bandwidth Extender:** reconstructs missing chest warmth (`82–215 Hz`) and silky studio air (`5–14 kHz`, sibilance-protected) that cheap capsules physically fail to capture.
  - **3-Band LR4 Broadcast Multiband Dynamics** + **C¹ Soft-Knee Limiter** + **Phase-Coherent LR4 De-Esser**.
- **Broadcast Voice Chain:** High-Pass Filter, 3-band EQ, phase-coherent LR4 dynamic De-Esser, hysteresis Noise Gate (5 dB + 160 ms hold), soft-knee Compressor, Makeup Gain, and C¹ anti-clipping Limiter.
- **13-Pad Real-Time Voice FX Soundboard:** `Crystal Studio` *(always default on launch)*, `Budget Mic Rescue 🛠`, `Podcast / Broadcast`, `Ultra-Light (Eco)`, `Radio / Walkie-Talkie` (+ **Roger Beep**), `Robot / Android`, `Deep Cyborg`, `Megaphone`, `Anime Kawaii 🌸` (+6.5 st + airy female formant/shimmer), `Demon / Final Boss 😈` (sub-octave + cavern), `Astronaut / Apollo 🚀` (helmet + **2475 Hz Quindar Tone**), `Cave / Epic Echo 🎤`, and `Raw (Bypass)`.
- **Stereo Output Pipeline + AutoEQ (Electronic Music, Gaming & Calls):**
  - **Headphone / Speaker AutoEQ:** built-in Harman-inspired curves + `.txt` importer for AutoEQ.app / Equalizer APO `ParametricEQ.txt` files.
  - **Psychoacoustic Sub-Bass** (95–310 Hz harmonic punch), **Bass Mono (<130 Hz)**, **Mid/Side Stereo Widener**, 5-band stereo EQ, Bus Punch Compressor, and True-Peak Limiter.
- **Frictionless Daily Driver:**
  - **Global Hotkeys (`Ctrl+Alt+1..8`, `Ctrl+Alt+B`, `Ctrl+Alt+M`)** via native Win32 (works in games & Discord without Alt+Tab).
  - **Test 5s (`⏺ Test 5s`):** records 5 seconds of your fully processed voice and plays it back so you hear exactly what your friends hear.
  - **USB Hot-Plug Auto-Reconnect**, **Custom User Presets** (Save/Delete/Export/Import JSON), **Built-in GitHub Version Check & 1-Click Self-Updater**, **Auto-Start minimized to System Tray**, and silent launcher (`scripts/PENOISA_Silent.vbs`).
- **Cross-Platform Integration (Discord / OBS / Meet):**
  - **Windows:** automatic VB-Audio Virtual Cable diagnostics (`CABLE Output`, 48 kHz) + WASAPI Shared Mode.
  - **Linux (PipeWire / PulseAudio) & WSL2 (WSLg):** 1-click creation of **`PENOISA_Virtual_Mic`** and **`PENOISA_Music_Enhancer`** via `pactl`.

---

## Direct Download (Windows — No Python / No `uv` Needed)

Grab the ready-to-run compiled build from **[GitHub Releases](https://github.com/vieiramesquita/PENOISA/releases/latest)**:

- **`PENOISA-v0.9.3-Windows-x64.zip`** *(Recommended — launches in < 1s)*: extract and double-click **`PENOISA.exe`**.
- **`PENOISA-v0.9.3-Portable.exe`** *(Single-file portable)*: one standalone `.exe` with Penosa's icon — just download and run!

> **First time on Windows:** install [VB-Audio Virtual Cable](https://vb-audio.com/Cable/) (PENOISA automatically checks your setup and guides you in 2 clicks to wire it into Discord, OBS, or Meet).
>
> **Can't find `CABLE Output (VB-Audio Virtual Cable)`?** Make sure you extract the downloaded `.zip`, right-click **`VBCABLE_Setup_x64.exe`** → **Run as Administrator** → **Install Driver**, and **reboot Windows** so the virtual audio driver is loaded.

---

## Running from Source (Developer Mode)

### Windows (WASAPI + VB-Audio Virtual Cable)

```powershell
uv sync --extra dev
uv run penoisa --diagnose       # Check VB-Cable / 48 kHz / Discord readiness
uv run penoisa --list-devices   # List WASAPI audio peripherals
uv run penoisa --benchmark      # Benchmark DSP on 10 ms blocks
uv run penoisa                  # Launch desktop Hi-Fi Deck + System Tray
```

### Native Linux (PipeWire / PulseAudio) & WSL2 (WSLg)

```bash
chmod +x scripts/setup_linux.sh
./scripts/setup_linux.sh

# Native Linux:
uv run penoisa --setup-linux-virtual   # Creates PENOISA_Virtual_Mic + PENOISA_Music_Enhancer
uv run penoisa --diagnose
uv run penoisa

# WSL2 sharing a Windows directory (isolated venv in ~/.penoisa-venv):
UV_PROJECT_ENVIRONMENT=$HOME/.penoisa-venv uv run penoisa --diagnose
UV_PROJECT_ENVIRONMENT=$HOME/.penoisa-venv uv run penoisa --setup-linux-virtual
UV_PROJECT_ENVIRONMENT=$HOME/.penoisa-venv uv run penoisa
```

## Automated Tests

```powershell
uv run pytest -v
```

---

## Changelog

See the full release history in **[CHANGELOG.md](CHANGELOG.md)**.

- **`v0.9.3`** — Built-in **Version Check, New Version Alert Banner & 1-Click Self-Updater** via GitHub Releases (supports fast-launch `.zip`, single-file `-Portable.exe`, and clean `git pull` source checkouts, with live progress and 5-language UI).
- **`v0.9.2`** — **Adaptive Environment Shield:** target-speaker voiceprint isolation (`🗣 Learn My Voice 4s` + auto mode) to reject extra voices (children, family, TV), 2 ms impact/door-slam suppressor, dynamic truck/car sub-rumble guard, and continuous ambient noise floor tracking.
- **`v0.9.1.1`** — Added live app version badge (`vX.Y.Z`) in the header bar, window title, and System Tray tooltip.
- **`v0.9.1`** — Critical AEC shadow-filter & strict energy-reduction fix preventing synthetic echo injection on sealed earbuds/isolated headphones (`||e|| ≤ ||d||`).
- **`v0.9.0`** — **Studio Voice Restorer** (budget mic → broadcast studio via STFT De-Reverb, Adaptive 7-band Auto-EQ, psychoacoustic chest warmth & studio air, 3-band LR4 dynamics), new `Budget Mic Rescue 🛠` preset, C¹ soft-knee limiter, LR4 De-Esser, and COLA `sqrt-Hann` STFT windowing.
- **`v0.8.2`** — Major anti-bleed AEC overhaul: eliminated 70 ms loopback lag, upgraded AEC to 213 ms tail + Spectral Wiener RES + causal jitter cushion, and made Auto-Distance & Noise Gate echo-aware so residual Discord voices are never amplified.
- **`v0.8.1`** — Replaced segmented bar spectrum with silky-smooth Catmull-Rom dual-curve neon analyzer (Raw Mic vs. PENOISA) with temporal smoothing and updated README screenshot.
- **`v0.8.0`** — English set as default language with live 5-language UI switching (`EN`, `PT-BR`, `FR`, `ES`, `RU`) + official desktop screenshot.
- **`v0.7.0`** — Neo-Winamp / WMP 2000s Hi-Fi Deck redesign, 32×14 segmented LED spectrum analyzer, fixed 3×4 Soundboard, and collapsible **Advanced Settings** drawer.
- **`v0.6.1 – v0.6.4`** — Automated GitHub Actions standalone Windows builds (`.zip` + `-Portable.exe`), strict `Crystal Studio` startup default, and isolated UI tests.
- **`v0.6.0`** — 4 new Voice FX presets (`Anime Kawaii`, `Demon / Final Boss`, `Astronaut / Apollo`, `Cave / Epic Echo`) + 14 dedicated Penosa avatars (1 per preset + Mute + DJ Bass).
- **`v0.5.0`** — Win32 Global Hotkeys (`Ctrl+Alt+1..8`, `B`, `M`), 5s processed voice test playback, USB hot-plug auto-reconnect, Custom Presets, and Headphone AutoEQ (`.txt` importer).
- **`v0.4.0`** — Adaptive Auto-Distance ("Reclined Chair Mode") with speech-gated auto-leveler + dynamic proximity EQ and fast matrix-projection spectrum analyzer.
- **`v0.3.0 – v0.3.1`** — Introduction of **Penosa** 🐔🎧 live-reactive mascot stage and official app/tray icon.
- **`v0.2.0`** — Anti-Bleed Acoustic Echo Cancellation (AEC via WASAPI Loopback), Stereo Output Pipeline, Linux/WSL2 virtual device setup, and Deep Cyborg pitch-shifter fix.
- **`v0.1.0`** — Initial 48 kHz real-time DSP MVP (DeepFilterNet 3 ONNX, RNNoise, room calibration notches, broadcast voice chain, and PySide6 Studio UI).

---

## Authorship

Developed in partnership by **Vinícius Vieira Mesquita** ([@vieiramesquita](https://github.com/vieiramesquita)) & **Antigravity (Google DeepMind)** — a personal real-time audio engineering project.
