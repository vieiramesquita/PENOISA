<p align="center">
  <img src="penoisa/assets/mascot_studio.png" width="230" alt="Penosa — Mascote oficial do PENOISA" />
</p>

<h1 align="center">PENOISA — Personal Noise Filtering & Audio Improvement</h1>

<p align="center">
  <b>Filtragem de ruído SOTA em 48 kHz (leve em CPU, zero VRAM) • Calibração acústica por periférico • AEC Anti-Vazamento • Voice FX • Saída Estéreo</b>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/version-0.6.4-00d4ff?style=for-the-badge" alt="Version 0.6.4" />
  <img src="https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.12" />
  <img src="https://img.shields.io/badge/Windows%20%7C%20Linux%20%7C%20WSL2-WASAPI%20%2F%20PipeWire-22c55e?style=for-the-badge" alt="Cross-Platform" />
  <img src="https://img.shields.io/badge/VRAM-0%20MB-a855f7?style=for-the-badge" alt="0 MB VRAM" />
</p>

---

## Conheça a Penosa 🐔🎧 (14 Avatares Dedicados Reativos ao Vivo)

A **Penosa** — nossa galinha acústica futurista com crista de equalizador holográfico — tem um **avatar exclusivo para cada perfil da Soundboard + Mute + DJ Bass**, reagindo a 30 FPS ao volume da sua voz/música:

| ✨ Penosa Studio | 🌸 Penosa Kawaii | 😈 Penosa Boss | 🚀 Penosa Apollo |
| :---: | :---: | :---: | :---: |
| <img src="penoisa/assets/mascot_studio.png" width="160" /> | <img src="penoisa/assets/mascot_anime.png" width="160" /> | <img src="penoisa/assets/mascot_demon.png" width="160" /> | <img src="penoisa/assets/mascot_space.png" width="160" /> |

| 📻 Penosa Rádio | 👾 Cyber-Penosa | 🎤 Penosa Caverna | 🔇 Mic Mutado |
| :---: | :---: | :---: | :---: |
| <img src="penoisa/assets/mascot_radio.png" width="160" /> | <img src="penoisa/assets/mascot_cyborg.png" width="160" /> | <img src="penoisa/assets/mascot_cave.png" width="160" /> | <img src="penoisa/assets/mascot_mute.png" width="160" /> |

*(+ **🔊 DJ Penosa Bass**, **🎙 Podcast**, **⚡ Eco**, **🤖 Androide**, **📢 Megafone** e **🔌 Raw Bypass**!)*

---

## Recursos

- **Supressão de Ruído SOTA Leve (48 kHz nativo, ~1.6 ms por bloco de 10 ms em CPU):**
  - **DeepFilterNet 3** via ONNX Runtime em CPU (0 MB de VRAM, sem "abafar" a voz como modelos de 16 kHz).
  - **RNNoise** (ultra-leve com VAD neural integrado).
  - **Spectral Gate Adaptativo** (zero-ML) + **Pré-limpeza Espectral** da sala.
- **Cancelamento de Eco Acústico (AEC) Anti-Vazamento:**
  - Captura a referência dos alto-falantes/fone via **Windows WASAPI Loopback** (`pyaudiowpatch`) sem cabos extras e aplica filtro adaptativo **Partitioned FDAF NLMS** + Supressor de Eco Residual com *Double-Talk Detector* — impedindo que outras pessoas no Discord se ouçam pelo seu microfone.
- **Calibração Acústica por Periférico (3s):**
  - Perfis individuais salvos automaticamente por microfone em `~/.penoisa/profiles/`.
  - Aprende o piso de ruído estacionário da sala e cria *notch filters* cirúrgicos para zumbidos tonais (60 Hz, 120 Hz, 180 Hz, ventoinha, coil whine USB).
- **Auto-Distância ("Modo Cadeira Deitada"):** Auto-Leveler guiado por fala (congela no silêncio — zero *noise pumping*) + restauração dinâmica de proximidade (devolve corpo vocal em 150 Hz, corta som de quarto em 480 Hz e realça clareza em 3.2 kHz quando você afasta do microfone).
- **Cadeia Vocal Broadcast:** High-Pass Filter, EQ 3 bandas, De-Esser dinâmico, Noise Gate com histerese (5 dB) + hold time (160 ms), Compressor soft-knee, Makeup Gain e Limiter anti-clipping.
- **Soundboard de 12 Voice FX em Tempo Real:** `Studio Cristalino` *(padrão)*, `Podcast`, `Ultra-Leve (Eco)`, `Rádio / Walkie-Talkie` (+ **Roger Beep**), `Robô`, `Ciborgue Grave`, `Megafone`, `Anime Kawaii 🌸` (+6.5 st + formante feminino/shimmer), `Demônio / Boss 😈` (sub-oitava + caverna), `Astronauta / Apollo 🚀` (capacete + **Quindar Tone**), `Caverna / Eco Épico 🎤` e `Cru (Bypass)`.
- **Pipeline de Saída Estéreo + AutoEQ (Música Eletrônica, Jogos e Calls):**
  - **AutoEQ de Fones/Caixas:** curvas Harman embutidas + importador de arquivos `.txt` do AutoEQ.app / Equalizer APO.
  - **Sub-Bass Psicoacústico** (harmônicas 95–310 Hz), **Bass Mono (<130 Hz)**, **Mid/Side Stereo Widener**, EQ 5 bandas estéreo, Bus Punch Compressor e True-Peak Limiter.
- **Uso Diário Sem Atrito:**
  - **Hotkeys Globais (`Ctrl+Alt+1..5`, `Ctrl+Alt+B`, `Ctrl+Alt+M`)** via Win32 nativo (funciona em jogos/Discord sem Alt+Tab).
  - **Testar 5s (`⏺ Testar 5s`):** grava e reproduz exatamente como seus amigos te ouvem.
  - **Auto-Reconnect USB / Suspensão**, **Presets Customizados** (Salvar/Exportar/Importar), **Auto-Start minimizado na bandeja** e launcher silencioso (`scripts/PENOISA_Silent.vbs`).
- **Integração Multiplataforma (Discord / OBS / Meet):**
  - **Windows:** diagnóstico automático do VB-Audio Virtual Cable (`CABLE Output`, 48 kHz) + WASAPI Shared Mode.
  - **Linux (PipeWire / PulseAudio) e WSL2 (WSLg):** criação automática em 1 clique de **`PENOISA_Virtual_Mic`** e **`PENOISA_Music_Enhancer`** via `pactl`.

---

## Download Direto (Windows — Sem Python / Sem `uv`)

Baixe a versão compilada pronta na aba **[Releases do GitHub](https://github.com/vieiramesquita/PENOISA/releases/latest)**:

- **`PENOISA-v0.6.4-Windows-x64.zip`** *(Recomendado — abre em < 1s)*: extraia a pasta e dê dois cliques em **`PENOISA.exe`**.
- **`PENOISA-v0.6.4-Portable.exe`** *(Arquivo único)*: um único `.exe` portátil com o ícone da Penosa — só baixar e abrir!

> **Primeira vez no Windows:** tenha o [VB-Audio Virtual Cable](https://vb-audio.com/Cable/) instalado (o próprio PENOISA faz o diagnóstico automático e te guia em 2 cliques para ligar no Discord/OBS/Meet).

---

## Como Executar (Modo Desenvolvedor / Código-Fonte)

### Windows (WASAPI + VB-Audio Virtual Cable)

```powershell
uv sync --extra dev
uv run penoisa --diagnose       # Verifica VB-Cable / 48 kHz / Discord
uv run penoisa --list-devices   # Lista periféricos WASAPI
uv run penoisa --benchmark      # Benchmark DSP em blocos de 10 ms
uv run penoisa                  # Abre interface desktop + System Tray
```

### Linux Nativo (PipeWire / PulseAudio) e WSL2 (WSLg)

```bash
chmod +x scripts/setup_linux.sh
./scripts/setup_linux.sh

# Em Linux nativo:
uv run penoisa --setup-linux-virtual   # Cria PENOISA_Virtual_Mic + PENOISA_Music_Enhancer
uv run penoisa --diagnose
uv run penoisa

# Em WSL2 compartilhando diretório Windows (venv isolado em ~/.penoisa-venv):
UV_PROJECT_ENVIRONMENT=$HOME/.penoisa-venv uv run penoisa --diagnose
UV_PROJECT_ENVIRONMENT=$HOME/.penoisa-venv uv run penoisa --setup-linux-virtual
UV_PROJECT_ENVIRONMENT=$HOME/.penoisa-venv uv run penoisa
```

## Testes Automatizados

```powershell
uv run pytest -v
```

---

## Autoria

Desenvolvido em parceria por **Vinícius Vieira Mesquita** ([@vieiramesquita](https://github.com/vieiramesquita)) & **Antigravity (Google DeepMind)** — projeto pessoal de engenharia de áudio em tempo real.
