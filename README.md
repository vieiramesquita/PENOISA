# PENOISA — Personal Noise Filtering & Audio Improvement

Software pessoal multiplataforma (**Windows WASAPI**, **Linux PipeWire/PulseAudio** e **WSL2/WSLg**) de filtragem de ruído estado-da-arte (48 kHz nativo, leve em CPU, zero VRAM), calibração acústica por microfone, modulação criativa de voz e melhoria estéreo de saída em tempo real.

## Recursos

- **Supressão de Ruído SOTA Leve (48 kHz nativo):**
  - **DeepFilterNet 3** via ONNX Runtime em CPU (~1.36 ms por bloco de 10 ms com cadeia vocal completa no Ryzen 7 5700X, 0 MB VRAM).
  - **RNNoise** (ultra-leve com VAD neural integrado).
  - **Spectral Gate Adaptativo** (zero-ML) + **Pré-limpeza Espectral** da sala.
- **Calibração Acústica por Periférico (3s):**
  - Perfis individuais salvos por microfone em `~/.penoisa/profiles/`.
  - Aprende piso de ruído estacionário + cria *notch filters* automáticos para zumbidos tonais (60 Hz, 120 Hz, 180 Hz, ventoinha, coil whine USB).
- **Cadeia Vocal Broadcast:** High-Pass Filter, EQ 3 bandas, De-Esser dinâmico, Noise Gate suave (assistido por VAD), Compressor soft-knee, Makeup Gain e Limiter anti-clipping.
- **Voice FX em Tempo Real:** `Studio Broadcast`, `Rádio / Walkie-Talkie` (bandpass + saturação + estática + **Roger Beep automático**), `Robô / Androide`, `Ciborgue Grave` (Pitch Shift + Ring Mod), `Megafone` e `Telefone`.
- **Pipeline de Saída Estéreo (Música Eletrônica, Jogos e Calls):**
  - **Sub-Bass Psicoacústico** (harmônicas controladas 95–310 Hz), **Bass Mono (<130 Hz)**, **Mid/Side Stereo Widener**, EQ 5 bandas estéreo, Bus Punch Compressor e True-Peak Limiter.
- **Integração Multiplataforma (Discord / OBS / Meet):**
  - **Windows:** diagnóstico automático do VB-Audio Virtual Cable (detecta `CABLE Output` desabilitado e mismatch de 48 kHz) + WASAPI Shared Mode.
  - **Linux (PipeWire / PulseAudio) e WSL2 (WSLg):** criação automática em 1 clique de **`PENOISA_Virtual_Mic`** e **`PENOISA_Music_Enhancer`** via `pactl` (zero drivers de terceiros!).

---

## Como Executar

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

# Em WSL2 compartilhando o diretório do Windows (venv isolado em ~/.penoisa-venv):
UV_PROJECT_ENVIRONMENT=$HOME/.penoisa-venv uv run penoisa --diagnose
UV_PROJECT_ENVIRONMENT=$HOME/.penoisa-venv uv run penoisa --setup-linux-virtual
UV_PROJECT_ENVIRONMENT=$HOME/.penoisa-venv uv run penoisa
```

> **Dica WSL2 vs Windows:** No WSL2/WSLg, o PENOISA cria e usa dispositivos no PulseServer do WSLg (`RDPSource`/`RDPSink`) — ideal para apps Linux rodando no WSLg. Se o Discord estiver rodando no Windows, execute o PENOISA no Windows nativo para acessar o microfone USB e o VB-Cable com latência mínima WASAPI.

## Testes Automatizados

```powershell
uv run pytest -v
```
