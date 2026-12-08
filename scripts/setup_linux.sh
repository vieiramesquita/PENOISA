#!/usr/bin/env bash
# PENOISA — Setup script for Debian / Ubuntu / WSL2 (WSLg)
# Installs native audio libraries (PortAudio, PulseAudio/PipeWire CLI, ALSA Pulse plugin)
# plus Qt6 GUI runtime deps and syncs the isolated Python 3.12 environment via uv.

set -euo pipefail

echo "=== PENOISA Linux / WSL2 Setup ==="

if command -v apt-get >/dev/null 2>&1; then
    echo "[1/3] Instalando dependências de áudio e Qt6 (Debian/Ubuntu/WSL2)..."
    sudo apt-get update
    sudo apt-get install -y \
        libportaudio2 \
        pulseaudio-utils \
        libasound2-plugins \
        libegl1 \
        libxkbcommon0 \
        libxcb-cursor0 \
        libgl1 \
        libdbus-1-3 \
        curl
    # Optional mixer GUI (ignore failure on minimal headless setups)
    sudo apt-get install -y pavucontrol || true
elif command -v dnf >/dev/null 2>&1; then
    echo "[1/3] Instalando dependências (Fedora/RHEL)..."
    sudo dnf install -y portaudio pulseaudio-utils alsa-plugins-pulseaudio pavucontrol
elif command -v pacman >/dev/null 2>&1; then
    echo "[1/3] Instalando dependências (Arch)..."
    sudo pacman -Sy --needed portaudio libpulse pavucontrol
else
    echo "Gerenciador de pacotes não reconhecido. Garanta: libportaudio2, pactl (pulseaudio-utils) e Qt6/XCB libs."
fi

if ! command -v uv >/dev/null 2>&1; then
    echo "[2/3] Instalando uv..."
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
fi

echo "[3/3] Sincronizando ambiente Python 3.12 do PENOISA (.venv-linux)..."
# Use a separate venv path when sharing a repo folder with Windows (/mnt/e/...)
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$SCRIPT_DIR"

if grep -qi microsoft /proc/version 2>/dev/null; then
    # Keep WSL venv inside native Linux filesystem (~/.penoisa-venv) for fast I/O & no Windows .venv clash!
    export UV_PROJECT_ENVIRONMENT="$HOME/.penoisa-venv"
    echo "WSL2 detectado: usando venv nativo Linux em $UV_PROJECT_ENVIRONMENT (não conflita com .venv do Windows!)"
fi

uv sync --extra dev

echo ""
echo "✓ Setup concluído! Comandos:"
if grep -qi microsoft /proc/version 2>/dev/null; then
    echo "  UV_PROJECT_ENVIRONMENT=\$HOME/.penoisa-venv uv run penoisa --diagnose"
    echo "  UV_PROJECT_ENVIRONMENT=\$HOME/.penoisa-venv uv run penoisa --setup-linux-virtual"
    echo "  UV_PROJECT_ENVIRONMENT=\$HOME/.penoisa-venv uv run penoisa"
else
    echo "  uv run penoisa --diagnose"
    echo "  uv run penoisa --setup-linux-virtual"
    echo "  uv run penoisa"
fi
