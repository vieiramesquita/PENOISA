"""Cross-platform runtime environment detection (Windows, native Linux, WSL2/WSLg)."""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class PlatformInfo:
    os_name: str  # "windows" | "linux" | "macos" | "other"
    is_wsl: bool
    audio_backend: str  # "wasapi" | "pipewire" | "pulseaudio" | "wslg-pulse" | "alsa" | "coreaudio"
    has_pactl: bool
    has_pavucontrol: bool
    pulse_server: str


def is_windows() -> bool:
    return platform.system().lower() == "windows"


def is_linux() -> bool:
    return platform.system().lower() == "linux"


def is_wsl() -> bool:
    if not is_linux():
        return False
    if os.environ.get("WSL_DISTRO_NAME") or os.environ.get("WSL_INTEROP"):
        return True
    try:
        proc_ver = Path("/proc/version").read_text(encoding="utf-8", errors="ignore").lower()
        return "microsoft" in proc_ver or "wsl" in proc_ver
    except OSError:
        return False


def detect_platform() -> PlatformInfo:
    sys_name = platform.system().lower()
    if sys_name == "windows":
        return PlatformInfo(
            os_name="windows",
            is_wsl=False,
            audio_backend="wasapi",
            has_pactl=False,
            has_pavucontrol=False,
            pulse_server="",
        )
    if sys_name == "darwin":
        return PlatformInfo(
            os_name="macos",
            is_wsl=False,
            audio_backend="coreaudio",
            has_pactl=False,
            has_pavucontrol=False,
            pulse_server="",
        )

    wsl = is_wsl()
    has_pactl = shutil.which("pactl") is not None
    has_pavu = shutil.which("pavucontrol") is not None
    pulse_srv = os.environ.get("PULSE_SERVER", "")

    backend = "alsa"
    if wsl and ("wslg" in pulse_srv.lower() or Path("/mnt/wslg/PulseServer").exists()):
        backend = "wslg-pulse"
    elif has_pactl:
        try:
            out = subprocess.check_output(
                ["pactl", "info"], text=True, stderr=subprocess.DEVNULL, timeout=2.0
            ).lower()
            if "pipewire" in out:
                backend = "pipewire"
            elif "pulseaudio" in out:
                backend = "pulseaudio"
        except Exception:
            backend = "pulseaudio" if pulse_srv else "alsa"
    elif shutil.which("pw-cli") is not None:
        backend = "pipewire"

    return PlatformInfo(
        os_name="linux" if sys_name == "linux" else "other",
        is_wsl=wsl,
        audio_backend=backend,
        has_pactl=has_pactl,
        has_pavucontrol=has_pavu,
        pulse_server=pulse_srv,
    )
