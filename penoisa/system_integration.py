"""OS startup registration (Windows HKCU Run / Linux XDG autostart) and silent desktop shortcut creation."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from penoisa.paths import get_assets_dir, is_frozen
from penoisa.platform_info import is_linux, is_windows

try:
    import winreg
except Exception:
    winreg = None


RUN_KEY_PATH = r"Software\Microsoft\Windows\CurrentVersion\Run"
RUN_VALUE_NAME = "PENOISA"


def _windows_pythonw_path() -> Path:
    exe = Path(sys.executable)
    pythonw = exe.with_name("pythonw.exe")
    return pythonw if pythonw.exists() else exe


def _project_root() -> Path:
    return Path(__file__).resolve().parent.parent


def _icon_path() -> Path:
    return get_assets_dir() / "app_icon.ico"


def is_autostart_enabled() -> bool:
    if is_windows() and winreg is not None:
        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, RUN_KEY_PATH, 0, winreg.KEY_READ) as key:
                val, _ = winreg.QueryValueEx(key, RUN_VALUE_NAME)
                return bool(val)
        except OSError:
            return False
    if is_linux():
        return (Path.home() / ".config" / "autostart" / "penoisa.desktop").exists()
    return False


def set_autostart(enabled: bool) -> tuple[bool, str]:
    """Enable or disable automatic launch on OS login (minimized to System Tray, zero terminal window)."""
    if is_windows() and winreg is not None:
        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, RUN_KEY_PATH, 0, winreg.KEY_SET_VALUE) as key:
                if enabled:
                    if is_frozen():
                        cmd = f'"{sys.executable}" --minimized'
                    else:
                        pyw = _windows_pythonw_path()
                        cmd = f'"{pyw}" -m penoisa --minimized'
                    winreg.SetValueEx(key, RUN_VALUE_NAME, 0, winreg.REG_SZ, cmd)
                    return True, "PENOISA configurado para iniciar minimizado com o Windows."
                else:
                    try:
                        winreg.DeleteValue(key, RUN_VALUE_NAME)
                    except FileNotFoundError:
                        pass
                    return True, "Inicialização automática com o Windows desativada."
        except OSError as exc:
            return False, f"Erro ao atualizar Registro do Windows: {exc}"

    if is_linux():
        autostart_dir = Path.home() / ".config" / "autostart"
        desktop_file = autostart_dir / "penoisa.desktop"
        try:
            if enabled:
                autostart_dir.mkdir(parents=True, exist_ok=True)
                icon = Path(__file__).resolve().parent / "assets" / "app_icon.png"
                desktop_file.write_text(
                    "[Desktop Entry]\n"
                    "Type=Application\n"
                    "Name=PENOISA\n"
                    "Comment=Personal Noise Filtering & Audio Improvement\n"
                    f"Exec={sys.executable} -m penoisa --minimized\n"
                    f"Icon={icon}\n"
                    "Terminal=false\n"
                    "Categories=AudioVideo;Audio;\n",
                    encoding="utf-8",
                )
                return True, f"Autostart criado em {desktop_file}"
            else:
                if desktop_file.exists():
                    desktop_file.unlink()
                return True, "Autostart Linux removido."
        except OSError as exc:
            return False, str(exc)

    return False, "Sistema operacional não suportado para autostart automático."


def create_desktop_shortcut() -> tuple[bool, str]:
    """Create a silent Desktop shortcut with the official Penosa icon."""
    if is_windows():
        if is_frozen():
            target = Path(sys.executable)
            args = ""
            workdir = target.parent
        else:
            target = _windows_pythonw_path()
            args = "-m penoisa"
            workdir = _project_root()
        ico = _icon_path()
        ps_script = (
            "$ws = New-Object -ComObject WScript.Shell; "
            "$desk = [Environment]::GetFolderPath('Desktop'); "
            "$sc = $ws.CreateShortcut((Join-Path $desk 'PENOISA.lnk')); "
            f"$sc.TargetPath = '{str(target)}'; "
            f"$sc.Arguments = '{args}'; "
            f"$sc.WorkingDirectory = '{str(workdir)}'; "
            "$sc.Description = 'PENOISA - Personal Noise Filtering & Audio Improvement'; "
            + (f"$sc.IconLocation = '{str(ico)}'; " if ico.exists() else "")
            + "$sc.Save(); Write-Output $sc.FullName"
        )
        try:
            out = subprocess.check_output(
                ["powershell", "-NoProfile", "-Command", ps_script],
                text=True,
                stderr=subprocess.STDOUT,
                timeout=8.0,
            ).strip()
            return True, f"Atalho criado com ícone da Penosa em:\n{out}"
        except Exception as exc:
            return False, f"Não foi possível criar atalho: {exc}"

    if is_linux():
        apps_dir = Path.home() / ".local" / "share" / "applications"
        desktop_file = apps_dir / "penoisa.desktop"
        try:
            apps_dir.mkdir(parents=True, exist_ok=True)
            icon = Path(__file__).resolve().parent / "assets" / "app_icon.png"
            desktop_file.write_text(
                "[Desktop Entry]\n"
                "Type=Application\n"
                "Name=PENOISA\n"
                "Comment=Personal Noise Filtering & Audio Improvement\n"
                f"Exec={sys.executable} -m penoisa\n"
                f"Icon={icon}\n"
                "Terminal=false\n"
                "Categories=AudioVideo;Audio;\n",
                encoding="utf-8",
            )
            return True, f"Atalho criado em {desktop_file}"
        except OSError as exc:
            return False, str(exc)

    return False, "Sistema operacional não suportado."
