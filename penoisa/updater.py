"""Automatic version checker and self-updater via GitHub Releases (stdlib only)."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import urllib.error
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from penoisa import __version__
from penoisa.paths import is_frozen
from penoisa.platform_info import is_windows

GITHUB_REPO = "vieiramesquita/PENOISA"
GITHUB_LATEST_RELEASE_API = f"https://api.github.com/repos/{GITHUB_REPO}/releases/latest"
GITHUB_RELEASES_URL = f"https://github.com/{GITHUB_REPO}/releases/latest"


@dataclass
class UpdateInfo:
    """Result of checking GitHub Releases for a newer version of PENOISA."""

    current_version: str = __version__
    latest_version: str = __version__
    update_available: bool = False
    release_url: str = GITHUB_RELEASES_URL
    release_notes: str = ""
    asset_name: str = ""
    asset_url: str = ""
    asset_size_bytes: int = 0
    install_mode: str = "source"  # "onedir" | "portable" | "source"
    error: str = ""


def parse_version(version_str: str) -> tuple[int, ...]:
    """Parse a semantic version string like 'v0.9.1.1' or '0.10.0' into a comparable int tuple."""
    cleaned = (version_str or "").strip().lstrip("vV")
    nums = [int(p) for p in re.findall(r"\d+", cleaned)]
    return tuple(nums) if nums else (0,)


def is_newer_version(latest: str, current: str = __version__) -> bool:
    """Return True strictly when `latest` > `current` (handles 3-part and 4-part versions)."""
    a = list(parse_version(latest))
    b = list(parse_version(current))
    max_len = max(len(a), len(b))
    a.extend([0] * (max_len - len(a)))
    b.extend([0] * (max_len - len(b)))
    return tuple(a) > tuple(b)


def detect_install_mode() -> str:
    """Detect whether PENOISA is running as a PyInstaller onedir folder, single-file portable EXE, or source."""
    if not is_frozen():
        return "source"
    exe_dir = Path(sys.executable).resolve().parent
    if (exe_dir / "_internal").is_dir():
        return "onedir"
    return "portable"


def select_release_asset(assets: list[dict], install_mode: str) -> tuple[str, str, int]:
    """Pick the matching downloadable Windows binary for the active install mode."""
    if not assets or not is_windows():
        return "", "", 0

    want_zip = install_mode == "onedir"
    want_portable = install_mode == "portable"

    for asset in assets:
        name = str(asset.get("name") or "")
        url = str(asset.get("browser_download_url") or "")
        size = int(asset.get("size") or 0)
        low = name.lower()
        if want_zip and low.endswith(".zip") and "windows" in low:
            return name, url, size
        if want_portable and low.endswith(".exe") and "portable" in low:
            return name, url, size

    # Fallback: pick any Windows zip or portable exe if exact mode didn't match
    for asset in assets:
        name = str(asset.get("name") or "")
        url = str(asset.get("browser_download_url") or "")
        size = int(asset.get("size") or 0)
        low = name.lower()
        if low.endswith(".zip") or low.endswith(".exe"):
            return name, url, size

    return "", "", 0


def parse_github_release_payload(
    payload: dict,
    current_version: str = __version__,
    install_mode: str | None = None,
) -> UpdateInfo:
    """Convert a GitHub `/releases/latest` JSON payload into an `UpdateInfo`."""
    mode = install_mode or detect_install_mode()
    tag_name = str(payload.get("tag_name") or "").strip()
    latest_ver = tag_name.lstrip("vV") or current_version
    release_url = str(payload.get("html_url") or GITHUB_RELEASES_URL)
    notes = str(payload.get("body") or "").strip()
    assets = payload.get("assets") if isinstance(payload.get("assets"), list) else []

    asset_name, asset_url, asset_size = select_release_asset(assets, mode)
    return UpdateInfo(
        current_version=current_version,
        latest_version=latest_ver,
        update_available=is_newer_version(latest_ver, current_version),
        release_url=release_url,
        release_notes=notes,
        asset_name=asset_name,
        asset_url=asset_url,
        asset_size_bytes=asset_size,
        install_mode=mode,
        error="",
    )


def check_for_updates(
    current_version: str = __version__,
    timeout: float = 6.0,
    install_mode: str | None = None,
) -> UpdateInfo:
    """Query GitHub Releases API for the latest PENOISA release."""
    mode = install_mode or detect_install_mode()
    req = urllib.request.Request(
        GITHUB_LATEST_RELEASE_API,
        headers={
            "Accept": "application/vnd.github+json",
            "User-Agent": f"PENOISA/{current_version}",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
        payload = json.loads(raw)
        if not isinstance(payload, dict) or not payload.get("tag_name"):
            raise ValueError("Invalid GitHub Releases response.")
        return parse_github_release_payload(payload, current_version=current_version, install_mode=mode)
    except urllib.error.HTTPError as exc:
        err = f"HTTP {exc.code}: {exc.reason}"
    except urllib.error.URLError as exc:
        err = str(exc.reason or exc)
    except Exception as exc:
        err = str(exc)
    return UpdateInfo(
        current_version=current_version,
        latest_version=current_version,
        update_available=False,
        release_url=GITHUB_RELEASES_URL,
        install_mode=mode,
        error=err,
    )


def download_update_asset(
    info: UpdateInfo,
    on_progress: Callable[[int, int], None] | None = None,
    cancel_event: threading.Event | None = None,
    timeout: float = 25.0,
) -> Path:
    """Download the release asset to a dedicated temp folder with streaming progress and integrity check."""
    if not info.asset_url or not info.asset_name:
        raise RuntimeError("No downloadable binary found for this platform/release.")

    stage_dir = Path(tempfile.gettempdir()) / f"penoisa_update_{info.latest_version}"
    if stage_dir.exists():
        shutil.rmtree(stage_dir, ignore_errors=True)
    stage_dir.mkdir(parents=True, exist_ok=True)
    dest_path = stage_dir / info.asset_name

    req = urllib.request.Request(
        info.asset_url,
        headers={"User-Agent": f"PENOISA/{info.current_version}"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        total = int(resp.headers.get("Content-Length") or info.asset_size_bytes or 0)
        downloaded = 0
        with dest_path.open("wb") as fh:
            while True:
                if cancel_event is not None and cancel_event.is_set():
                    raise InterruptedError("Download cancelled by user.")
                chunk = resp.read(65536)
                if not chunk:
                    break
                fh.write(chunk)
                downloaded += len(chunk)
                if on_progress is not None:
                    on_progress(downloaded, total)

    if not dest_path.exists() or dest_path.stat().st_size < 1024 * 1024:
        raise RuntimeError("Downloaded update file is incomplete or corrupted.")

    # Verify binary magic header ('PK' for zip, 'MZ' for Windows PE executable)
    with dest_path.open("rb") as fh:
        magic = fh.read(2)
    if dest_path.suffix.lower() == ".zip" and magic != b"PK":
        raise RuntimeError("Downloaded ZIP archive has an invalid header.")
    if dest_path.suffix.lower() == ".exe" and magic != b"MZ":
        raise RuntimeError("Downloaded EXE file has an invalid header.")

    return dest_path


def _spawn_detached_batch(script_path: Path) -> None:
    creation_flags = 0
    if is_windows():
        creation_flags = (
            getattr(subprocess, "DETACHED_PROCESS", 0x00000008)
            | getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
        )
    subprocess.Popen(
        ["cmd.exe", "/c", str(script_path)],
        creationflags=creation_flags,
        close_fds=True,
    )


def apply_downloaded_update(info: UpdateInfo, downloaded_path: Path) -> tuple[bool, str]:
    """Stage and launch a detached self-updater script for frozen Windows builds.

    Caller should immediately exit PENOISA when this returns `(True, ...)`.
    """
    if not is_windows() or not is_frozen():
        return False, "Self-replacement is only supported on compiled Windows executables."

    pid = os.getpid()
    current_exe = Path(sys.executable).resolve()
    install_dir = current_exe.parent
    stage_dir = downloaded_path.parent
    bat_path = Path(tempfile.gettempdir()) / f"penoisa_apply_{info.latest_version}.bat"

    if info.install_mode == "onedir" and downloaded_path.suffix.lower() == ".zip":
        extract_dir = stage_dir / "extracted"
        with zipfile.ZipFile(downloaded_path, "r") as zf:
            zf.extractall(extract_dir)

        # Locate folder containing PENOISA.exe inside extracted archive
        candidates = list(extract_dir.rglob("PENOISA.exe"))
        if not candidates:
            return False, "Extracted update archive does not contain PENOISA.exe."
        new_root = candidates[0].parent

        bat = f"""@echo off
setlocal
set "PID={pid}"
set "SRC={new_root}"
set "DST={install_dir}"
set "STAGE={stage_dir}"
set "COUNT=0"

:waitloop
tasklist /FI "PID eq %PID%" 2>NUL | findstr /C:"%PID%" >NUL
if %ERRORLEVEL%==0 (
    set /a COUNT+=1
    if %COUNT% LSS 40 (
        timeout /t 1 /nobreak >NUL
        goto waitloop
    )
)

robocopy "%SRC%" "%DST%" /MIR /R:5 /W:1 >NUL
start "" "%DST%\\PENOISA.exe"
rmdir /s /q "%STAGE%" >NUL 2>&1
del "%~f0" >NUL 2>&1
"""
        bat_path.write_text(bat, encoding="utf-8")
        _spawn_detached_batch(bat_path)
        return True, str(install_dir / "PENOISA.exe")

    if downloaded_path.suffix.lower() == ".exe":
        # If the user kept the versioned filename (e.g. PENOISA-v0.9.2-Portable.exe), place the new
        # versioned file next to it and remove the old one; otherwise replace in-place.
        if re.search(r"v\d+\.\d+", current_exe.name, re.IGNORECASE):
            target_exe = install_dir / info.asset_name
            remove_old_cmd = (
                f'if /I not "%OLD_EXE%"=="%NEW_EXE%" del /f /q "%OLD_EXE%" >NUL 2>&1'
            )
        else:
            target_exe = current_exe
            remove_old_cmd = ""

        bat = f"""@echo off
setlocal
set "PID={pid}"
set "DL={downloaded_path}"
set "OLD_EXE={current_exe}"
set "NEW_EXE={target_exe}"
set "STAGE={stage_dir}"
set "COUNT=0"

:waitloop
tasklist /FI "PID eq %PID%" 2>NUL | findstr /C:"%PID%" >NUL
if %ERRORLEVEL%==0 (
    set /a COUNT+=1
    if %COUNT% LSS 40 (
        timeout /t 1 /nobreak >NUL
        goto waitloop
    )
)

move /Y "%DL%" "%NEW_EXE%" >NUL
{remove_old_cmd}
start "" "%NEW_EXE%"
rmdir /s /q "%STAGE%" >NUL 2>&1
del "%~f0" >NUL 2>&1
"""
        bat_path.write_text(bat, encoding="utf-8")
        _spawn_detached_batch(bat_path)
        return True, str(target_exe)

    return False, f"Unsupported update package: {downloaded_path.name}"


def update_source_checkout() -> tuple[bool, str]:
    """Fast-forward a clean developer Git checkout (`git pull --ff-only origin main`)."""
    root = Path(__file__).resolve().parent.parent
    if not (root / ".git").exists():
        return False, "Not a Git checkout; please download the latest release from GitHub."

    git_exe = shutil.which("git")
    if not git_exe:
        return False, "Git is not installed on PATH."

    st = subprocess.run(
        [git_exe, "status", "--porcelain"],
        cwd=str(root),
        capture_output=True,
        text=True,
        timeout=10,
    )
    if st.returncode != 0:
        return False, st.stderr.strip() or "Unable to inspect Git repository status."
    if st.stdout.strip():
        return False, "Local uncommitted changes detected — run 'git pull' manually after saving your work."

    res = subprocess.run(
        [git_exe, "pull", "--ff-only", "origin", "main"],
        cwd=str(root),
        capture_output=True,
        text=True,
        timeout=30,
    )
    if res.returncode != 0:
        return False, res.stderr.strip() or res.stdout.strip() or "git pull failed."
    return True, (res.stdout.strip() or "Updated to latest main branch.")
