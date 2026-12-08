"""On-demand virtual microphone and output sink creation for Linux (PipeWire / PulseAudio / WSLg)."""

from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass, field


MIC_SINK_NAME = "penoisa_mic_sink"
MIC_SOURCE_NAME = "penoisa_mic_virtual"
MUSIC_SINK_NAME = "penoisa_music_sink"


@dataclass
class LinuxVirtualStatus:
    pactl_available: bool = False
    server_name: str = ""
    mic_sink_exists: bool = False
    mic_source_exists: bool = False
    music_sink_exists: bool = False
    error: str = ""
    created_modules: list[int] = field(default_factory=list)

    @property
    def mic_ready(self) -> bool:
        return self.mic_sink_exists and self.mic_source_exists


def _run_pactl(*args: str, timeout: float = 3.0) -> tuple[int, str, str]:
    if shutil.which("pactl") is None:
        return 127, "", "pactl não encontrado (instale pulseaudio-utils)"
    try:
        proc = subprocess.run(
            ["pactl", *args],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        return proc.returncode, proc.stdout.strip(), proc.stderr.strip()
    except Exception as exc:
        return 1, "", str(exc)


def get_linux_virtual_status() -> LinuxVirtualStatus:
    """Query PipeWire / PulseAudio for existing PENOISA virtual devices."""
    status = LinuxVirtualStatus(pactl_available=shutil.which("pactl") is not None)
    if not status.pactl_available:
        status.error = "pactl não instalado"
        return status

    rc, info_out, info_err = _run_pactl("info")
    if rc != 0:
        status.error = info_err or "Servidor PipeWire/PulseAudio indisponível"
        return status

    for line in info_out.splitlines():
        if line.lower().startswith("server name:"):
            status.server_name = line.split(":", 1)[1].strip()
            break

    rc_s, sinks_out, _ = _run_pactl("list", "short", "sinks")
    if rc_s == 0:
        sink_names = {line.split("\t")[1] for line in sinks_out.splitlines() if "\t" in line}
        status.mic_sink_exists = MIC_SINK_NAME in sink_names
        status.music_sink_exists = MUSIC_SINK_NAME in sink_names

    rc_src, sources_out, _ = _run_pactl("list", "short", "sources")
    if rc_src == 0:
        src_names = {line.split("\t")[1] for line in sources_out.splitlines() if "\t" in line}
        status.mic_source_exists = MIC_SOURCE_NAME in src_names

    return status


def setup_linux_virtual_devices(sample_rate: int = 48000, create_music_sink: bool = True) -> LinuxVirtualStatus:
    """Idempotently create PENOISA virtual microphone and music enhancer sink in PipeWire/PulseAudio."""
    status = get_linux_virtual_status()
    if not status.pactl_available or status.error:
        return status

    # 1. Virtual Mic Sink (PENOISA writes processed mic audio here)
    if not status.mic_sink_exists:
        rc, out, err = _run_pactl(
            "load-module",
            "module-null-sink",
            f"sink_name={MIC_SINK_NAME}",
            f"rate={sample_rate}",
            "channels=2",
            "sink_properties=device.description=PENOISA_Mic_Bus",
        )
        if rc == 0 and out.isdigit():
            status.created_modules.append(int(out))
            status.mic_sink_exists = True
        elif err:
            status.error = f"Falha ao criar {MIC_SINK_NAME}: {err}"
            return status

    # 2. Virtual Mic Source (Discord / OBS / Meet see 'PENOISA_Virtual_Mic' as a standard microphone!)
    if not status.mic_source_exists:
        rc, out, err = _run_pactl(
            "load-module",
            "module-remap-source",
            f"master={MIC_SINK_NAME}.monitor",
            f"source_name={MIC_SOURCE_NAME}",
            f"rate={sample_rate}",
            "channels=1",
            "source_properties=device.description=PENOISA_Virtual_Mic",
        )
        if rc == 0 and out.isdigit():
            status.created_modules.append(int(out))
            status.mic_source_exists = True
        elif err:
            status.error = f"Falha ao criar {MIC_SOURCE_NAME}: {err}"
            return status

    # 3. Optional Virtual Music Sink (Spotify / Browser / Games -> PENOISA OutputPipeline -> Headphones)
    if create_music_sink and not status.music_sink_exists:
        rc, out, err = _run_pactl(
            "load-module",
            "module-null-sink",
            f"sink_name={MUSIC_SINK_NAME}",
            f"rate={sample_rate}",
            "channels=2",
            "sink_properties=device.description=PENOISA_Music_Enhancer",
        )
        if rc == 0 and out.isdigit():
            status.created_modules.append(int(out))
            status.music_sink_exists = True
        elif err:
            status.error = f"Falha ao criar {MUSIC_SINK_NAME}: {err}"

    return status


def teardown_linux_virtual_devices() -> int:
    """Unload all PENOISA virtual modules from PipeWire/PulseAudio. Returns count unloaded."""
    rc, out, _ = _run_pactl("list", "short", "modules")
    if rc != 0:
        return 0
    unloaded = 0
    for line in out.splitlines():
        if any(tok in line for tok in (MIC_SINK_NAME, MIC_SOURCE_NAME, MUSIC_SINK_NAME)):
            parts = line.split("\t")
            if parts and parts[0].isdigit():
                u_rc, _, _ = _run_pactl("unload-module", parts[0])
                if u_rc == 0:
                    unloaded += 1
    return unloaded
