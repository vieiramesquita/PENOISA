"""Cross-platform audio device discovery (Windows WASAPI, Linux PipeWire/PulseAudio/ALSA, WSL2)."""

from __future__ import annotations

from dataclasses import dataclass

from penoisa.platform_info import is_linux, is_windows

try:
    import sounddevice as sd
    PORTAUDIO_AVAILABLE = True
    PORTAUDIO_ERROR = ""
except Exception as _exc:
    sd = None  # type: ignore[assignment]
    PORTAUDIO_AVAILABLE = False
    PORTAUDIO_ERROR = str(_exc)


@dataclass(frozen=True)
class AudioDeviceInfo:
    index: int
    name: str
    hostapi_name: str
    max_input_channels: int
    max_output_channels: int
    default_samplerate: int
    is_virtual: bool

    @property
    def is_input(self) -> bool:
        return self.max_input_channels > 0

    @property
    def is_output(self) -> bool:
        return self.max_output_channels > 0


VIRTUAL_KEYWORDS = (
    "vb-audio",
    "cable input",
    "cable output",
    "voicemeeter",
    "nvidia broadcast",
    "steam streaming",
    "virtual",
    "penoisa",
    "null sink",
    "easyeffects",
    ".monitor",
)


def _is_virtual_name(name: str) -> bool:
    low = name.lower()
    return any(kw in low for kw in VIRTUAL_KEYWORDS)


def _preferred_hostapi_index() -> int | None:
    if not PORTAUDIO_AVAILABLE or sd is None:
        return None
    hostapis = sd.query_hostapis()
    if is_windows():
        for i, api in enumerate(hostapis):
            if "wasapi" in api["name"].lower():
                return i
    elif is_linux():
        # On Linux/WSL2, PortAudio exposes PipeWire/PulseAudio endpoints ('pipewire', 'pulse', 'default')
        # through the ALSA host API, or via JACK if explicitly running JACK.
        for preferred in ("alsa", "jack"):
            for i, api in enumerate(hostapis):
                if preferred in api["name"].lower():
                    return i
    return None


def list_devices(wasapi_only: bool = True) -> list[AudioDeviceInfo]:
    """Enumerate audio devices, preferring WASAPI on Windows and ALSA/PipeWire/Pulse on Linux/WSL."""
    if not PORTAUDIO_AVAILABLE or sd is None:
        return []
    hostapis = sd.query_hostapis()
    pref_idx = _preferred_hostapi_index() if wasapi_only else None
    devices: list[AudioDeviceInfo] = []

    for idx, dev in enumerate(sd.query_devices()):
        if pref_idx is not None and dev["hostapi"] != pref_idx:
            continue
        api_name = hostapis[dev["hostapi"]]["name"]
        devices.append(
            AudioDeviceInfo(
                index=idx,
                name=dev["name"],
                hostapi_name=api_name,
                max_input_channels=int(dev["max_input_channels"]),
                max_output_channels=int(dev["max_output_channels"]),
                default_samplerate=int(round(dev["default_samplerate"])),
                is_virtual=_is_virtual_name(dev["name"]),
            )
        )
    return devices


def list_input_devices(wasapi_only: bool = True) -> list[AudioDeviceInfo]:
    inputs = [d for d in list_devices(wasapi_only=wasapi_only) if d.is_input]
    inputs.sort(
        key=lambda d: (
            d.is_virtual,
            "fifine" not in d.name.lower(),
            "pipewire" not in d.name.lower() and "pulse" not in d.name.lower(),
            d.name.lower(),
        )
    )
    return inputs


def list_output_devices(wasapi_only: bool = True) -> list[AudioDeviceInfo]:
    outputs = [d for d in list_devices(wasapi_only=wasapi_only) if d.is_output]
    outputs.sort(
        key=lambda d: (
            "penoisa_mic" not in d.name.lower(),
            "cable input" not in d.name.lower(),
            not d.is_virtual,
            "pipewire" not in d.name.lower() and "pulse" not in d.name.lower(),
            d.name.lower(),
        )
    )
    return outputs


def list_monitor_devices(wasapi_only: bool = True) -> list[AudioDeviceInfo]:
    outputs = [d for d in list_devices(wasapi_only=wasapi_only) if d.is_output]
    outputs.sort(
        key=lambda d: (
            d.is_virtual,
            not any(k in d.name.lower() for k in ("alto-falantes", "speakers", "headphone", "fone", "analog", "default", "pipewire", "pulse")),
            d.name.lower(),
        )
    )
    return outputs


def pick_default_input(devices: list[AudioDeviceInfo]) -> AudioDeviceInfo | None:
    if not devices:
        return None
    for d in devices:
        if "fifine" in d.name.lower():
            return d
    if is_linux():
        for kw in ("pipewire", "pulse", "default"):
            for d in devices:
                if d.name.lower() == kw:
                    return d
    for d in devices:
        if not d.is_virtual:
            return d
    return devices[0]


def pick_default_virtual_output(devices: list[AudioDeviceInfo]) -> AudioDeviceInfo | None:
    if not devices:
        return None
    for kw in ("penoisa_mic", "cable input", "vb-audio"):
        for d in devices:
            if kw in d.name.lower():
                return d
    if is_linux():
        for kw in ("pipewire", "pulse", "default"):
            for d in devices:
                if d.name.lower() == kw:
                    return d
    for d in devices:
        if d.is_virtual and "nvidia" not in d.name.lower():
            return d
    return devices[0]


def pick_default_monitor_output(devices: list[AudioDeviceInfo]) -> AudioDeviceInfo | None:
    if not devices:
        return None
    if is_linux():
        for kw in ("pipewire", "pulse", "default"):
            for d in devices:
                if d.name.lower() == kw:
                    return d
    for d in devices:
        low = d.name.lower()
        if not d.is_virtual and any(k in low for k in ("alto-falantes", "speakers", "headphone", "fone", "analog")):
            return d
    for d in devices:
        if not d.is_virtual:
            return d
    return devices[0]


def find_device_by_name(devices: list[AudioDeviceInfo], name: str) -> AudioDeviceInfo | None:
    if not name:
        return None
    for d in devices:
        if d.name == name:
            return d
    low = name.lower()
    for d in devices:
        if low in d.name.lower():
            return d
    return None
