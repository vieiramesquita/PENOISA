"""Native global keyboard hotkeys (Win32 RegisterHotKey via Qt event filter — zero keylogger overhead)."""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
from typing import Callable

from PySide6.QtCore import QAbstractNativeEventFilter

from penoisa.platform_info import is_windows

WM_HOTKEY = 0x0312
MOD_ALT = 0x0001
MOD_CONTROL = 0x0002
MOD_NOREPEAT = 0x4000


@dataclass(frozen=True)
class HotkeyBinding:
    hotkey_id: int
    label: str
    action: str
    vk_code: int
    modifiers: int = MOD_CONTROL | MOD_ALT | MOD_NOREPEAT


DEFAULT_HOTKEYS: tuple[HotkeyBinding, ...] = (
    HotkeyBinding(101, "Ctrl + Alt + 1", "preset:Studio Cristalino", ord("1")),
    HotkeyBinding(102, "Ctrl + Alt + 2", "preset:Rádio / Walkie-Talkie", ord("2")),
    HotkeyBinding(103, "Ctrl + Alt + 3", "preset:Robô / Androide", ord("3")),
    HotkeyBinding(104, "Ctrl + Alt + 4", "preset:Ciborgue Grave", ord("4")),
    HotkeyBinding(105, "Ctrl + Alt + 5", "preset:Anime Kawaii", ord("5")),
    HotkeyBinding(106, "Ctrl + Alt + 6", "preset:Demônio / Boss", ord("6")),
    HotkeyBinding(107, "Ctrl + Alt + 7", "preset:Astronauta / Apollo", ord("7")),
    HotkeyBinding(108, "Ctrl + Alt + 8", "preset:Caverna / Eco Épico", ord("8")),
    HotkeyBinding(109, "Ctrl + Alt + B", "toggle:bypass", ord("B")),
    HotkeyBinding(110, "Ctrl + Alt + M", "toggle:mute", ord("M")),
)


class _MSG(ctypes.Structure):
    _fields_ = [
        ("hwnd", ctypes.c_void_p),
        ("message", ctypes.c_uint),
        ("wParam", ctypes.c_size_t),
        ("lParam", ctypes.c_ssize_t),
        ("time", ctypes.c_uint),
        ("pt_x", ctypes.c_long),
        ("pt_y", ctypes.c_long),
    ]


class GlobalHotkeyManager(QAbstractNativeEventFilter):
    """Registers OS-level non-intrusive global hotkeys on Windows (graceful no-op on other OSes)."""

    def __init__(self, on_action: Callable[[str], None]) -> None:
        super().__init__()
        self._on_action = on_action
        self._id_to_action: dict[int, str] = {}
        self._registered_ids: list[int] = []
        self._hwnd: int = 0
        self._installed = False

    @property
    def active_count(self) -> int:
        return len(self._registered_ids)

    def register_all(self, app, hwnd: int, enabled: bool = True) -> int:
        self.unregister_all(app)
        if not enabled or not is_windows() or not hwnd:
            return 0

        self._hwnd = int(hwnd)
        user32 = ctypes.windll.user32
        for hk in DEFAULT_HOTKEYS:
            ok = user32.RegisterHotKey(
                ctypes.c_void_p(self._hwnd),
                hk.hotkey_id,
                hk.modifiers,
                hk.vk_code,
            )
            if ok:
                self._registered_ids.append(hk.hotkey_id)
                self._id_to_action[hk.hotkey_id] = hk.action

        if self._registered_ids and not self._installed:
            app.installNativeEventFilter(self)
            self._installed = True
        return len(self._registered_ids)

    def unregister_all(self, app=None) -> None:
        if is_windows() and self._hwnd and self._registered_ids:
            user32 = ctypes.windll.user32
            for hk_id in self._registered_ids:
                try:
                    user32.UnregisterHotKey(ctypes.c_void_p(self._hwnd), hk_id)
                except Exception:
                    pass
        self._registered_ids.clear()
        self._id_to_action.clear()
        if app is not None and self._installed:
            try:
                app.removeNativeEventFilter(self)
            except Exception:
                pass
            self._installed = False

    def nativeEventFilter(self, event_type, message):
        if not is_windows():
            return False, 0
        try:
            et = bytes(event_type).decode("ascii", errors="ignore")
        except Exception:
            return False, 0
        if et in ("windows_generic_MSG", "windows_dispatcher_MSG"):
            try:
                msg = _MSG.from_address(int(message))
                if msg.message == WM_HOTKEY:
                    action = self._id_to_action.get(int(msg.wParam))
                    if action:
                        self._on_action(action)
                        return True, 0
            except Exception:
                pass
        return False, 0
