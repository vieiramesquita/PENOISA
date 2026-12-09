"""Interactive live-reactive mascot stage widget for PENOISA."""

from __future__ import annotations

import math
import random
from pathlib import Path

from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import (
    QColor,
    QFont,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QRadialGradient,
)
from PySide6.QtWidgets import QLabel, QVBoxLayout, QWidget


from penoisa.i18n import boop_quips, t
from penoisa.paths import get_assets_dir

ASSETS_DIR = get_assets_dir()

MODE_THEMES: dict[str, dict[str, str]] = {
    "studio": {
        "file": "mascot_studio.png",
        "accent": "#00d4ff",
        "glow": "#0ea5e9",
        "badge": "✨ PENOSA STUDIO",
    },
    "podcast": {
        "file": "mascot_podcast.png",
        "accent": "#fbbf24",
        "glow": "#f59e0b",
        "badge": "🎙 PENOSA PODCAST",
    },
    "eco": {
        "file": "mascot_eco.png",
        "accent": "#34d399",
        "glow": "#10b981",
        "badge": "⚡ PENOSA ECO",
    },
    "radio": {
        "file": "mascot_radio.png",
        "accent": "#f59e0b",
        "glow": "#fbbf24",
        "badge": "📻 PENOSA RÁDIO",
    },
    "robot": {
        "file": "mascot_robot.png",
        "accent": "#60a5fa",
        "glow": "#3b82f6",
        "badge": "🤖 PENOSA ANDROIDE",
    },
    "cyborg": {
        "file": "mascot_cyborg.png",
        "accent": "#d946ef",
        "glow": "#f43f5e",
        "badge": "👾 CYBER-PENOSA",
    },
    "megaphone": {
        "file": "mascot_megaphone.png",
        "accent": "#f97316",
        "glow": "#ea580c",
        "badge": "📢 PENOSA MEGAFONE",
    },
    "anime": {
        "file": "mascot_anime.png",
        "accent": "#f472b6",
        "glow": "#ec4899",
        "badge": "🌸 PENOSA KAWAII",
    },
    "demon": {
        "file": "mascot_demon.png",
        "accent": "#ef4444",
        "glow": "#f97316",
        "badge": "😈 PENOSA BOSS",
    },
    "space": {
        "file": "mascot_space.png",
        "accent": "#38bdf8",
        "glow": "#818cf8",
        "badge": "🚀 PENOSA APOLLO",
    },
    "cave": {
        "file": "mascot_cave.png",
        "accent": "#2dd4bf",
        "glow": "#14b8a6",
        "badge": "🎤 PENOSA CAVERNA",
    },
    "bypass": {
        "file": "mascot_bypass.png",
        "accent": "#94a3b8",
        "glow": "#64748b",
        "badge": "🔌 RAW (BYPASS)",
    },
    "mute": {
        "file": "mascot_mute.png",
        "accent": "#ef4444",
        "glow": "#b91c1c",
        "badge": "🔇 MIC MUTADO",
    },
    "edm": {
        "file": "mascot_edm.png",
        "accent": "#22c55e",
        "glow": "#00d4ff",
        "badge": "🔊 DJ PENOSA BASS",
    },
}

BOOP_QUIPS = [
    "🐔 Cóóó-48kHz! Penas alinhadas!",
    "🎧 A Penosa mais silenciosa do Brasil!",
    "⚡ Zero VRAM, 100% pena e potência!",
    "🎙 Pó-pó-pó... áudio cristalino!",
    "🛡 Nenhum eco escapa do meu bico!",
    "🔊 Solta o grave no poleiro!",
]


class _MascotCanvas(QWidget):
    """Paints the mascot portrait with voice-reactive neon halo, breathing bounce, and circular clip."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(186, 186)
        self.setMaximumSize(210, 210)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self._pixmaps: dict[str, QPixmap] = {}
        for key, spec in MODE_THEMES.items():
            p = ASSETS_DIR / spec["file"]
            if p.exists():
                self._pixmaps[key] = QPixmap(str(p))

        self._mode = "studio"
        self._energy = 0.0  # 0.0 .. 1.0 smoothed vocal/music energy
        self._tick = 0.0
        self._boop_vel = 0.0
        self._running = False
        self._on_boop = None

    def set_boop_callback(self, cb) -> None:
        self._on_boop = cb

    def set_state(self, mode: str, energy: float, running: bool) -> None:
        self._mode = mode if mode in MODE_THEMES else "studio"
        self._running = running
        # Smooth attack/release for snappy neon pulse
        alpha = 0.45 if energy > self._energy else 0.18
        self._energy = self._energy + alpha * (max(0.0, min(1.0, energy)) - self._energy)
        self._tick += 0.11
        if self._boop_vel > 0.01:
            self._boop_vel *= 0.84
        else:
            self._boop_vel = 0.0
        self.update()

    def mousePressEvent(self, event) -> None:
        self._boop_vel = 1.0
        if self._on_boop is not None:
            self._on_boop()
        self.update()
        super().mousePressEvent(event)

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)

        w, h = self.width(), self.height()
        cx, cy = w * 0.5, h * 0.5
        base_r = min(w, h) * 0.41

        theme = MODE_THEMES.get(self._mode, MODE_THEMES["studio"])
        accent = QColor(theme["accent"])
        glow = QColor(theme["glow"])

        # Voice-reactive halo pulse + subtle idle breathing + click boop
        breath = math.sin(self._tick) * 2.2
        bounce = self._energy * 6.5 + self._boop_vel * 8.0
        halo_r = base_r + 10.0 + self._energy * 14.0 + self._boop_vel * 10.0

        # 1. Outer reactive radial glow
        grad = QRadialGradient(cx, cy, halo_r + 8.0)
        glow_alpha = int(55 + (125 if self._running else 25) * (0.35 + self._energy * 0.65))
        g1 = QColor(glow)
        g1.setAlpha(min(glow_alpha, 210))
        g2 = QColor(accent)
        g2.setAlpha(0)
        grad.setColorAt(0.45, g1)
        grad.setColorAt(1.0, g2)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(grad)
        p.drawEllipse(QRectF(cx - halo_r, cy - halo_r, halo_r * 2, halo_r * 2))

        # 2. Outer reactive sound-ring ticks when running
        if self._running:
            ring_r = base_r + 5.5 + self._energy * 5.0
            ring_col = QColor(accent)
            ring_col.setAlpha(int(110 + 130 * self._energy))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.setPen(QPen(ring_col, 2.2))
            p.drawEllipse(QRectF(cx - ring_r, cy - ring_r, ring_r * 2, ring_r * 2))

        # 3. Circular portrait frame with smooth mascot bounce
        draw_cy = cy - bounce * 0.45 + breath * 0.45
        scale = 1.0 + self._energy * 0.035 + self._boop_vel * 0.06
        r = base_r * scale
        rect = QRectF(cx - r, draw_cy - r, r * 2, r * 2)

        clip = QPainterPath()
        clip.addEllipse(rect)
        p.save()
        p.setClipPath(clip)

        pm = self._pixmaps.get(self._mode) or self._pixmaps.get("studio")
        if pm is not None and not pm.isNull():
            p.drawPixmap(rect.toRect(), pm)
        else:
            p.fillRect(rect, QColor("#161b22"))
        p.restore()

        # 4. Crisp brushed-chrome bezel + glowing neon rim (WMP 2000s porthole aesthetic)
        chrome_pen = QPen(QColor("#5b718f"), 4.2)
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(chrome_pen)
        p.drawEllipse(rect.adjusted(-1.5, -1.5, 1.5, 1.5))

        border_col = QColor(accent if self._running else "#4b5c73")
        p.setPen(QPen(border_col, 2.2))
        p.drawEllipse(rect)

        p.end()


class MascotStageWidget(QWidget):
    """Complete mascot card: animated portrait, mode pill badge, and reactive speech bubble."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFixedWidth(226)
        self._mode = "studio"
        self._boop_ticks = 0
        self._boop_text = ""

        lay = QVBoxLayout(self)
        lay.setContentsMargins(10, 10, 10, 10)
        lay.setSpacing(6)
        lay.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignHCenter)

        self.badge = QLabel("PENOSA STUDIO")
        self.badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.badge.setStyleSheet(
            "background-color: #0a2e38; border: 1px solid #00d4ff; border-radius: 10px;"
            "padding: 3px 10px; font-size: 10px; font-weight: 800; color: #00d4ff; letter-spacing: 0.9px;"
        )

        self.canvas = _MascotCanvas()
        self.canvas.set_boop_callback(self._trigger_boop)

        self.bubble = QLabel("🐔 No poleiro — aperte Iniciar!")
        self.bubble.setWordWrap(True)
        self.bubble.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.bubble.setMinimumHeight(40)
        self.bubble.setStyleSheet(
            "background-color: #061015; border-top: 1px solid #03070a; border-bottom: 1px solid #2c4154;"
            "border-left: 1px solid #0c1821; border-right: 1px solid #243546; border-radius: 6px;"
            "padding: 6px 8px; font-family: 'Cascadia Code', Consolas, monospace; font-size: 10.5px; color: #5ef5b8;"
        )

        self.lbl_hint = QLabel(t("boop_hint"))
        self.lbl_hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_hint.setStyleSheet("color: #6e7681; font-size: 10px;")

        lay.addWidget(self.badge, alignment=Qt.AlignmentFlag.AlignHCenter)
        lay.addWidget(self.canvas, alignment=Qt.AlignmentFlag.AlignHCenter)
        lay.addWidget(self.bubble)
        lay.addWidget(self.lbl_hint)

    def retranslate(self) -> None:
        self.lbl_hint.setText(t("boop_hint"))

    def _trigger_boop(self) -> None:
        self._boop_text = random.choice(boop_quips())
        self._boop_ticks = 75  # ~2.5 seconds at 30 FPS

    def current_accent_hex(self) -> str:
        return MODE_THEMES.get(self._mode, MODE_THEMES["studio"])["accent"]

    def update_live(
        self,
        mode: str,
        rms_db: float,
        running: bool,
        status_text: str,
    ) -> None:
        mode = mode if mode in MODE_THEMES else "studio"
        if mode != self._mode:
            self._mode = mode
            theme = MODE_THEMES[mode]
            accent = theme["accent"]
            self.badge.setText(theme["badge"])
            self.badge.setStyleSheet(
                f"background-color: #0d1117; border: 1px solid {accent}; border-radius: 10px;"
                f"padding: 3px 10px; font-size: 10px; font-weight: 800; color: {accent}; letter-spacing: 0.9px;"
            )

        # Normalize dBFS (-56..0 dB) into 0.0..1.0 animation energy
        energy = max(0.0, min(1.0, (rms_db + 54.0) / 48.0)) if running else 0.0
        self.canvas.set_state(mode=self._mode, energy=energy, running=running)

        if self._boop_ticks > 0:
            self._boop_ticks -= 1
            self.bubble.setText(self._boop_text)
        else:
            self.bubble.setText(status_text)
