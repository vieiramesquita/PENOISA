"""Neo-Winamp / WMP 2000s brushed-metal & recessed LCD studio theme for PENOISA."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QIcon, QLinearGradient, QPainter, QPen, QPixmap

from penoisa.paths import get_assets_dir

ASSETS_DIR = get_assets_dir()


DARK_STUDIO_QSS = """
QMainWindow, QWidget {
    background-color: #131922;
    color: #e2eaf4;
    font-family: "Segoe UI", "Tahoma", sans-serif;
    font-size: 12.5px;
}

/* Brushed gunmetal 2000s hi-fi chassis cards with subtle 3D bevel */
QFrame#Card {
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
        stop:0 #232d3d, stop:0.06 #1b2330, stop:0.94 #151c27, stop:1 #111720);
    border-top: 1px solid #3f4f68;
    border-left: 1px solid #324056;
    border-right: 1px solid #10151e;
    border-bottom: 1px solid #090c12;
    border-radius: 8px;
}

QFrame#HeaderBar {
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
        stop:0 #2b384c, stop:0.48 #1e2838, stop:0.52 #17202d, stop:1 #1c2636);
    border-top: 1px solid #4d6180;
    border-left: 1px solid #384862;
    border-right: 1px solid #0e131b;
    border-bottom: 1px solid #080b10;
    border-radius: 9px;
}

QLabel#TitleLabel {
    font-size: 20px;
    font-weight: 800;
    color: #38e8ff;
    letter-spacing: 2.2px;
    background: transparent;
}

QLabel#SubtitleLabel {
    font-size: 10.5px;
    color: #93a7c2;
    background: transparent;
}

QLabel#SectionTitle {
    font-size: 11px;
    font-weight: 800;
    color: #9cb4d4;
    text-transform: uppercase;
    letter-spacing: 1.0px;
    background: transparent;
}

QLabel#LcdBar {
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
        stop:0 #04090c, stop:0.5 #071318, stop:1 #050d11);
    border-top: 1px solid #020507;
    border-left: 1px solid #04080a;
    border-right: 1px solid #2a3c4d;
    border-bottom: 1px solid #314659;
    border-radius: 5px;
    padding: 4px 10px;
    font-family: "Cascadia Code", "Consolas", "Lucida Console", monospace;
    font-size: 11px;
    font-weight: 700;
    color: #34f5a7;
}

QLabel#HintLabel {
    color: #8fa3bd;
    font-size: 11px;
    background: transparent;
}

/* Sculpted WMP9 / Winamp Bento glossy metallic buttons */
QPushButton {
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
        stop:0 #3a4960, stop:0.48 #283446, stop:0.52 #1e2837, stop:1 #273345);
    border-top: 1px solid #596f8f;
    border-left: 1px solid #445670;
    border-right: 1px solid #121822;
    border-bottom: 1px solid #0b0f16;
    border-radius: 6px;
    padding: 6px 12px;
    color: #edf4fc;
    font-weight: 600;
}

QPushButton:hover {
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
        stop:0 #495d7a, stop:0.48 #324259, stop:0.52 #273549, stop:1 #32425a);
    border-top: 1px solid #72c8ff;
    color: #ffffff;
}

QPushButton:pressed {
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
        stop:0 #171f2b, stop:1 #222d3e);
    border-top: 1px solid #0b0f16;
    border-bottom: 1px solid #475a75;
}

/* Glossy Aqua-Sapphire / Ruby Power Transport Button */
QPushButton#PowerButton {
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
        stop:0 #3b9eff, stop:0.48 #1872e8, stop:0.52 #0f5ec9, stop:1 #1b79f0);
    border-top: 1px solid #8bc9ff;
    border-left: 1px solid #4ea3ff;
    border-right: 1px solid #093575;
    border-bottom: 1px solid #062554;
    color: #ffffff;
    font-size: 12.5px;
    font-weight: 800;
    padding: 7px 16px;
    border-radius: 7px;
}

QPushButton#PowerButton:hover {
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
        stop:0 #5cb2ff, stop:0.48 #2684ff, stop:0.52 #1a6fe0, stop:1 #2d8aff);
}

QPushButton#PowerButton[running="true"] {
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
        stop:0 #ff5c5c, stop:0.48 #dc2626, stop:0.52 #b91c1c, stop:1 #dc2626);
    border-top: 1px solid #ffa3a3;
    border-left: 1px solid #f87171;
    border-right: 1px solid #6b0f0f;
    border-bottom: 1px solid #4a0808;
}

QPushButton#ToggleAccent:checked {
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
        stop:0 #22c55e, stop:0.48 #15803d, stop:0.52 #116630, stop:1 #16863f);
    border-top: 1px solid #86efac;
    color: #ffffff;
}

QPushButton#BypassButton:checked {
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
        stop:0 #f59e0b, stop:0.48 #b45309, stop:0.52 #92400e, stop:1 #b45309);
    border-top: 1px solid #fde68a;
    color: #ffffff;
}

/* Tactile 2000s Hardware Soundboard Pads (fixed comfortable height, never squashed!) */
QPushButton#PresetPad {
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
        stop:0 #2e3b4e, stop:0.48 #212c3c, stop:0.52 #192230, stop:1 #202a3a);
    border-top: 1px solid #495c78;
    border-left: 1px solid #384860;
    border-right: 1px solid #0d1219;
    border-bottom: 2px solid #080b10;
    border-radius: 6px;
    padding: 5px 8px;
    font-size: 11.5px;
    font-weight: 700;
    color: #d6e2f0;
    min-height: 28px;
}

QPushButton#PresetPad:hover {
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
        stop:0 #3c4d66, stop:0.48 #2a384d, stop:0.52 #212d3f, stop:1 #2b394f);
    border-top: 1px solid #38e8ff;
    color: #ffffff;
}

QPushButton#PresetPad[active="true"] {
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
        stop:0 #0d4b63, stop:0.48 #093548, stop:0.52 #062736, stop:1 #0b3c52);
    border-top: 2px solid #38e8ff;
    border-left: 1px solid #00b8e6;
    border-right: 1px solid #06202e;
    border-bottom: 2px solid #00d4ff;
    color: #6ef3ff;
}

/* Collapsible Advanced Settings Drawer Toggle Bar */
QPushButton#DrawerToggle {
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
        stop:0 #2a3648, stop:0.5 #1d2635, stop:1 #18202d);
    border-top: 1px solid #465a77;
    border-left: 1px solid #344359;
    border-right: 1px solid #0d121a;
    border-bottom: 1px solid #090d14;
    border-radius: 7px;
    padding: 7px 14px;
    font-size: 12px;
    font-weight: 700;
    color: #b7cae2;
    text-align: left;
}

QPushButton#DrawerToggle:hover {
    border-top: 1px solid #38e8ff;
    color: #38e8ff;
}

QPushButton#DrawerToggle:checked {
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
        stop:0 #14364a, stop:1 #0f2533);
    border-top: 1px solid #38e8ff;
    color: #38e8ff;
}

QComboBox {
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
        stop:0 #0a1017, stop:1 #111924);
    border-top: 1px solid #06090d;
    border-left: 1px solid #0a0f16;
    border-right: 1px solid #34455c;
    border-bottom: 1px solid #3d506b;
    border-radius: 5px;
    padding: 4px 9px;
    color: #e6f0fa;
    min-height: 22px;
}

QComboBox:hover {
    border: 1px solid #38e8ff;
}

QComboBox::drop-down {
    border: none;
    width: 22px;
}

QComboBox QAbstractItemView {
    background-color: #161f2c;
    border: 1px solid #38e8ff;
    selection-background-color: #1872e8;
    color: #edf4fc;
}

QTabWidget::pane {
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
        stop:0 #1c2533, stop:1 #141b26);
    border-top: 1px solid #3e4f68;
    border-left: 1px solid #2e3b4e;
    border-right: 1px solid #0c1118;
    border-bottom: 1px solid #080b10;
    border-radius: 7px;
    top: -1px;
}

QTabBar::tab {
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
        stop:0 #263244, stop:1 #18202d);
    border-top: 1px solid #3e4f68;
    border-left: 1px solid #303e52;
    border-right: 1px solid #0e131b;
    border-bottom: none;
    border-top-left-radius: 6px;
    border-top-right-radius: 6px;
    padding: 6px 14px;
    margin-right: 3px;
    color: #93a7c2;
    font-weight: 700;
}

QTabBar::tab:selected {
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
        stop:0 #153c52, stop:1 #1c2533);
    border-top: 2px solid #38e8ff;
    color: #5ef0ff;
}

QTabBar::tab:hover:!selected {
    color: #ffffff;
}

/* Classic metallic recessed EQ sliders */
QSlider::groove:horizontal {
    height: 7px;
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #06090d, stop:1 #121a25);
    border-top: 1px solid #040609;
    border-bottom: 1px solid #33445c;
    border-radius: 3px;
}

QSlider::sub-page:horizontal {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #16a34a, stop:0.6 #00d4ff, stop:1 #38f2ff);
    border-radius: 3px;
}

QSlider::handle:horizontal {
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
        stop:0 #eef6ff, stop:0.5 #9fb4cc, stop:1 #5a6d85);
    border: 1px solid #0b111a;
    width: 12px;
    height: 16px;
    margin: -5px 0;
    border-radius: 3px;
}

QSlider::handle:horizontal:hover {
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
        stop:0 #ffffff, stop:1 #38e8ff);
}

QCheckBox {
    spacing: 7px;
    color: #dbe6f3;
    background: transparent;
}

QCheckBox::indicator {
    width: 15px;
    height: 15px;
    border-radius: 3px;
    border: 1px solid #485b75;
    background: #0b1017;
}

QCheckBox::indicator:checked {
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #4ff0ff, stop:1 #00a8cc);
    border: 1px solid #8cf7ff;
}

QProgressBar {
    background-color: #070d12;
    border: 1px solid #2b3b4e;
    border-radius: 4px;
    text-align: center;
    color: #34f5a7;
    font-family: "Cascadia Code", Consolas, monospace;
    font-size: 10.5px;
    height: 16px;
}

QProgressBar::chunk {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #16a34a, stop:1 #38e8ff);
    border-radius: 3px;
}
"""


def create_app_icon(active: bool = True) -> QIcon:
    """Return the official PENOISA Penosa icon with a live status dot (with vector fallback)."""
    icon_path = ASSETS_DIR / "app_icon.png"
    if icon_path.exists():
        base = QPixmap(str(icon_path)).scaled(
            64, 64, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation
        )
        pm = QPixmap(64, 64)
        pm.fill(Qt.GlobalColor.transparent)
        p = QPainter(pm)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        if not active:
            p.setOpacity(0.68)
        p.drawPixmap(0, 0, base)
        p.setOpacity(1.0)
        dot_col = QColor("#22c55e" if active else "#6e7681")
        p.setBrush(dot_col)
        p.setPen(QPen(QColor("#0d1117"), 2.5))
        p.drawEllipse(46, 46, 15, 15)
        p.end()
        return QIcon(pm)

    size = 64
    pm = QPixmap(size, size)
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)

    grad = QLinearGradient(0, 0, size, size)
    grad.setColorAt(0.0, QColor("#0d2233" if active else "#1b1f27"))
    grad.setColorAt(1.0, QColor("#0f3d4c" if active else "#2a2f3a"))
    p.setBrush(grad)
    p.setPen(QPen(QColor("#00d4ff" if active else "#6e7681"), 3))
    p.drawRoundedRect(3, 3, size - 6, size - 6, 14, 14)
    p.end()
    return QIcon(pm)
