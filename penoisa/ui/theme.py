"""Dark studio theme stylesheet and programmatic icon generator for PENOISA."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QIcon, QLinearGradient, QPainter, QPen, QPixmap

from penoisa.paths import get_assets_dir

ASSETS_DIR = get_assets_dir()


DARK_STUDIO_QSS = """
QMainWindow, QWidget {
    background-color: #0d1117;
    color: #e6edf3;
    font-family: "Segoe UI", "Inter", sans-serif;
    font-size: 13px;
}

QFrame#Card {
    background-color: #161b22;
    border: 1px solid #262e3a;
    border-radius: 10px;
}

QLabel#TitleLabel {
    font-size: 20px;
    font-weight: 700;
    color: #00d4ff;
    letter-spacing: 1.5px;
}

QLabel#SubtitleLabel {
    font-size: 11px;
    color: #8b949e;
}

QLabel#SectionTitle {
    font-size: 12px;
    font-weight: 700;
    color: #9fb3c8;
    text-transform: uppercase;
    letter-spacing: 0.8px;
}

QLabel#MetricPill {
    background-color: #0d1117;
    border: 1px solid #262e3a;
    border-radius: 6px;
    padding: 4px 9px;
    font-family: "Cascadia Code", "Consolas", monospace;
    font-size: 11px;
    color: #c9d1d9;
}

QLabel#HintLabel {
    color: #8b949e;
    font-size: 11px;
}

QPushButton {
    background-color: #21262d;
    border: 1px solid #30363d;
    border-radius: 7px;
    padding: 7px 14px;
    color: #e6edf3;
    font-weight: 600;
}

QPushButton:hover {
    background-color: #2d333b;
    border-color: #58a6ff;
}

QPushButton:pressed {
    background-color: #1b2028;
}

QPushButton#PowerButton {
    background-color: #1f6feb;
    border: 1px solid #388bfd;
    color: #ffffff;
    font-size: 13px;
    font-weight: 700;
    padding: 8px 18px;
}

QPushButton#PowerButton:hover {
    background-color: #388bfd;
}

QPushButton#PowerButton[running="true"] {
    background-color: #da3633;
    border: 1px solid #f85149;
}

QPushButton#PowerButton[running="true"]:hover {
    background-color: #f85149;
}

QPushButton#ToggleAccent:checked {
    background-color: #0e4429;
    border: 1px solid #2ea043;
    color: #56d364;
}

QPushButton#BypassButton:checked {
    background-color: #4d2d00;
    border: 1px solid #f59e0b;
    color: #fbbf24;
}

QPushButton#PresetPad {
    background-color: #161b22;
    border: 1px solid #30363d;
    border-radius: 7px;
    padding: 7px 10px;
    font-size: 12px;
    font-weight: 600;
}

QPushButton#PresetPad:hover {
    border-color: #00d4ff;
    background-color: #1c2430;
}

QPushButton#PresetPad[active="true"] {
    background-color: #0a2e38;
    border: 1px solid #00d4ff;
    color: #00d4ff;
}

QComboBox {
    background-color: #0d1117;
    border: 1px solid #30363d;
    border-radius: 6px;
    padding: 5px 10px;
    color: #e6edf3;
    min-height: 22px;
}

QComboBox:hover {
    border-color: #58a6ff;
}

QComboBox::drop-down {
    border: none;
    width: 24px;
}

QComboBox QAbstractItemView {
    background-color: #161b22;
    border: 1px solid #30363d;
    selection-background-color: #1f6feb;
    color: #e6edf3;
}

QTabWidget::pane {
    background-color: #161b22;
    border: 1px solid #262e3a;
    border-radius: 8px;
    top: -1px;
}

QTabBar::tab {
    background-color: #0d1117;
    border: 1px solid #262e3a;
    border-bottom: none;
    border-top-left-radius: 7px;
    border-top-right-radius: 7px;
    padding: 8px 16px;
    margin-right: 4px;
    color: #8b949e;
    font-weight: 600;
}

QTabBar::tab:selected {
    background-color: #161b22;
    color: #00d4ff;
    border-color: #262e3a;
}

QTabBar::tab:hover:!selected {
    color: #e6edf3;
}

QSlider::groove:horizontal {
    height: 6px;
    background: #0d1117;
    border: 1px solid #262e3a;
    border-radius: 3px;
}

QSlider::sub-page:horizontal {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #1f6feb, stop:1 #00d4ff);
    border-radius: 3px;
}

QSlider::handle:horizontal {
    background: #e6edf3;
    border: 2px solid #00d4ff;
    width: 14px;
    height: 14px;
    margin: -5px 0;
    border-radius: 8px;
}

QSlider::handle:horizontal:hover {
    background: #00d4ff;
}

QCheckBox {
    spacing: 8px;
    color: #e6edf3;
}

QCheckBox::indicator {
    width: 16px;
    height: 16px;
    border-radius: 4px;
    border: 1px solid #30363d;
    background: #0d1117;
}

QCheckBox::indicator:checked {
    background: #00d4ff;
    border-color: #00d4ff;
}

QProgressBar {
    background-color: #0d1117;
    border: 1px solid #262e3a;
    border-radius: 5px;
    text-align: center;
    color: #e6edf3;
    font-size: 11px;
    height: 16px;
}

QProgressBar::chunk {
    background-color: #00d4ff;
    border-radius: 4px;
}
"""


def create_app_icon(active: bool = True) -> QIcon:
    """Return the official PENOISA mascot icon with a subtle live status dot (with vector fallback)."""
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
        # Live status indicator dot in bottom-right corner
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
    if active:
        grad.setColorAt(0.0, QColor("#0d2233"))
        grad.setColorAt(1.0, QColor("#0f3d4c"))
    else:
        grad.setColorAt(0.0, QColor("#1b1f27"))
        grad.setColorAt(1.0, QColor("#2a2f3a"))

    p.setBrush(grad)
    p.setPen(QPen(QColor("#00d4ff" if active else "#6e7681"), 3))
    p.drawRoundedRect(3, 3, size - 6, size - 6, 14, 14)

    bar_color = QColor("#00d4ff" if active else "#8b949e")
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(bar_color)
    heights = [14, 28, 40, 22, 34, 16]
    bar_w = 5
    gap = 3
    total_w = len(heights) * bar_w + (len(heights) - 1) * gap
    x0 = (size - total_w) // 2
    for idx, h in enumerate(heights):
        x = x0 + idx * (bar_w + gap)
        y = (size - h) // 2
        p.drawRoundedRect(x, y, bar_w, h, 2, 2)

    p.end()
    return QIcon(pm)
