"""Custom high-FPS QPainter widgets for real-time audio levels and before/after FFT spectrum."""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QFont, QLinearGradient, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QWidget


class LevelMeterBar(QWidget):
    """Smooth horizontal dBFS meter (-60 dB to 0 dB) with peak-hold indicator."""

    def __init__(self, label: str = "IN", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.label = label
        self._rms_db = -96.0
        self._peak_db = -96.0
        self._peak_hold_db = -96.0
        self.setMinimumHeight(24)
        self.setMaximumHeight(26)

    def set_levels(self, rms_db: float, peak_db: float) -> None:
        self._rms_db = float(rms_db)
        self._peak_db = float(peak_db)
        if peak_db >= self._peak_hold_db:
            self._peak_hold_db = peak_db
        else:
            self._peak_hold_db = max(peak_db, self._peak_hold_db - 0.7)
        self.update()

    @staticmethod
    def _norm(db: float) -> float:
        return float(np.clip((db + 64.0) / 64.0, 0.0, 1.0))

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        w = self.width()
        h = self.height()

        label_w = 42
        val_w = 62
        bar_x = label_w + 6
        bar_w = max(w - label_w - val_w - 14, 20)
        bar_y = 5
        bar_h = h - 10

        # Label
        p.setPen(QColor("#8b949e"))
        p.setFont(QFont("Segoe UI", 9, QFont.Weight.Bold))
        p.drawText(0, 0, label_w, h, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, self.label)

        # Background trough
        p.setBrush(QColor("#0d1117"))
        p.setPen(QPen(QColor("#262e3a"), 1))
        p.drawRoundedRect(bar_x, bar_y, bar_w, bar_h, 4, 4)

        # Active level fill
        frac = self._norm(self._rms_db)
        fill_w = int(bar_w * frac)
        if fill_w > 1:
            grad = QLinearGradient(bar_x, 0, bar_x + bar_w, 0)
            grad.setColorAt(0.0, QColor("#22c55e"))
            grad.setColorAt(0.68, QColor("#00d4ff"))
            grad.setColorAt(0.86, QColor("#f59e0b"))
            grad.setColorAt(1.0, QColor("#ef4444"))
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(grad)
            p.drawRoundedRect(bar_x + 1, bar_y + 1, max(fill_w - 2, 1), bar_h - 2, 3, 3)

        # Peak hold tick
        pfrac = self._norm(self._peak_hold_db)
        if pfrac > 0.02:
            px = bar_x + int(bar_w * pfrac)
            p.setPen(QPen(QColor("#ffffff"), 2))
            p.drawLine(px, bar_y + 1, px, bar_y + bar_h - 1)

        # Numeric dB readout
        db_txt = f"{self._rms_db:5.1f} dB" if self._rms_db > -90.0 else "  -∞ dB"
        p.setPen(QColor("#c9d1d9"))
        p.setFont(QFont("Cascadia Code", 9))
        p.drawText(
            bar_x + bar_w + 6,
            0,
            val_w,
            h,
            Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight,
            db_txt,
        )
        p.end()


class DualSpectrumWidget(QWidget):
    """Real-time dual overlay spectrum analyzer: Raw Input (amber) vs PENOISA Output (cyan)."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._in_spec = np.full(48, -80.0, dtype=np.float32)
        self._out_spec = np.full(48, -80.0, dtype=np.float32)
        self._notch_freqs: list[float] = []
        self._accent_color = QColor("#00d4ff")
        self.setMinimumHeight(148)

    def set_accent_color(self, hex_color: str) -> None:
        self._accent_color = QColor(hex_color)

    def update_spectra(
        self,
        in_spec: np.ndarray,
        out_spec: np.ndarray,
        notch_freqs: list[float] | None = None,
    ) -> None:
        self._in_spec = np.asarray(in_spec, dtype=np.float32)
        self._out_spec = np.asarray(out_spec, dtype=np.float32)
        if notch_freqs is not None:
            self._notch_freqs = notch_freqs
        self.update()

    @staticmethod
    def _db_to_y(db: float, top: float, height: float) -> float:
        norm = float(np.clip((db + 80.0) / 80.0, 0.0, 1.0))
        return top + height * (1.0 - norm)

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)

        w = self.width()
        h = self.height()
        pad_l, pad_r, pad_t, pad_b = 10, 10, 16, 26
        plot_w = max(w - pad_l - pad_r, 40)
        plot_h = max(h - pad_t - pad_b, 40)

        # Panel background
        p.setBrush(QColor("#0a0e14"))
        p.setPen(QPen(QColor("#262e3a"), 1))
        p.drawRoundedRect(0, 0, w - 1, h - 1, 8, 8)

        # Horizontal dB grid lines (-20, -40, -60 dB)
        p.setPen(QPen(QColor("#1c232e"), 1, Qt.PenStyle.DashLine))
        for db in (-20.0, -40.0, -60.0):
            y = int(self._db_to_y(db, pad_t, plot_h))
            p.drawLine(pad_l, y, pad_l + plot_w, y)

        # Frequency guide ticks (log-spaced 50 Hz -> 18 kHz)
        f_min, f_max = 50.0, 18000.0
        log_min, log_max = np.log10(f_min), np.log10(f_max)
        p.setFont(QFont("Segoe UI", 8))
        for f, lbl in ((100, "100Hz"), (300, "300Hz"), (1000, "1kHz"), (3000, "3kHz"), (10000, "10kHz")):
            fx = (np.log10(f) - log_min) / (log_max - log_min)
            x = int(pad_l + fx * plot_w)
            p.setPen(QPen(QColor("#1c232e"), 1))
            p.drawLine(x, pad_t, x, pad_t + plot_h)
            p.setPen(QColor("#6e7681"))
            p.drawText(x - 18, pad_t + plot_h + 2, 38, 16, Qt.AlignmentFlag.AlignCenter, lbl)

        # Draw learned calibration notches as subtle red markers
        if self._notch_freqs:
            p.setPen(QPen(QColor(239, 68, 68, 120), 1, Qt.PenStyle.DotLine))
            for nf in self._notch_freqs:
                if f_min <= nf <= f_max:
                    fx = (np.log10(nf) - log_min) / (log_max - log_min)
                    x = int(pad_l + fx * plot_w)
                    p.drawLine(x, pad_t, x, pad_t + plot_h)

        # Helper to draw smooth spectrum curve + fill
        def _draw_curve(spec: np.ndarray, line_color: QColor, fill_top: QColor, fill_bot: QColor, width: float) -> None:
            n = spec.size
            if n < 2:
                return
            path = QPainterPath()
            fill_path = QPainterPath()
            bottom_y = pad_t + plot_h
            for i in range(n):
                x = pad_l + (i / (n - 1)) * plot_w
                y = self._db_to_y(float(spec[i]), pad_t, plot_h)
                if i == 0:
                    path.moveTo(x, y)
                    fill_path.moveTo(x, bottom_y)
                    fill_path.lineTo(x, y)
                else:
                    path.lineTo(x, y)
                    fill_path.lineTo(x, y)
            fill_path.lineTo(pad_l + plot_w, bottom_y)
            fill_path.closeSubpath()

            grad = QLinearGradient(0, pad_t, 0, bottom_y)
            grad.setColorAt(0.0, fill_top)
            grad.setColorAt(1.0, fill_bot)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(grad)
            p.drawPath(fill_path)

            p.setBrush(Qt.BrushStyle.NoBrush)
            p.setPen(QPen(line_color, width))
            p.drawPath(path)

        # 1. Raw input spectrum (amber translucent)
        _draw_curve(
            self._in_spec,
            QColor(245, 158, 11, 170),
            QColor(245, 158, 11, 45),
            QColor(245, 158, 11, 4),
            1.4,
        )

        # 2. Processed PENOISA output spectrum (synced to mascot mode neon accent!)
        line_c = QColor(self._accent_color)
        line_c.setAlpha(245)
        fill_top = QColor(self._accent_color)
        fill_top.setAlpha(82)
        fill_bot = QColor(self._accent_color)
        fill_bot.setAlpha(8)
        _draw_curve(self._out_spec, line_c, fill_top, fill_bot, 2.1)

        # Legend in top-right corner
        p.setFont(QFont("Segoe UI", 8, QFont.Weight.Bold))
        p.setPen(QColor("#f59e0b"))
        p.drawText(w - 175, 4, 80, 14, Qt.AlignmentFlag.AlignRight, "● Cru (Mic)")
        p.setPen(self._accent_color)
        p.drawText(w - 92, 4, 84, 14, Qt.AlignmentFlag.AlignRight, "● PENOISA")

        p.end()
