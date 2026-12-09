"""Neo-Winamp / WMP 2000s segmented LED spectrum analyzer & VU level meters."""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QFont, QLinearGradient, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QWidget

from penoisa.i18n import t


class LevelMeterBar(QWidget):
    """Winamp-style segmented LED horizontal VU meter (-64 dB to 0 dB) with floating peak LED."""

    def __init__(self, label: str = "MIC", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.label = label
        self._rms_db = -96.0
        self._peak_db = -96.0
        self._peak_hold_db = -96.0
        self.setMinimumHeight(22)
        self.setMaximumHeight(24)

    def set_levels(self, rms_db: float, peak_db: float) -> None:
        self._rms_db = float(rms_db)
        self._peak_db = float(peak_db)
        if peak_db >= self._peak_hold_db:
            self._peak_hold_db = peak_db
        else:
            self._peak_hold_db = max(peak_db, self._peak_hold_db - 0.85)
        self.update()

    @staticmethod
    def _norm(db: float) -> float:
        return float(np.clip((db + 64.0) / 64.0, 0.0, 1.0))

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        w = self.width()
        h = self.height()

        label_w = 34
        val_w = 56
        bar_x = label_w + 4
        bar_w = max(w - label_w - val_w - 10, 40)
        bar_y = 4
        bar_h = h - 8

        # Label
        p.setPen(QColor("#93a7c2"))
        p.setFont(QFont("Cascadia Code", 8, QFont.Weight.Bold))
        p.drawText(0, 0, label_w, h, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, self.label)

        # Recessed LCD trough
        p.setBrush(QColor("#050a0d"))
        p.setPen(QPen(QColor("#233242"), 1))
        p.drawRoundedRect(bar_x, bar_y, bar_w, bar_h, 3, 3)

        # Segmented LED blocks (classic Winamp/Hi-Fi deck feel)
        n_segs = 28
        gap = 2
        seg_w = max((bar_w - 4 - (n_segs - 1) * gap) / n_segs, 2.0)
        lit_count = int(round(self._norm(self._rms_db) * n_segs))
        peak_idx = int(round(self._norm(self._peak_hold_db) * (n_segs - 1))) if self._peak_hold_db > -62.0 else -1

        p.setPen(Qt.PenStyle.NoPen)
        for i in range(n_segs):
            sx = bar_x + 2 + i * (seg_w + gap)
            frac = i / max(n_segs - 1, 1)
            if frac < 0.62:
                on_col = QColor("#22c55e")
                off_col = QColor("#0c2419")
            elif frac < 0.84:
                on_col = QColor("#eab308")
                off_col = QColor("#24200c")
            else:
                on_col = QColor("#ef4444")
                off_col = QColor("#291014")

            if i < lit_count or i == peak_idx:
                p.setBrush(QColor("#ffffff") if i == peak_idx and i >= lit_count else on_col)
            else:
                p.setBrush(off_col)
            p.drawRect(int(sx), bar_y + 2, max(int(seg_w), 2), bar_h - 4)

        # Monospace dB readout
        db_txt = f"{self._rms_db:5.1f}dB" if self._rms_db > -90.0 else " -∞ dB"
        p.setPen(QColor("#34f5a7"))
        p.setFont(QFont("Cascadia Code", 8))
        p.drawText(
            bar_x + bar_w + 4,
            0,
            val_w,
            h,
            Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight,
            db_txt,
        )
        p.end()


class DualSpectrumWidget(QWidget):
    """Neo-Winamp recessed glass LCD spectrum analyzer with segmented LED bars, gravity peak-hold caps,
    and subtle raw-mic amber trace behind the processed output.
    """

    N_BARS = 32
    N_ROWS = 14

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._in_spec = np.full(48, -80.0, dtype=np.float32)
        self._out_spec = np.full(48, -80.0, dtype=np.float32)
        self._peak_bars = np.zeros(self.N_BARS, dtype=np.float32)
        self._peak_vel = np.zeros(self.N_BARS, dtype=np.float32)
        self._notch_freqs: list[float] = []
        self._accent_color = QColor("#00d4ff")
        self.setMinimumHeight(116)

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

        # Downsample 48 bands -> 32 classic Winamp LED bars and update falling gravity peak caps
        bars_db = np.interp(
            np.linspace(0, self._out_spec.size - 1, self.N_BARS),
            np.arange(self._out_spec.size),
            self._out_spec,
        )
        bars_norm = np.clip((bars_db + 74.0) / 70.0, 0.0, 1.0)
        for i in range(self.N_BARS):
            if bars_norm[i] >= self._peak_bars[i]:
                self._peak_bars[i] = float(bars_norm[i])
                self._peak_vel[i] = 0.0
            else:
                self._peak_vel[i] += 0.0045
                self._peak_bars[i] = max(0.0, float(self._peak_bars[i] - self._peak_vel[i]))

        self.update()

    @staticmethod
    def _db_to_y(db: float, top: float, height: float) -> float:
        norm = float(np.clip((db + 76.0) / 74.0, 0.0, 1.0))
        return top + height * (1.0 - norm)

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)

        w = self.width()
        h = self.height()
        pad_l, pad_r, pad_t, pad_b = 10, 10, 14, 22
        plot_w = max(w - pad_l - pad_r, 40)
        plot_h = max(h - pad_t - pad_b, 40)

        # Recessed Winamp dark phosphor glass LCD frame
        bg_grad = QLinearGradient(0, 0, 0, h)
        bg_grad.setColorAt(0.0, QColor("#04090d"))
        bg_grad.setColorAt(0.45, QColor("#071319"))
        bg_grad.setColorAt(1.0, QColor("#040a0e"))
        p.setBrush(bg_grad)
        p.setPen(QPen(QColor("#2c3f54"), 1.5))
        p.drawRoundedRect(1, 1, w - 2, h - 2, 7, 7)

        # Subtle glossy glass reflection strip along the top edge (WMP 2000s touch!)
        glass = QLinearGradient(0, 2, 0, h * 0.35)
        glass.setColorAt(0.0, QColor(255, 255, 255, 22))
        glass.setColorAt(1.0, QColor(255, 255, 255, 0))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(glass)
        p.drawRoundedRect(3, 3, w - 6, int(h * 0.30), 5, 5)

        # Frequency guide labels
        f_min, f_max = 50.0, 18000.0
        log_min, log_max = np.log10(f_min), np.log10(f_max)
        p.setFont(QFont("Cascadia Code", 7.5))
        for f, lbl in ((100, "100Hz"), (300, "300Hz"), (1000, "1kHz"), (3000, "3kHz"), (10000, "10kHz")):
            fx = (np.log10(f) - log_min) / (log_max - log_min)
            x = int(pad_l + fx * plot_w)
            p.setPen(QPen(QColor("#112630"), 1))
            p.drawLine(x, pad_t, x, pad_t + plot_h)
            p.setPen(QColor("#4e7c8c"))
            p.drawText(x - 20, pad_t + plot_h + 3, 40, 14, Qt.AlignmentFlag.AlignCenter, lbl)

        # Learned room calibration notches
        if self._notch_freqs:
            p.setPen(QPen(QColor(239, 68, 68, 125), 1, Qt.PenStyle.DotLine))
            for nf in self._notch_freqs:
                if f_min <= nf <= f_max:
                    fx = (np.log10(nf) - log_min) / (log_max - log_min)
                    x = int(pad_l + fx * plot_w)
                    p.drawLine(x, pad_t, x, pad_t + plot_h)

        # Classic Winamp segmented LED spectrum bars (processed output)
        bars_db = np.interp(
            np.linspace(0, self._out_spec.size - 1, self.N_BARS),
            np.arange(self._out_spec.size),
            self._out_spec,
        )
        bars_norm = np.clip((bars_db + 74.0) / 70.0, 0.0, 1.0)

        bar_gap = 3
        bar_w = max((plot_w - (self.N_BARS - 1) * bar_gap) / self.N_BARS, 4.0)
        row_gap = 2
        row_h = max((plot_h - (self.N_ROWS - 1) * row_gap) / self.N_ROWS, 2.5)
        bottom_y = pad_t + plot_h

        p.setPen(Qt.PenStyle.NoPen)
        for i in range(self.N_BARS):
            bx = pad_l + i * (bar_w + bar_gap)
            lit_rows = int(round(float(bars_norm[i]) * self.N_ROWS))
            peak_row = int(round(float(self._peak_bars[i]) * (self.N_ROWS - 1))) if self._peak_bars[i] > 0.03 else -1

            for r in range(self.N_ROWS):
                ry = bottom_y - (r + 1) * row_h - r * row_gap
                r_frac = r / max(self.N_ROWS - 1, 1)
                if r_frac < 0.55:
                    col = QColor("#22c55e")
                    dim = QColor(14, 38, 28, 120)
                elif r_frac < 0.80:
                    col = QColor(self._accent_color)
                    dim = QColor(14, 32, 42, 120)
                else:
                    col = QColor("#ef4444")
                    dim = QColor(42, 16, 20, 120)

                if r < lit_rows:
                    p.setBrush(col)
                elif r == peak_row:
                    p.setBrush(QColor("#e8fbff"))
                else:
                    p.setBrush(dim)
                p.drawRect(int(bx), int(ry), max(int(bar_w), 3), max(int(row_h), 2))

        # Subtle raw mic amber ghost curve on top so user can still see A/B noise removal
        n = self._in_spec.size
        if n >= 2:
            path = QPainterPath()
            for i in range(n):
                x = pad_l + (i / (n - 1)) * plot_w
                y = self._db_to_y(float(self._in_spec[i]), pad_t, plot_h)
                if i == 0:
                    path.moveTo(x, y)
                else:
                    path.lineTo(x, y)
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.setPen(QPen(QColor(245, 158, 11, 150), 1.3))
            p.drawPath(path)

        # Compact legend top-right
        p.setFont(QFont("Cascadia Code", 7.5, QFont.Weight.Bold))
        p.setPen(QColor("#f59e0b"))
        p.drawText(w - 190, 3, 94, 13, Qt.AlignmentFlag.AlignRight, t("spec_raw"))
        p.setPen(QColor("#34f5a7"))
        p.drawText(w - 94, 3, 84, 13, Qt.AlignmentFlag.AlignRight, t("spec_out"))

        p.end()
