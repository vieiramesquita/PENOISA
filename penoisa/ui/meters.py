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
    """Recessed glass LCD dual-curve spectrum analyzer with smooth Catmull-Rom spline curves
    for Raw Mic (amber) and PENOISA processed output (neon accent + translucent glow fill).
    """

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._in_spec = np.full(48, -80.0, dtype=np.float32)
        self._out_spec = np.full(48, -80.0, dtype=np.float32)
        self._smooth_in = np.full(48, -80.0, dtype=np.float32)
        self._smooth_out = np.full(48, -80.0, dtype=np.float32)
        self._notch_freqs: list[float] = []
        self._accent_color = QColor("#00d4ff")
        self.setMinimumHeight(116)

    def set_accent_color(self, hex_color: str) -> None:
        self._accent_color = QColor(hex_color)

    @staticmethod
    def _spatial_smooth(arr: np.ndarray) -> np.ndarray:
        if arr.size < 3:
            return arr
        out = arr.copy()
        out[1:-1] = 0.22 * arr[:-2] + 0.56 * arr[1:-1] + 0.22 * arr[2:]
        out[0] = 0.72 * arr[0] + 0.28 * arr[1]
        out[-1] = 0.72 * arr[-1] + 0.28 * arr[-2]
        return out

    def update_spectra(
        self,
        in_spec: np.ndarray,
        out_spec: np.ndarray,
        notch_freqs: list[float] | None = None,
    ) -> None:
        raw_in = self._spatial_smooth(np.asarray(in_spec, dtype=np.float32))
        raw_out = self._spatial_smooth(np.asarray(out_spec, dtype=np.float32))
        if raw_in.shape != self._smooth_in.shape:
            self._smooth_in = raw_in.copy()
        else:
            # Fast attack, silky release for fluid real-time curves
            alpha_in = np.where(raw_in > self._smooth_in, 0.58, 0.28).astype(np.float32)
            self._smooth_in = self._smooth_in + alpha_in * (raw_in - self._smooth_in)

        if raw_out.shape != self._smooth_out.shape:
            self._smooth_out = raw_out.copy()
        else:
            alpha_out = np.where(raw_out > self._smooth_out, 0.60, 0.26).astype(np.float32)
            self._smooth_out = self._smooth_out + alpha_out * (raw_out - self._smooth_out)

        self._in_spec = self._smooth_in
        self._out_spec = self._smooth_out
        if notch_freqs is not None:
            self._notch_freqs = notch_freqs
        self.update()

    @staticmethod
    def _db_to_y(db: float, top: float, height: float) -> float:
        norm = float(np.clip((db + 78.0) / 74.0, 0.0, 1.0))
        return top + height * (1.0 - norm)

    @staticmethod
    def _build_smooth_path(
        pts: list[tuple[float, float]],
        top_y: float,
        bottom_y: float,
        close_area: bool = False,
    ) -> QPainterPath:
        """Construct a smooth C1 Catmull-Rom cubic Bezier curve clamped to [top_y, bottom_y]."""
        path = QPainterPath()
        n = len(pts)
        if n < 2:
            return path

        path.moveTo(pts[0][0], pts[0][1])
        tension = 0.20  # gentle tension avoids overshoot while staying silky-smooth
        for i in range(n - 1):
            p0 = pts[max(i - 1, 0)]
            p1 = pts[i]
            p2 = pts[i + 1]
            p3 = pts[min(i + 2, n - 1)]

            c1x = p1[0] + (p2[0] - p0[0]) * tension
            c1y = float(np.clip(p1[1] + (p2[1] - p0[1]) * tension, top_y, bottom_y))
            c2x = p2[0] - (p3[0] - p1[0]) * tension
            c2y = float(np.clip(p2[1] - (p3[1] - p1[1]) * tension, top_y, bottom_y))
            path.cubicTo(c1x, c1y, c2x, c2y, p2[0], p2[1])

        if close_area:
            path.lineTo(pts[-1][0], bottom_y)
            path.lineTo(pts[0][0], bottom_y)
            path.closeSubpath()
        return path

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)

        w = self.width()
        h = self.height()
        pad_l, pad_r, pad_t, pad_b = 10, 10, 16, 22
        plot_w = max(w - pad_l - pad_r, 40)
        plot_h = max(h - pad_t - pad_b, 40)
        bottom_y = pad_t + plot_h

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
        glass.setColorAt(0.0, QColor(255, 255, 255, 20))
        glass.setColorAt(1.0, QColor(255, 255, 255, 0))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(glass)
        p.drawRoundedRect(3, 3, w - 6, int(h * 0.28), 5, 5)

        # Subtle horizontal dB grid lines
        p.setPen(QPen(QColor(24, 52, 66, 130), 1))
        for db_mark in (-20.0, -40.0, -60.0):
            gy = int(self._db_to_y(db_mark, pad_t, plot_h))
            p.drawLine(pad_l, gy, pad_l + plot_w, gy)

        # Frequency guide labels
        f_min, f_max = 50.0, 18000.0
        log_min, log_max = np.log10(f_min), np.log10(f_max)
        p.setFont(QFont("Cascadia Code", 7.5))
        for f, lbl in ((100, "100Hz"), (300, "300Hz"), (1000, "1kHz"), (3000, "3kHz"), (10000, "10kHz")):
            fx = (np.log10(f) - log_min) / (log_max - log_min)
            x = int(pad_l + fx * plot_w)
            p.setPen(QPen(QColor("#112630"), 1))
            p.drawLine(x, pad_t, x, bottom_y)
            p.setPen(QColor("#4e7c8c"))
            p.drawText(x - 20, bottom_y + 3, 40, 14, Qt.AlignmentFlag.AlignCenter, lbl)

        # Learned room calibration notches
        if self._notch_freqs:
            p.setPen(QPen(QColor(239, 68, 68, 135), 1, Qt.PenStyle.DotLine))
            for nf in self._notch_freqs:
                if f_min <= nf <= f_max:
                    fx = (np.log10(nf) - log_min) / (log_max - log_min)
                    x = int(pad_l + fx * plot_w)
                    p.drawLine(x, pad_t, x, bottom_y)

        # 1. Raw Mic smooth curve (amber ghost + soft translucent fill)
        n_in = self._in_spec.size
        if n_in >= 2:
            in_pts = [
                (pad_l + (i / (n_in - 1)) * plot_w, self._db_to_y(float(self._in_spec[i]), pad_t, plot_h))
                for i in range(n_in)
            ]
            in_fill = self._build_smooth_path(in_pts, pad_t, bottom_y, close_area=True)
            amber_grad = QLinearGradient(0, pad_t, 0, bottom_y)
            amber_grad.setColorAt(0.0, QColor(245, 158, 11, 52))
            amber_grad.setColorAt(1.0, QColor(245, 158, 11, 4))
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(amber_grad)
            p.drawPath(in_fill)

            in_stroke = self._build_smooth_path(in_pts, pad_t, bottom_y, close_area=False)
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.setPen(QPen(QColor(245, 158, 11, 195), 1.6))
            p.drawPath(in_stroke)

        # 2. PENOISA processed smooth curve (mode-synced neon glow + gradient fill)
        n_out = self._out_spec.size
        if n_out >= 2:
            out_pts = [
                (pad_l + (i / (n_out - 1)) * plot_w, self._db_to_y(float(self._out_spec[i]), pad_t, plot_h))
                for i in range(n_out)
            ]
            ac = QColor(self._accent_color)
            out_fill = self._build_smooth_path(out_pts, pad_t, bottom_y, close_area=True)
            out_grad = QLinearGradient(0, pad_t, 0, bottom_y)
            out_grad.setColorAt(0.0, QColor(ac.red(), ac.green(), ac.blue(), 110))
            out_grad.setColorAt(0.65, QColor(ac.red(), ac.green(), ac.blue(), 36))
            out_grad.setColorAt(1.0, QColor(ac.red(), ac.green(), ac.blue(), 4))
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(out_grad)
            p.drawPath(out_fill)

            out_stroke = self._build_smooth_path(out_pts, pad_t, bottom_y, close_area=False)
            p.setBrush(Qt.BrushStyle.NoBrush)
            # Soft neon outer glow
            p.setPen(QPen(QColor(ac.red(), ac.green(), ac.blue(), 70), 4.6))
            p.drawPath(out_stroke)
            # Crisp glowing core line
            p.setPen(QPen(ac.lighter(115), 2.1))
            p.drawPath(out_stroke)

        # Compact legend top-right
        p.setFont(QFont("Cascadia Code", 7.5, QFont.Weight.Bold))
        p.setPen(QColor("#f59e0b"))
        p.drawText(w - 196, 3, 98, 13, Qt.AlignmentFlag.AlignRight, t("spec_raw"))
        p.setPen(self._accent_color.lighter(115))
        p.drawText(w - 94, 3, 84, 13, Qt.AlignmentFlag.AlignRight, t("spec_out"))

        p.end()
