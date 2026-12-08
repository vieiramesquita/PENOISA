"""AutoEQ Parametric EQ engine (Harman Target built-in headphone profiles + Equalizer APO .txt parser)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import signal

from penoisa.dsp.voice_chain import (
    _biquad_highshelf_sos,
    _biquad_lowshelf_sos,
    _biquad_peaking_sos,
    _db_to_lin,
)


@dataclass(frozen=True)
class ParametricBand:
    filter_type: str  # "PK" | "LSC" | "HSC"
    freq_hz: float
    gain_db: float
    q: float


@dataclass(frozen=True)
class AutoEQCurve:
    name: str
    preamp_db: float
    bands: tuple[ParametricBand, ...]


# Curated Harman-inspired corrective curves for popular headphones & desktop speakers
BUILTIN_AUTOEQ_CURVES: dict[str, AutoEQCurve] = {
    "Desligado (Flat)": AutoEQCurve("Desligado (Flat)", 0.0, ()),
    "HyperX Cloud II / Alpha (Harman)": AutoEQCurve(
        "HyperX Cloud II / Alpha (Harman)",
        -4.2,
        (
            ParametricBand("LSC", 105.0, 2.5, 0.71),
            ParametricBand("PK", 180.0, -3.2, 1.1),
            ParametricBand("PK", 1300.0, 2.0, 1.4),
            ParametricBand("PK", 3400.0, 3.4, 2.2),
            ParametricBand("PK", 6800.0, -3.5, 3.0),
            ParametricBand("HSC", 10000.0, 1.5, 0.71),
        ),
    ),
    "Logitech G Pro X / G733 (Harman)": AutoEQCurve(
        "Logitech G Pro X / G733 (Harman)",
        -4.5,
        (
            ParametricBand("LSC", 95.0, 3.0, 0.71),
            ParametricBand("PK", 230.0, -2.6, 1.2),
            ParametricBand("PK", 2800.0, 3.8, 1.8),
            ParametricBand("PK", 5500.0, 2.2, 2.4),
            ParametricBand("PK", 8500.0, -3.0, 3.2),
        ),
    ),
    "Sony WH-1000XM4 / XM5 (Clareza)": AutoEQCurve(
        "Sony WH-1000XM4 / XM5 (Clareza)",
        -3.5,
        (
            ParametricBand("PK", 140.0, -4.8, 0.85),
            ParametricBand("PK", 620.0, 1.5, 1.4),
            ParametricBand("PK", 2900.0, 3.2, 1.8),
            ParametricBand("PK", 6200.0, 2.0, 2.5),
            ParametricBand("HSC", 11000.0, 2.4, 0.71),
        ),
    ),
    "Audio-Technica ATH-M50x (Harman)": AutoEQCurve(
        "Audio-Technica ATH-M50x (Harman)",
        -4.0,
        (
            ParametricBand("PK", 135.0, -3.5, 1.0),
            ParametricBand("PK", 350.0, 2.2, 1.5),
            ParametricBand("PK", 2200.0, 2.5, 1.6),
            ParametricBand("PK", 4600.0, -3.2, 2.8),
            ParametricBand("PK", 9800.0, -2.8, 3.5),
        ),
    ),
    "Philips SHP9500 / Aberto (+Sub)": AutoEQCurve(
        "Philips SHP9500 / Aberto (+Sub)",
        -5.8,
        (
            ParametricBand("LSC", 100.0, 5.5, 0.71),
            ParametricBand("PK", 420.0, -1.2, 1.3),
            ParametricBand("PK", 5800.0, -3.6, 3.0),
            ParametricBand("PK", 8400.0, -2.4, 3.5),
        ),
    ),
    "Caixas PC Desktop (Compactas)": AutoEQCurve(
        "Caixas PC Desktop (Compactas)",
        -4.0,
        (
            ParametricBand("LSC", 80.0, 4.0, 0.75),
            ParametricBand("PK", 320.0, -2.8, 1.1),
            ParametricBand("PK", 2600.0, 1.8, 1.3),
            ParametricBand("HSC", 9500.0, 2.2, 0.71),
        ),
    ),
    "IEM / Intra-Auricular (Equilíbrio)": AutoEQCurve(
        "IEM / Intra-Auricular (Equilíbrio)",
        -3.0,
        (
            ParametricBand("LSC", 90.0, 2.2, 0.71),
            ParametricBand("PK", 260.0, -2.0, 1.2),
            ParametricBand("PK", 3000.0, 2.4, 1.9),
            ParametricBand("PK", 7500.0, -2.2, 3.2),
        ),
    ),
}

_PREAMP_RE = re.compile(r"Preamp:\s*([+-]?\d+(?:\.\d+)?)\s*dB", re.IGNORECASE)
_FILTER_RE = re.compile(
    r"Filter\s+\d+:\s*ON\s+(PK|LSC|HSC|LS|HS)\s+Fc\s+(\d+(?:\.\d+)?)\s*Hz\s+Gain\s+([+-]?\d+(?:\.\d+)?)\s*dB(?:\s+Q\s+(\d+(?:\.\d+)?))?",
    re.IGNORECASE,
)


def parse_autoeq_text(text: str, name: str = "Custom AutoEQ") -> AutoEQCurve:
    """Parse standard AutoEQ / Equalizer APO ParametricEQ.txt format."""
    preamp = 0.0
    m_pre = _PREAMP_RE.search(text)
    if m_pre:
        preamp = float(np.clip(float(m_pre.group(1)), -18.0, 6.0))

    bands: list[ParametricBand] = []
    for m in _FILTER_RE.finditer(text):
        ftype = m.group(1).upper()
        if ftype == "LS":
            ftype = "LSC"
        elif ftype == "HS":
            ftype = "HSC"
        freq = float(np.clip(float(m.group(2)), 20.0, 20000.0))
        gain = float(np.clip(float(m.group(3)), -18.0, 18.0))
        q = float(np.clip(float(m.group(4)) if m.group(4) else 0.71, 0.1, 20.0))
        bands.append(ParametricBand(ftype, freq, gain, q))

    return AutoEQCurve(name=name, preamp_db=preamp, bands=tuple(bands))


def parse_autoeq_file(path: str | Path) -> AutoEQCurve:
    p = Path(path)
    text = p.read_text(encoding="utf-8", errors="ignore")
    return parse_autoeq_text(text, name=p.stem)


class AutoEQProcessor:
    """Stateful stereo biquad cascade applying an AutoEQCurve at 48 kHz."""

    def __init__(self, sample_rate: int = 48000) -> None:
        self.sample_rate = sample_rate
        self._sig: tuple | None = None
        self._sos: np.ndarray | None = None
        self._zi: np.ndarray | None = None
        self._preamp_lin: float = 1.0

    def reset(self) -> None:
        if self._sos is not None:
            self._zi = np.zeros((self._sos.shape[0], 2, 2), dtype=np.float64)

    def set_curve(self, curve: AutoEQCurve | None) -> None:
        if curve is None or not curve.bands:
            self._sig = None
            self._sos = None
            self._zi = None
            self._preamp_lin = 1.0
            return

        sig = (curve.name, curve.preamp_db, curve.bands)
        if sig == self._sig and self._sos is not None:
            return
        self._sig = sig
        self._preamp_lin = _db_to_lin(curve.preamp_db)

        sections = []
        for b in curve.bands:
            if b.filter_type == "LSC":
                sections.append(_biquad_lowshelf_sos(b.freq_hz, b.gain_db, b.q, self.sample_rate))
            elif b.filter_type == "HSC":
                sections.append(_biquad_highshelf_sos(b.freq_hz, b.gain_db, b.q, self.sample_rate))
            else:
                sections.append(_biquad_peaking_sos(b.freq_hz, b.gain_db, b.q, self.sample_rate))

        self._sos = np.vstack(sections)
        self._zi = np.zeros((self._sos.shape[0], 2, 2), dtype=np.float64)

    def process(self, stereo: np.ndarray) -> np.ndarray:
        """Process stereo (N, 2) float64 block."""
        if self._sos is None or self._zi is None or stereo.size == 0:
            return stereo
        y, self._zi = signal.sosfilt(self._sos, stereo * self._preamp_lin, axis=0, zi=self._zi)
        return y
