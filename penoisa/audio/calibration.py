"""Acoustic noise fingerprinting for personal microphone + room calibration."""

from __future__ import annotations

import datetime
import math

import numpy as np
from scipy import ndimage, signal

from penoisa.config import NoiseCalibration


def analyze_room_noise(
    audio: np.ndarray,
    sample_rate: int = 48000,
    n_fft: int = 512,
    peak_prominence_db: float = 9.5,
    max_notches: int = 6,
) -> NoiseCalibration:
    """Analyze ~2-4 seconds of ambient room silence from a microphone.

    Computes:
      1. Median RMS noise floor (robust to accidental clicks/bumps).
      2. Stationary spectral magnitude profile (257 bins for 512-pt FFT) for SpectralPreCleaner.
      3. Tonal hum / fan whine peaks (> peak_prominence_db above local median PSD) for IIR notches.
    """
    x = np.asarray(audio, dtype=np.float64).reshape(-1)
    if x.size < n_fft * 4:
        return NoiseCalibration(calibrated=False, sample_rate=sample_rate)

    # Remove DC offset
    x = x - float(np.mean(x))

    # 1. Robust noise floor (median RMS across 50 ms windows)
    win_len = max(int(sample_rate * 0.05), 256)
    n_wins = x.size // win_len
    if n_wins >= 3:
        frames = x[: n_wins * win_len].reshape(n_wins, win_len)
        rms_vals = np.sqrt(np.mean(frames * frames, axis=1) + 1e-14)
        median_rms = float(np.median(rms_vals))
        # Keep only quiet frames (<= 2.2x median) to reject transient coughs/mouse clicks
        quiet_mask = rms_vals <= median_rms * 2.2
        quiet_audio = frames[quiet_mask].reshape(-1) if np.any(quiet_mask) else x
    else:
        median_rms = float(np.sqrt(np.mean(x * x) + 1e-14))
        quiet_audio = x

    noise_floor_db = max(20.0 * math.log10(max(median_rms, 1e-7)), -96.0)

    # 2. Average 512-pt Hann FFT magnitude for SpectralPreCleaner
    hop = n_fft // 2
    hann = np.hanning(n_fft)
    mags = []
    for start in range(0, quiet_audio.size - n_fft + 1, hop):
        seg = quiet_audio[start : start + n_fft] * hann
        mags.append(np.abs(np.fft.rfft(seg)))
    if mags:
        # 65th percentile gives slightly conservative stationary noise ceiling
        spectral_mag = np.percentile(np.vstack(mags), 65, axis=0)
    else:
        spectral_mag = np.zeros(n_fft // 2 + 1, dtype=np.float64)

    # 3. High-resolution Welch PSD for tonal hum/fan peaks (48 Hz - 4500 Hz)
    nperseg = min(8192, quiet_audio.size)
    freqs, psd = signal.welch(quiet_audio, fs=sample_rate, nperseg=nperseg, noverlap=nperseg // 2)
    psd_db = 10.0 * np.log10(psd + 1e-16)
    # Local smooth floor via median filter (~240 Hz wide window)
    baseline_db = ndimage.median_filter(psd_db, size=41, mode="nearest")
    excess_db = psd_db - baseline_db

    # Detect peaks across the full spectrum first (so 50-60 Hz isn't clipped at array edge),
    # then retain peaks within the mains hum & fan whine band (48 Hz - 4500 Hz).
    peaks, props = signal.find_peaks(excess_db, height=peak_prominence_db, distance=4)
    notch_freqs: list[float] = []
    if peaks.size > 0:
        valid = [i for i in range(peaks.size) if 48.0 <= freqs[peaks[i]] <= 4500.0]
        valid.sort(key=lambda i: float(props["peak_heights"][i]), reverse=True)
        for i in valid:
            freq = float(freqs[peaks[i]])
            # Avoid stacking notches closer than 18 Hz
            if all(abs(freq - existing) >= 18.0 for existing in notch_freqs):
                notch_freqs.append(round(freq, 1))
            if len(notch_freqs) >= max_notches:
                break
        notch_freqs.sort()

    return NoiseCalibration(
        calibrated=True,
        calibrated_at=datetime.datetime.now().isoformat(timespec="seconds"),
        noise_floor_db=round(noise_floor_db, 1),
        notch_freqs_hz=notch_freqs,
        spectral_noise_mag=[float(v) for v in spectral_mag],
        sample_rate=sample_rate,
    )
