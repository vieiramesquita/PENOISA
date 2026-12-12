"""Acoustic noise fingerprinting for personal microphone + room calibration."""

from __future__ import annotations

import datetime
import math

import numpy as np
from scipy import ndimage, signal

from penoisa.config import NoiseCalibration, VoiceprintCalibration


# 12 perceptual log-spaced vocal bands (100 Hz - 7500 Hz) shared by voice calibration & live EnvShield
VOICEPRINT_BAND_EDGES_HZ: tuple[float, ...] = tuple(
    float(f) for f in np.geomspace(100.0, 7500.0, 13)
)


def estimate_pitch_and_harmonicity(
    frame: np.ndarray,
    sample_rate: int = 48000,
    f_min: float = 75.0,
    f_max: float = 580.0,
) -> tuple[float, float]:
    """Fast FFT-autocorrelation pitch (F0 in Hz) and harmonicity (0..1) estimator (~0.06 ms).

    Uses 4x boxcar decimation (12 kHz effective rate) and first-strong-peak picking to avoid
    sub-harmonic octave errors while cleanly separating adult speech (85-280 Hz) from children's
    voices (280-550 Hz) and non-harmonic impacts/traffic (harmonicity < 0.40).
    """
    x = np.asarray(frame, dtype=np.float64).reshape(-1)
    decim = 4
    n_dec = x.size // decim
    if n_dec < 64:
        return 0.0, 0.0
    xd = x[: n_dec * decim].reshape(n_dec, decim).mean(axis=1)
    xd = xd - float(np.mean(xd))
    energy = float(np.dot(xd, xd))
    if energy < 1e-10:
        return 0.0, 0.0

    sr_eff = sample_rate / decim
    n_fft = 1 << int(math.ceil(math.log2(n_dec * 2)))
    spec = np.fft.rfft(xd, n=n_fft)
    acf = np.fft.irfft(spec.real * spec.real + spec.imag * spec.imag, n=n_fft)[:n_dec]
    acf = acf / (acf[0] + 1e-12)

    lag_min = max(int(sr_eff / f_max), 8)
    lag_max = min(int(sr_eff / f_min), n_dec - 2)
    if lag_max <= lag_min + 2:
        return 0.0, 0.0

    region = acf[lag_min : lag_max + 1]
    peak_val = float(np.max(region))
    if peak_val <= 0.15:
        return 0.0, max(0.0, peak_val)

    # First-strong-peak rule (prevents half-frequency octave jumps!)
    thresh = max(peak_val * 0.86, 0.35)
    best_rel = int(np.argmax(region))
    for i in range(1, region.size - 1):
        if region[i] >= thresh and region[i] >= region[i - 1] and region[i] >= region[i + 1]:
            best_rel = i
            break

    lag = lag_min + best_rel
    # Parabolic interpolation for sub-sample pitch accuracy
    if 1 <= lag < n_dec - 1:
        y0, y1, y2 = float(acf[lag - 1]), float(acf[lag]), float(acf[lag + 1])
        denom = 2.0 * (y0 - 2.0 * y1 + y2)
        if abs(denom) > 1e-9:
            delta = float(np.clip((y0 - y2) / denom, -0.5, 0.5))
        else:
            delta = 0.0
        true_lag = lag + delta
    else:
        true_lag = float(lag)

    f0_hz = float(sr_eff / max(true_lag, 1.0))
    return f0_hz, float(np.clip(peak_val, 0.0, 1.0))


def compute_voiceprint_vector(frame: np.ndarray, sample_rate: int = 48000, n_fft: int = 512) -> np.ndarray:
    """Compute volume-invariant 12-band normalized log-spectral voiceprint vector."""
    x = np.asarray(frame, dtype=np.float64).reshape(-1)
    if x.size < n_fft:
        buf = np.zeros(n_fft, dtype=np.float64)
        buf[: x.size] = x
    else:
        buf = x[-n_fft:]
    win = np.hanning(n_fft)
    spec = np.fft.rfft(buf * win)
    pow_spec = spec.real * spec.real + spec.imag * spec.imag + 1e-12
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sample_rate)

    bands = np.zeros(12, dtype=np.float64)
    for i in range(12):
        lo, hi = VOICEPRINT_BAND_EDGES_HZ[i], VOICEPRINT_BAND_EDGES_HZ[i + 1]
        mask = (freqs >= lo) & (freqs < hi)
        if np.any(mask):
            bands[i] = float(np.mean(pow_spec[mask]))
        else:
            idx = int(np.argmin(np.abs(freqs - math.sqrt(lo * hi))))
            bands[i] = float(pow_spec[idx])

    v_db = 10.0 * np.log10(bands + 1e-12)
    v_centered = v_db - float(np.mean(v_db))
    norm = float(np.linalg.norm(v_centered)) + 1e-6
    return v_centered / norm


def analyze_user_voice(audio: np.ndarray, sample_rate: int = 48000) -> VoiceprintCalibration:
    """Learn the primary speaker's pitch (F0), vocal loudness, and 12-band spectral voiceprint
    from ~3-5 seconds of natural speaking (rejects silent pauses and non-voiced transients).
    """
    x = np.asarray(audio, dtype=np.float64).reshape(-1)
    win_len = 1024  # ~21.3 ms
    hop = 512
    if x.size < win_len * 4:
        return VoiceprintCalibration(calibrated=False)

    x = x - float(np.mean(x))
    f0_vals: list[float] = []
    rms_dbs: list[float] = []
    vecs: list[np.ndarray] = []
    low_mid_ratios: list[float] = []

    low_sos = signal.butter(2, [95.0, 260.0], btype="bandpass", fs=sample_rate, output="sos")
    mid_sos = signal.butter(2, [350.0, 1400.0], btype="bandpass", fs=sample_rate, output="sos")
    low_sig = signal.sosfilt(low_sos, x)
    mid_sig = signal.sosfilt(mid_sos, x)

    # First pass: estimate active speech threshold from top 75th percentile energy
    frame_rms = []
    for start in range(0, x.size - win_len + 1, hop):
        seg = x[start : start + win_len]
        frame_rms.append(float(np.sqrt(np.mean(seg * seg) + 1e-14)))
    if not frame_rms:
        return VoiceprintCalibration(calibrated=False)
    active_thresh = max(float(np.percentile(frame_rms, 70)) * 0.35, 0.008)

    for start in range(0, x.size - win_len + 1, hop):
        seg = x[start : start + win_len]
        rms = float(np.sqrt(np.mean(seg * seg) + 1e-14))
        if rms < active_thresh:
            continue
        f0, harm = estimate_pitch_and_harmonicity(seg, sample_rate=sample_rate)
        if harm >= 0.45 and 75.0 <= f0 <= 520.0:
            f0_vals.append(f0)
            rms_dbs.append(20.0 * math.log10(max(rms, 1e-7)))
            vecs.append(compute_voiceprint_vector(seg, sample_rate=sample_rate))
            lr = float(np.sqrt(np.mean(low_sig[start : start + win_len] ** 2) + 1e-14))
            mr = float(np.sqrt(np.mean(mid_sig[start : start + win_len] ** 2) + 1e-14))
            low_mid_ratios.append(lr / (mr + 1e-6))

    if len(f0_vals) < 8:
        return VoiceprintCalibration(calibrated=False)

    f0_arr = np.asarray(f0_vals, dtype=np.float64)
    med_f0 = float(np.median(f0_arr))
    # Reject octave outliers outside ±40% of median F0
    inliers = f0_arr[(f0_arr >= med_f0 * 0.62) & (f0_arr <= med_f0 * 1.48)]
    if inliers.size >= 5:
        med_f0 = float(np.median(inliers))
        std_f0 = float(np.clip(np.std(inliers), 14.0, 55.0))
    else:
        std_f0 = 28.0

    mean_vec = np.mean(np.vstack(vecs), axis=0)
    mean_vec = mean_vec / (float(np.linalg.norm(mean_vec)) + 1e-6)

    return VoiceprintCalibration(
        calibrated=True,
        calibrated_at=datetime.datetime.now().isoformat(timespec="seconds"),
        f0_hz=round(med_f0, 1),
        f0_std_hz=round(std_f0, 1),
        speech_rms_db=round(float(np.median(rms_dbs)), 1),
        low_mid_ratio=round(float(np.median(low_mid_ratios)), 3),
        spectral_profile=[round(float(v), 5) for v in mean_vec],
    )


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
