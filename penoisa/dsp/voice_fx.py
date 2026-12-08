"""Real-time creative voice modulation effects (Radio, Robot, Cyborg, Megaphone, Studio, Telephone)."""

from __future__ import annotations

import math
import numpy as np
from scipy import signal

from penoisa.config import VoiceFXSettings


class _RealtimePitchShifter:
    """Low-latency dual-tap modulated delay-line pitch shifter (zero silent priming, 48 kHz native).

    Uses two 180-degree out-of-phase Hann-windowed read taps with constant-power crossfade
    (sin^2 + cos^2 == 1) and linear interpolation over a circular buffer.
    """

    def __init__(self, sample_rate: int = 48000, window_ms: float = 32.0) -> None:
        self.sample_rate = sample_rate
        self.win_len = max(int(sample_rate * window_ms / 1000.0), 512)
        self.buf_len = self.win_len * 2
        self._buf = np.zeros(self.buf_len, dtype=np.float64)
        self._write_pos = 0
        self._phase = 0.0

    def reset(self) -> None:
        self._buf.fill(0.0)
        self._write_pos = 0
        self._phase = 0.0

    def process(self, x: np.ndarray, semitones: float) -> np.ndarray:
        n = x.size
        if n == 0 or abs(semitones) < 0.05:
            return x

        ratio = 2.0 ** (float(np.clip(semitones, -12.0, 12.0)) / 12.0)
        # Write incoming block into circular buffer
        w_indices = (self._write_pos + np.arange(n, dtype=np.int64)) % self.buf_len
        self._buf[w_indices] = x

        # Phase advances so read pointer moves at `ratio` samples per output sample
        dphase = (1.0 - ratio) / float(self.win_len)
        steps = np.arange(1, n + 1, dtype=np.float64)
        p1 = (self._phase + dphase * steps) % 1.0
        p2 = (p1 + 0.5) % 1.0
        self._phase = float(p1[-1])

        # Delay behind current write pointer for each tap (always >= 1 sample)
        delay1 = 1.0 + p1 * (self.win_len - 2)
        delay2 = 1.0 + p2 * (self.win_len - 2)

        w_abs = self._write_pos + np.arange(n, dtype=np.float64)
        pos1 = (w_abs - delay1) % self.buf_len
        pos2 = (w_abs - delay2) % self.buf_len

        i1 = pos1.astype(np.int64)
        f1 = pos1 - i1
        s1 = (1.0 - f1) * self._buf[i1] + f1 * self._buf[(i1 + 1) % self.buf_len]

        i2 = pos2.astype(np.int64)
        f2 = pos2 - i2
        s2 = (1.0 - f2) * self._buf[i2] + f2 * self._buf[(i2 + 1) % self.buf_len]

        # Constant-power Hann crossfade: sin^2(pi*p1) + sin^2(pi*(p1+0.5)) == 1.0
        g1 = np.sin(math.pi * p1) ** 2
        g2 = 1.0 - g1

        self._write_pos = int((self._write_pos + n) % self.buf_len)
        return g1 * s1 + g2 * s2


class VoiceFXProcessor:
    """Stateful low-latency voice modulation processor for mono 48 kHz streams."""

    def __init__(self, sample_rate: int = 48000) -> None:
        self.sample_rate = sample_rate

        # Radio / Walkie-Talkie bandpass (320 Hz - 2950 Hz) + noise shaper
        self._radio_sos = signal.butter(
            4, [320.0, 2950.0], btype="bandpass", fs=sample_rate, output="sos"
        )
        self._radio_zi = np.zeros((self._radio_sos.shape[0], 2), dtype=np.float64)
        self._static_sos = signal.butter(
            2, [900.0, 4200.0], btype="bandpass", fs=sample_rate, output="sos"
        )
        self._static_zi = np.zeros((self._static_sos.shape[0], 2), dtype=np.float64)

        # Telephone bandpass (300 Hz - 3400 Hz)
        self._phone_sos = signal.butter(
            3, [300.0, 3400.0], btype="bandpass", fs=sample_rate, output="sos"
        )
        self._phone_zi = np.zeros((self._phone_sos.shape[0], 2), dtype=np.float64)

        # Megaphone bandpass + resonant midrange nasal hump
        self._mega_sos = signal.butter(
            3, [520.0, 2700.0], btype="bandpass", fs=sample_rate, output="sos"
        )
        self._mega_zi = np.zeros((self._mega_sos.shape[0], 2), dtype=np.float64)

        # Studio exciter high-band filter
        self._exciter_sos = signal.butter(
            2, 3200.0, btype="highpass", fs=sample_rate, output="sos"
        )
        self._exciter_zi = np.zeros((self._exciter_sos.shape[0], 2), dtype=np.float64)

        # Robot ring-mod oscillator phase & dual comb-filter ring buffers
        self._ring_phase: float = 0.0
        self._comb_len_1 = max(int(sample_rate * 0.0068), 32)  # ~147 Hz metallic resonance
        self._comb_len_2 = max(int(sample_rate * 0.0113), 48)  # ~88 Hz metallic resonance
        self._comb_buf_1 = np.zeros(self._comb_len_1, dtype=np.float64)
        self._comb_buf_2 = np.zeros(self._comb_len_2, dtype=np.float64)
        self._comb_pos_1 = 0
        self._comb_pos_2 = 0

        # Radio PTT / Roger Beep state machine
        self._talking = False
        self._silence_samples = 0
        self._speech_samples = 0
        self._beep_samples_left = 0
        self._beep_total_samples = int(sample_rate * 0.115)  # 115 ms dual-tone roger beep
        self._beep_phase = 0.0

        # Low-latency real-time pitch shifter (zero silent priming)
        self._pitch_shifter = _RealtimePitchShifter(sample_rate=sample_rate, window_ms=32.0)

        self._rng = np.random.default_rng(42)

    def reset(self) -> None:
        self._radio_zi.fill(0.0)
        self._static_zi.fill(0.0)
        self._phone_zi.fill(0.0)
        self._mega_zi.fill(0.0)
        self._exciter_zi.fill(0.0)
        self._ring_phase = 0.0
        self._comb_buf_1.fill(0.0)
        self._comb_buf_2.fill(0.0)
        self._comb_pos_1 = 0
        self._comb_pos_2 = 0
        self._talking = False
        self._silence_samples = 0
        self._speech_samples = 0
        self._beep_samples_left = 0
        self._beep_phase = 0.0
        self._pitch_shifter.reset()

    def _apply_pitch_shift(self, x: np.ndarray, semitones: float) -> np.ndarray:
        if x.size == 0 or abs(semitones) < 0.05:
            return x
        return self._pitch_shifter.process(x, semitones)

    def _apply_comb_metallic(self, x: np.ndarray, amount: float) -> np.ndarray:
        """Vectorized block comb filter with two short metallic delay lines."""
        if amount <= 0.01:
            return x
        fb = 0.35 + 0.35 * amount
        n = x.size

        # Comb 1
        out1 = np.empty(n, dtype=np.float64)
        buf1 = self._comb_buf_1
        L1 = self._comb_len_1
        pos1 = self._comb_pos_1
        for i in range(n):
            delayed = buf1[pos1]
            v = x[i] + fb * delayed
            buf1[pos1] = v
            out1[i] = delayed
            pos1 += 1
            if pos1 == L1:
                pos1 = 0
        self._comb_pos_1 = pos1

        # Comb 2
        out2 = np.empty(n, dtype=np.float64)
        buf2 = self._comb_buf_2
        L2 = self._comb_len_2
        pos2 = self._comb_pos_2
        for i in range(n):
            delayed = buf2[pos2]
            v = x[i] + (fb * 0.85) * delayed
            buf2[pos2] = v
            out2[i] = delayed
            pos2 += 1
            if pos2 == L2:
                pos2 = 0
        self._comb_pos_2 = pos2

        comb = 0.5 * (out1 + out2)
        return (1.0 - 0.55 * amount) * x + (0.55 * amount) * comb

    def _generate_roger_beep(self, n: int) -> np.ndarray:
        """Classic two-tone aviation/walkie-talkie roger beep."""
        out = np.zeros(n, dtype=np.float64)
        if self._beep_samples_left <= 0:
            return out

        count = min(n, self._beep_samples_left)
        elapsed_start = self._beep_total_samples - self._beep_samples_left
        idx = np.arange(count, dtype=np.float64) + elapsed_start
        half = self._beep_total_samples * 0.52

        # Step from 1760 Hz to 1320 Hz halfway through
        freqs = np.where(idx < half, 1760.0, 1320.0)
        dphase = 2.0 * math.pi * freqs / self.sample_rate
        phases = self._beep_phase + np.cumsum(dphase)
        self._beep_phase = float(phases[-1] % (2.0 * math.pi))

        # Smooth cosine fade-in/out envelope
        env = np.ones(count, dtype=np.float64)
        fade = max(int(self.sample_rate * 0.008), 1)
        env = np.minimum(env, idx / fade)
        env = np.minimum(env, (self._beep_total_samples - idx) / fade)
        env = np.clip(env, 0.0, 1.0)

        out[:count] = 0.22 * env * np.sin(phases)
        self._beep_samples_left -= count
        return out

    def _process_radio(self, x: np.ndarray, cfg: VoiceFXSettings) -> np.ndarray:
        n = x.size
        rms = float(np.sqrt(np.mean(x * x) + 1e-12))

        # Voice activity detection for roger beep trigger
        if rms > 0.022:
            self._talking = True
            self._speech_samples += n
            self._silence_samples = 0
        else:
            if self._talking:
                self._silence_samples += n
                # Trigger roger beep after 240 ms of silence following >= 220 ms of speech
                if self._silence_samples >= int(self.sample_rate * 0.24):
                    if cfg.radio_roger_beep and self._speech_samples >= int(self.sample_rate * 0.22):
                        self._beep_samples_left = self._beep_total_samples
                        self._beep_phase = 0.0
                    self._talking = False
                    self._speech_samples = 0
                    self._silence_samples = 0

        # 1. Pre-emphasis + asymmetric transistor saturation
        drive = 1.5 + 8.5 * cfg.radio_drive
        sat = np.tanh(x * drive + 0.08 * cfg.radio_drive) - np.tanh(0.08 * cfg.radio_drive)
        sat = sat / max(math.tanh(drive * 0.65), 0.35)

        # 2. Strict communications bandpass (320-2950 Hz)
        y, self._radio_zi = signal.sosfilt(self._radio_sos, sat, zi=self._radio_zi)

        # 3. Modulated radio static + subtle background hiss
        if cfg.radio_static > 0.005:
            white = self._rng.standard_normal(n)
            crackle = (self._rng.random(n) > 0.996).astype(np.float64) * self._rng.uniform(
                -1.8, 1.8, size=n
            )
            static, self._static_zi = signal.sosfilt(
                self._static_sos, white + crackle, zi=self._static_zi
            )
            # Static rises slightly while transmitting + soft floor
            activity = min(rms * 6.0, 1.0)
            y = y + static * (cfg.radio_static * (0.018 + 0.055 * activity))

        # 4. Roger beep
        if cfg.radio_roger_beep and self._beep_samples_left > 0:
            y = y + self._generate_roger_beep(n)

        return np.tanh(y * 1.15) * 0.9

    def _process_robot(self, x: np.ndarray, cfg: VoiceFXSettings, heavy_drive: bool = False) -> np.ndarray:
        n = x.size
        # 1. Continuous-phase carrier (fundamental + subtle 2nd harmonic for richer synth texture)
        omega = 2.0 * math.pi * cfg.robot_freq_hz / self.sample_rate
        phases = self._ring_phase + omega * np.arange(1, n + 1, dtype=np.float64)
        self._ring_phase = float(phases[-1] % (2.0 * math.pi))
        carrier = 0.78 * np.sin(phases) + 0.22 * np.sin(2.0 * phases)

        # Mix ring-modulated voice with dry vocal clarity so speech stays crisp and intelligible
        ring = x * carrier * 1.55
        blended = 0.68 * ring + 0.38 * x

        # 2. Dual short comb filters for metallic android resonance
        metallic = self._apply_comb_metallic(blended, cfg.robot_metallic)

        # 3. Optional cyborg saturation + soft limiting
        if heavy_drive:
            metallic = np.tanh(metallic * 2.2) * 0.92
        else:
            metallic = np.tanh(metallic * 1.35) * 0.92

        return metallic

    def _process_studio(self, x: np.ndarray) -> np.ndarray:
        """Warm broadcast harmonic exciter (adds subtle analog air & body)."""
        highs, self._exciter_zi = signal.sosfilt(self._exciter_sos, x, zi=self._exciter_zi)
        excited = np.tanh(highs * 2.4) * 0.14
        warmth = np.tanh(x * 1.25) * 0.95
        return warmth + excited

    def _process_megaphone(self, x: np.ndarray, cfg: VoiceFXSettings) -> np.ndarray:
        drive = 2.5 + 10.0 * cfg.radio_drive
        clipped = np.tanh(x * drive)
        y, self._mega_zi = signal.sosfilt(self._mega_sos, clipped, zi=self._mega_zi)
        return np.tanh(y * 1.6) * 0.88

    def _process_telephone(self, x: np.ndarray) -> np.ndarray:
        y, self._phone_zi = signal.sosfilt(self._phone_sos, x, zi=self._phone_zi)
        # Classic mu-law companding + coarse 8-bit quantization feel
        mu = 64.0
        comp = np.sign(y) * np.log1p(mu * np.abs(y)) / math.log1p(mu)
        quant = np.round(comp * 28.0) / 28.0
        exp = np.sign(quant) * (1.0 / mu) * ((1.0 + mu) ** np.abs(quant) - 1.0)
        return np.tanh(exp * 1.3) * 0.92

    def process(self, audio: np.ndarray, cfg: VoiceFXSettings) -> np.ndarray:
        if audio.size == 0:
            return audio

        dry = audio.astype(np.float64, copy=False)
        mode = cfg.mode

        # Optional pitch shift works in any mode (and automatically in cyborg)
        x = dry
        if abs(cfg.pitch_semitones) >= 0.05:
            x = self._apply_pitch_shift(x, cfg.pitch_semitones)

        if mode == "clean":
            wet = x
        elif mode == "studio":
            wet = self._process_studio(x)
        elif mode == "radio":
            wet = self._process_radio(x, cfg)
        elif mode == "robot":
            wet = self._process_robot(x, cfg, heavy_drive=False)
        elif mode == "cyborg":
            wet = self._process_robot(x, cfg, heavy_drive=True)
        elif mode == "megaphone":
            wet = self._process_megaphone(x, cfg)
        elif mode == "telephone":
            wet = self._process_telephone(x)
        else:
            wet = x

        mix = float(np.clip(cfg.mix, 0.0, 1.0))
        if mode == "clean" and abs(cfg.pitch_semitones) < 0.05:
            out = dry
        else:
            out = (1.0 - mix) * dry + mix * wet

        return np.clip(out, -1.0, 1.0).astype(np.float32, copy=False)
