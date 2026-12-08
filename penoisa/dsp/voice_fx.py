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

        # Anime Kawaii formant-brightening filter bank (cuts male chest, lifts bright breathy presence)
        from penoisa.dsp.voice_chain import (
            _biquad_highshelf_sos,
            _biquad_peaking_sos,
        )
        self._anime_sos = np.vstack([
            signal.butter(2, 210.0, btype="highpass", fs=sample_rate, output="sos"),
            _biquad_peaking_sos(280.0, -5.5, 0.9, sample_rate),
            _biquad_peaking_sos(3100.0, 4.2, 1.1, sample_rate),
            _biquad_peaking_sos(6500.0, 4.8, 1.3, sample_rate),
            _biquad_highshelf_sos(10500.0, 3.0, 0.75, sample_rate),
        ])
        self._anime_zi = np.zeros((self._anime_sos.shape[0], 2), dtype=np.float64)
        # Gentle stereo/mono shimmer delay (14 ms modulated chorus for sweet anime voice sparkle)
        self._anime_chorus_len = int(sample_rate * 0.030)
        self._anime_chorus_buf = np.zeros(self._anime_chorus_len, dtype=np.float64)
        self._anime_chorus_pos = 0
        self._anime_lfo_phase = 0.0

        # Demon Boss dark cavernous short reverb + sub-octave pitch shifter
        self._demon_pitch_sub = _RealtimePitchShifter(sample_rate=sample_rate, window_ms=38.0)
        self._demon_d1_len = int(sample_rate * 0.029)
        self._demon_d2_len = int(sample_rate * 0.047)
        self._demon_d1 = np.zeros(self._demon_d1_len, dtype=np.float64)
        self._demon_d2 = np.zeros(self._demon_d2_len, dtype=np.float64)
        self._demon_p1 = 0
        self._demon_p2 = 0
        self._demon_lp_sos = signal.butter(2, 2400.0, btype="lowpass", fs=sample_rate, output="sos")
        self._demon_lp_zi = np.zeros((self._demon_lp_sos.shape[0], 2), dtype=np.float64)

        # Apollo / Astronaut NASA communications bandpass + helmet micro-reverb + Quindar tone (2525 Hz)
        self._space_sos = signal.butter(
            4, [380.0, 2650.0], btype="bandpass", fs=sample_rate, output="sos"
        )
        self._space_zi = np.zeros((self._space_sos.shape[0], 2), dtype=np.float64)
        self._helmet_len = int(sample_rate * 0.017)
        self._helmet_buf = np.zeros(self._helmet_len, dtype=np.float64)
        self._helmet_pos = 0

        # Cave / Epic Echo multi-tap canyon delay (145 ms, 285 ms, 430 ms) + progressive lowpass damping
        self._cave_len = int(sample_rate * 0.480)
        self._cave_buf = np.zeros(self._cave_len, dtype=np.float64)
        self._cave_pos = 0
        self._cave_lp_sos = signal.butter(2, 3000.0, btype="lowpass", fs=sample_rate, output="sos")
        self._cave_lp_zi = np.zeros((self._cave_lp_sos.shape[0], 2), dtype=np.float64)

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
        self._anime_zi.fill(0.0)
        self._anime_chorus_buf.fill(0.0)
        self._anime_chorus_pos = 0
        self._anime_lfo_phase = 0.0
        self._demon_pitch_sub.reset()
        self._demon_d1.fill(0.0)
        self._demon_d2.fill(0.0)
        self._demon_p1 = 0
        self._demon_p2 = 0
        self._demon_lp_zi.fill(0.0)
        self._space_zi.fill(0.0)
        self._helmet_buf.fill(0.0)
        self._helmet_pos = 0
        self._cave_buf.fill(0.0)
        self._cave_pos = 0
        self._cave_lp_zi.fill(0.0)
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

    def _process_anime(self, x: np.ndarray) -> np.ndarray:
        """Bright, sweet, airy anime-girl formant sculpting + subtle shimmer chorus.
        (Pitch shift +6.5 st is already applied before entering this stage.)
        """
        y, self._anime_zi = signal.sosfilt(self._anime_sos, x, zi=self._anime_zi)
        n = y.size
        # Write into chorus ring buffer and read with gentle 2.5 Hz LFO modulation (~11-15 ms)
        buf = self._anime_chorus_buf
        L = self._anime_chorus_len
        w_idx = (self._anime_chorus_pos + np.arange(n, dtype=np.int64)) % L
        buf[w_idx] = y

        lfo_step = 2.0 * math.pi * 2.5 / self.sample_rate
        lfo_ph = self._anime_lfo_phase + lfo_step * np.arange(1, n + 1, dtype=np.float64)
        self._anime_lfo_phase = float(lfo_ph[-1] % (2.0 * math.pi))
        delay = (0.013 + 0.0022 * np.sin(lfo_ph)) * self.sample_rate
        r_pos = (self._anime_chorus_pos + np.arange(n, dtype=np.float64) - delay) % L
        ri = r_pos.astype(np.int64)
        rf = r_pos - ri
        chorus = (1.0 - rf) * buf[ri] + rf * buf[(ri + 1) % L]
        self._anime_chorus_pos = int((self._anime_chorus_pos + n) % L)

        # Gentle silky saturation + shimmer blend
        out = 0.84 * y + 0.22 * chorus
        return np.tanh(out * 1.25) * 0.92

    def _process_demon(self, x: np.ndarray, dry: np.ndarray) -> np.ndarray:
        """Deep final-boss demonic voice: -6.5 st main + subtle -12 st sub-layer + dark cavern tail."""
        sub = self._demon_pitch_sub.process(dry, -11.5)
        layered = 0.78 * x + 0.35 * sub
        # Warm menacing saturation + dark lowpass
        dark = np.tanh(layered * 2.6) * 0.85
        dark, self._demon_lp_zi = signal.sosfilt(self._demon_lp_sos, dark, zi=self._demon_lp_zi)

        # Short dual-delay cavernous resonance
        n = dark.size
        out = np.empty(n, dtype=np.float64)
        b1, b2 = self._demon_d1, self._demon_d2
        l1, l2 = self._demon_d1_len, self._demon_d2_len
        p1, p2 = self._demon_p1, self._demon_p2
        for i in range(n):
            d1 = b1[p1]
            d2 = b2[p2]
            b1[p1] = dark[i] + 0.42 * d2
            b2[p2] = dark[i] + 0.38 * d1
            out[i] = dark[i] + 0.32 * (d1 + d2)
            p1 = p1 + 1 if p1 + 1 < l1 else 0
            p2 = p2 + 1 if p2 + 1 < l2 else 0
        self._demon_p1, self._demon_p2 = p1, p2
        return np.tanh(out * 1.15) * 0.92

    def _generate_quindar_beep(self, n: int) -> np.ndarray:
        """Classic NASA Apollo Quindar tone (2475 Hz clean sine beep for ~140 ms)."""
        out = np.zeros(n, dtype=np.float64)
        if self._beep_samples_left <= 0:
            return out
        count = min(n, self._beep_samples_left)
        elapsed_start = self._beep_total_samples - self._beep_samples_left
        idx = np.arange(count, dtype=np.float64) + elapsed_start
        dphase = 2.0 * math.pi * 2475.0 / self.sample_rate
        phases = self._beep_phase + dphase * np.arange(1, count + 1, dtype=np.float64)
        self._beep_phase = float(phases[-1] % (2.0 * math.pi))
        fade = max(int(self.sample_rate * 0.008), 1)
        env = np.clip(np.minimum(idx / fade, (self._beep_total_samples - idx) / fade), 0.0, 1.0)
        out[:count] = 0.20 * env * np.sin(phases)
        self._beep_samples_left -= count
        return out

    def _process_space(self, x: np.ndarray, cfg: VoiceFXSettings) -> np.ndarray:
        """NASA Apollo astronaut voice: helmet resonance + comms bandpass + cosmic hiss + Quindar beep."""
        n = x.size
        rms = float(np.sqrt(np.mean(x * x) + 1e-12))
        if rms > 0.022:
            self._talking = True
            self._speech_samples += n
            self._silence_samples = 0
        elif self._talking:
            self._silence_samples += n
            if self._silence_samples >= int(self.sample_rate * 0.26):
                if cfg.radio_roger_beep and self._speech_samples >= int(self.sample_rate * 0.22):
                    self._beep_samples_left = int(self.sample_rate * 0.140)
                    self._beep_total_samples = self._beep_samples_left
                    self._beep_phase = 0.0
                self._talking = False
                self._speech_samples = 0
                self._silence_samples = 0

        # Subtle hollow helmet resonance (17 ms short comb)
        hb = self._helmet_buf
        hl = self._helmet_len
        hp = self._helmet_pos
        helm = np.empty(n, dtype=np.float64)
        for i in range(n):
            d = hb[hp]
            hb[hp] = x[i] + 0.34 * d
            helm[i] = 0.78 * x[i] + 0.34 * d
            hp = hp + 1 if hp + 1 < hl else 0
        self._helmet_pos = hp

        sat = np.tanh(helm * 2.4) * 0.85
        y, self._space_zi = signal.sosfilt(self._space_sos, sat, zi=self._space_zi)

        if cfg.radio_static > 0.005:
            white = self._rng.standard_normal(n)
            static, self._static_zi = signal.sosfilt(self._static_sos, white, zi=self._static_zi)
            y = y + static * (cfg.radio_static * 0.028)

        if cfg.radio_roger_beep and self._beep_samples_left > 0:
            y = y + self._generate_quindar_beep(n)

        return np.tanh(y * 1.2) * 0.92

    def _process_cave(self, x: np.ndarray) -> np.ndarray:
        """Epic canyon / stadium multi-tap echo (145 ms, 285 ms, 430 ms) with damped lowpass tail."""
        n = x.size
        buf = self._cave_buf
        L = self._cave_len
        pos = self._cave_pos
        t1 = int(self.sample_rate * 0.145)
        t2 = int(self.sample_rate * 0.285)
        t3 = int(self.sample_rate * 0.430)

        wet = np.empty(n, dtype=np.float64)
        for i in range(n):
            e1 = buf[(pos - t1) % L]
            e2 = buf[(pos - t2) % L]
            e3 = buf[(pos - t3) % L]
            echo = 0.48 * e1 + 0.32 * e2 + 0.20 * e3
            buf[pos] = x[i] + 0.28 * e1
            wet[i] = echo
            pos = pos + 1 if pos + 1 < L else 0
        self._cave_pos = pos

        wet, self._cave_lp_zi = signal.sosfilt(self._cave_lp_sos, wet, zi=self._cave_lp_zi)
        return np.tanh((x + 0.72 * wet) * 1.05) * 0.94

    def process(self, audio: np.ndarray, cfg: VoiceFXSettings) -> np.ndarray:
        if audio.size == 0:
            return audio

        dry = audio.astype(np.float64, copy=False)
        mode = cfg.mode

        # Optional pitch shift works in any mode (and automatically in cyborg, anime, demon)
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
        elif mode == "anime":
            wet = self._process_anime(x)
        elif mode == "demon":
            wet = self._process_demon(x, dry)
        elif mode == "space":
            wet = self._process_space(x, cfg)
        elif mode == "cave":
            wet = self._process_cave(x)
        else:
            wet = x

        mix = float(np.clip(cfg.mix, 0.0, 1.0))
        if mode == "clean" and abs(cfg.pitch_semitones) < 0.05:
            out = dry
        else:
            out = (1.0 - mix) * dry + mix * wet

        return np.clip(out, -1.0, 1.0).astype(np.float32, copy=False)
