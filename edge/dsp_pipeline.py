"""On-device <95ms real-time streaming audio pipeline for Khadas Edge2.

Built-in Base Slots + Cloud Custom Slot:
1. `gender_swap`   : Natural pitch (+5.5st) + chest-cut / breath-presence formant EQ
2. `frost_deathlord`: Lich King (-3.5st + sub-octave harmonic layer + metallic helm EQ + cold plate)
3. `goblin`        : Sly pinched-throat Goblin (+6.5st + 2.2kHz nasal peak + gritty saturation + B-Box)
4. `pop_harmony`   : Luxury Pop Singer — real-time F0 tracker + C-major scale Auto-Tune snap
                     + 3-voice Pop Harmony (+0st lead, +4st major 3rd, +7st 5th) + concert delay/reverb
5. `custom_forged` : 20s voiceprint -> Cloud ElevenLabs/4090 fast fine-tuned RVC + real laugh bank
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Dict, Optional

import numpy as np


@dataclass
class VoiceSlot:
    slot_id: str
    name: str
    pitch_semitones: float = 0.0
    sub_octave_mix: float = 0.0
    harmony_mix: float = 0.0  # >0 enables Auto-Tune + major 3rd/5th Pop harmony
    nasal_peak_hz: float = 0.0
    chest_cut_hz: float = 95.0
    reverb_wet: float = 0.08
    transient_boost: float = 1.0
    onnx_model_path: Optional[str] = None
    laugh_clips: Dict[str, np.ndarray] = field(default_factory=dict)


DEFAULT_SLOTS: Dict[str, VoiceSlot] = {
    "gender_swap": VoiceSlot(
        slot_id="gender_swap",
        name="性别转换 (男⇄女自然变声)",
        pitch_semitones=5.2,
        chest_cut_hz=230.0,
        reverb_wet=0.10,
        transient_boost=1.05,
    ),
    "frost_deathlord": VoiceSlot(
        slot_id="frost_deathlord",
        name="巫妖王 (Frost Deathlord)",
        pitch_semitones=-3.5,
        sub_octave_mix=0.34,
        chest_cut_hz=70.0,
        reverb_wet=0.30,
        transient_boost=1.15,
    ),
    "goblin": VoiceSlot(
        slot_id="goblin",
        name="地精 (Goblin / B-Box)",
        pitch_semitones=7.5,
        nasal_peak_hz=2450.0,
        chest_cut_hz=330.0,
        reverb_wet=0.04,
        transient_boost=1.65,
    ),
    "pop_harmony": VoiceSlot(
        slot_id="pop_harmony",
        name="豪华和声 Pop 歌手 (Auto-Tune)",
        pitch_semitones=0.0,
        harmony_mix=0.72,
        chest_cut_hz=120.0,
        reverb_wet=0.28,
        transient_boost=1.10,
    ),
    "custom_forged": VoiceSlot(
        slot_id="custom_forged",
        name="云端定制声线 (20s 采声)",
        pitch_semitones=0.0,
        reverb_wet=0.12,
        transient_boost=1.10,
    ),
}


def _biquad_highpass_coeffs(cutoff_hz: float, sample_rate: int) -> tuple[np.ndarray, np.ndarray]:
    w0 = 2.0 * math.pi * cutoff_hz / sample_rate
    cos_w0 = math.cos(w0)
    alpha = math.sin(w0) / math.sqrt(2.0)
    a0 = 1.0 + alpha
    b = np.array([(1.0 + cos_w0) * 0.5 / a0, -(1.0 + cos_w0) / a0, (1.0 + cos_w0) * 0.5 / a0], dtype=np.float64)
    a = np.array([1.0, -2.0 * cos_w0 / a0, (1.0 - alpha) / a0], dtype=np.float64)
    return b, a


def _biquad_peaking_coeffs(center_hz: float, q: float, gain_db: float, sample_rate: int) -> tuple[np.ndarray, np.ndarray]:
    A = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * math.pi * center_hz / sample_rate
    alpha = math.sin(w0) / (2.0 * q)
    cos_w0 = math.cos(w0)
    a0 = 1.0 + alpha / A
    b = np.array([1.0 + alpha * A, -2.0 * cos_w0, 1.0 - alpha * A], dtype=np.float64) / a0
    a = np.array([1.0, -2.0 * cos_w0 / a0, (1.0 - alpha / A) / a0], dtype=np.float64)
    return b, a


def _biquad_filter(x: np.ndarray, b: np.ndarray, a: np.ndarray, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    try:
        from scipy.signal import lfilter
        y, zf = lfilter(b, a, x, zi=z)
        return y.astype(np.float32), zf
    except ImportError:
        y = np.empty_like(x, dtype=np.float32)
        z0, z1 = float(z[0]), float(z[1])
        b0, b1, b2 = float(b[0]), float(b[1]), float(b[2])
        a1, a2 = float(a[1]), float(a[2])
        for i in range(len(x)):
            xi = float(x[i])
            yi = b0 * xi + z0
            z0 = b1 * xi - a1 * yi + z1
            z1 = b2 * xi - a2 * yi
            y[i] = yi
        return y, np.array([z0, z1], dtype=np.float64)


class BBoxTransientDetector:
    """2ms fast-vs-slow envelope transient detector + >4.5kHz high-pass isolator."""

    def __init__(self, sample_rate: int = 48000, align_delay_samples: int = 0) -> None:
        self.sr = sample_rate
        self._hp_b, self._hp_a = _biquad_highpass_coeffs(4500.0, sample_rate)
        self._hp_zi = np.zeros(2, dtype=np.float64)
        self._fast_env = 0.0
        self._slow_env = 1e-4
        self._delay_line: deque[float] = deque(
            [0.0] * max(0, align_delay_samples),
            maxlen=max(1, align_delay_samples) if align_delay_samples > 0 else None,
        )
        self._align_delay = align_delay_samples

    def process(self, x: np.ndarray) -> tuple[np.ndarray, float]:
        hp, self._hp_zi = _biquad_filter(x, self._hp_b, self._hp_a, self._hp_zi)
        abs_hp = np.abs(hp)
        blk_peak = float(np.max(abs_hp)) if len(abs_hp) else 0.0
        blk_mean = float(np.mean(abs_hp)) if len(abs_hp) else 0.0
        self._fast_env = 0.35 * self._fast_env + 0.65 * blk_peak
        self._slow_env = 0.88 * self._slow_env + 0.12 * max(blk_mean, 1e-5)
        crest = self._fast_env / max(self._slow_env, 1e-4)
        gate = float(np.clip((crest - 2.4) / 3.0, 0.0, 1.0)) if blk_peak > 0.008 else 0.0
        transient_band = (hp * gate).astype(np.float32)

        if self._align_delay <= 0:
            return transient_band, gate

        out = np.empty_like(transient_band)
        for i, sample in enumerate(transient_band):
            out[i] = self._delay_line[0]
            self._delay_line.append(float(sample))
        return out, gate


class IcOocCrossfader:
    """15ms click-free equal-power crossfader between IC (Character) and OOC (Clean Player)."""

    def __init__(self, sample_rate: int = 48000, fade_ms: float = 15.0) -> None:
        self._step = 1.0 / max(1, int(sample_rate * fade_ms / 1000.0))
        self._ic_pos = 1.0
        self.target_ic = True

    def mix(self, ic_audio: np.ndarray, ooc_audio: np.ndarray) -> np.ndarray:
        target = 1.0 if self.target_ic else 0.0
        if abs(self._ic_pos - target) < 1e-6:
            return ic_audio.copy() if target > 0.5 else ooc_audio.copy()

        n = len(ic_audio)
        direction = 1.0 if target > self._ic_pos else -1.0
        end_pos = float(np.clip(self._ic_pos + direction * self._step * n, 0.0, 1.0))
        ramp = np.linspace(self._ic_pos, end_pos, n, endpoint=True, dtype=np.float32)
        self._ic_pos = end_pos
        gain_ic = np.sin(ramp * (0.5 * math.pi))
        gain_ooc = np.cos(ramp * (0.5 * math.pi))
        return (ic_audio * gain_ic + ooc_audio * gain_ooc).astype(np.float32)


class LaughTriggerMixer:
    """Ducks monotonous '哈哈哈' reading and blends in the character's authentic laugh clip."""

    def __init__(self, sample_rate: int = 48000) -> None:
        self.sr = sample_rate
        self._active_clip: Optional[np.ndarray] = None
        self._cursor: int = 0
        self._fade_samples = max(1, int(0.020 * sample_rate))

    @property
    def is_laughing(self) -> bool:
        return self._active_clip is not None and self._cursor < len(self._active_clip)

    def trigger(self, clip: np.ndarray, intensity: float = 1.0) -> None:
        if clip is None or len(clip) == 0:
            return
        scale = float(np.clip(0.65 + 0.5 * intensity, 0.5, 1.25))
        self._active_clip = (clip.astype(np.float32) * scale)
        self._cursor = 0

    def mix(self, base_voice: np.ndarray) -> np.ndarray:
        if not self.is_laughing or self._active_clip is None:
            return base_voice

        n = len(base_voice)
        rem = len(self._active_clip) - self._cursor
        take = min(n, rem)
        laugh_seg = np.zeros(n, dtype=np.float32)
        laugh_seg[:take] = self._active_clip[self._cursor : self._cursor + take]

        env = np.zeros(n, dtype=np.float32)
        for i in range(take):
            pos = self._cursor + i
            dist_end = len(self._active_clip) - 1 - pos
            a = min(1.0, pos / self._fade_samples)
            r = min(1.0, dist_end / self._fade_samples)
            env[i] = min(a, r)

        self._cursor += take
        if self._cursor >= len(self._active_clip):
            self._active_clip = None

        duck_gain = 1.0 - 0.78 * env
        return (base_voice * duck_gain + laugh_seg * env).astype(np.float32)


class StreamingPitchShifter:
    """Zero-allocation vectorized dual-tap WSOLA-lite pitch shifter (~16ms group delay)."""

    def __init__(self, sample_rate: int = 48000, window_samples: int = 1536) -> None:
        self.sr = sample_rate
        self.win = window_samples
        self.buf_len = window_samples * 4
        self._buf = np.zeros(self.buf_len, dtype=np.float32)
        self._wptr = 0
        self._phase = 0.0

    def process(self, x: np.ndarray, semitones: float) -> np.ndarray:
        if abs(semitones) < 0.05:
            return x
        ratio = 2.0 ** (semitones / 12.0)
        n = len(x)
        half = self.win * 0.5
        blen = self.buf_len
        step = 1.0 - ratio

        idx_w = (self._wptr + np.arange(n)) % blen
        self._buf[idx_w] = x

        phases = (self._phase + step * np.arange(n, dtype=np.float64)) % self.win
        p1 = (idx_w - half - phases) % blen
        p2 = (idx_w - half - ((phases + half) % self.win)) % blen

        i1 = p1.astype(np.int32)
        f1 = (p1 - i1).astype(np.float32)
        s1 = self._buf[i1] * (1.0 - f1) + self._buf[(i1 + 1) % blen] * f1

        i2 = p2.astype(np.int32)
        f2 = (p2 - i2).astype(np.float32)
        s2 = self._buf[i2] * (1.0 - f2) + self._buf[(i2 + 1) % blen] * f2

        w = (0.5 - 0.5 * np.cos(2.0 * math.pi * (phases / self.win))).astype(np.float32)
        out = s1 * w + s2 * (1.0 - w)

        self._wptr = int((self._wptr + n) % blen)
        self._phase = float((self._phase + step * n) % self.win)
        return out.astype(np.float32)


class PopHarmonyEngine:
    """Real-time Auto-Tune (C-Major pentatonic/pop scale snap) + 3-voice Pop Harmony (+4st, +7st, +12st)."""

    _C_MAJOR_PCS = np.array([0, 2, 4, 5, 7, 9, 11], dtype=np.float32)

    def __init__(self, sample_rate: int = 48000) -> None:
        self.sr = sample_rate
        self._ring = np.zeros(2048, dtype=np.float32)
        self._lead_shifter = StreamingPitchShifter(sample_rate, window_samples=1536)
        self._third_shifter = StreamingPitchShifter(sample_rate, window_samples=1536)
        self._fifth_shifter = StreamingPitchShifter(sample_rate, window_samples=1536)
        self._oct_shifter = StreamingPitchShifter(sample_rate, window_samples=1536)
        self._smooth_shift = 0.0

    def _estimate_autotune_shift(self, x: np.ndarray) -> float:
        n = len(x)
        self._ring = np.roll(self._ring, -n)
        self._ring[-n:] = x
        # Downsample 4x (12kHz) for <0.2ms ACF pitch detection
        ds = self._ring[::4]
        rms = float(np.sqrt(np.mean(ds * ds)))
        if rms < 0.012:
            return self._smooth_shift
        min_lag = int(12000 / 420)  # 28
        max_lag = int(12000 / 75)   # 160
        acf = np.correlate(ds, ds, mode="full")[len(ds) - 1 :]
        if acf[0] <= 1e-8:
            return self._smooth_shift
        seg = acf[min_lag:max_lag]
        best_idx = int(np.argmax(seg))
        if seg[best_idx] / acf[0] < 0.42:
            return self._smooth_shift
        f0 = 12000.0 / (min_lag + best_idx)
        midi = 69.0 + 12.0 * math.log2(max(f0, 50.0) / 440.0)
        oct_base = math.floor(midi / 12.0) * 12.0
        candidates = oct_base + self._C_MAJOR_PCS
        nearest = float(candidates[int(np.argmin(np.abs(candidates - midi)))])
        target_shift = float(np.clip(nearest - midi, -4.0, 4.0))
        self._smooth_shift = 0.65 * self._smooth_shift + 0.35 * target_shift
        return self._smooth_shift

    def process(self, x: np.ndarray, mix: float) -> np.ndarray:
        tune_st = self._estimate_autotune_shift(x)
        lead = self._lead_shifter.process(x, tune_st)
        third = self._third_shifter.process(x, tune_st + 4.0)
        fifth = self._fifth_shifter.process(x, tune_st + 7.0)
        oct_up = self._oct_shifter.process(x, tune_st + 12.0)
        harmony = 0.46 * third + 0.36 * fifth + 0.18 * oct_up
        return ((1.0 - 0.30 * mix) * lead + (0.62 * mix) * harmony).astype(np.float32)


class EdgeVoicePipeline:
    """Unified <95ms streaming audio graph running on Khadas Edge2."""

    def __init__(
        self,
        sample_rate: int = 48000,
        vc_align_delay_samples: int = 0,
        vc_fn: Optional[Callable[[np.ndarray, VoiceSlot, float], np.ndarray]] = None,
    ) -> None:
        self.sr = sample_rate
        self.slots: Dict[str, VoiceSlot] = {k: v for k, v in DEFAULT_SLOTS.items()}
        self.active_slot_id: str = "frost_deathlord"
        self.denoise_strength: float = 0.72
        self.gate_floor_linear: float = 10.0 ** (-48.0 / 20.0)
        self.output_gain: float = 0.45
        self.bbox = BBoxTransientDetector(sample_rate, align_delay_samples=vc_align_delay_samples)
        self.crossfader = IcOocCrossfader(sample_rate, fade_ms=15.0)
        self.laugh_mixer = LaughTriggerMixer(sample_rate)
        self.pitch_shifter = StreamingPitchShifter(sample_rate)
        self.pop_harmony = PopHarmonyEngine(sample_rate)
        self._vc_fn = vc_fn

        # Filter & FX states
        self._sub_phase = 1.0
        self._prev_sign = False
        self._rev_buf = np.zeros(int(0.058 * sample_rate), dtype=np.float32)
        self._rev_idx = 0
        self._chest_zi = np.zeros(2, dtype=np.float64)
        self._nasal_zi = np.zeros(2, dtype=np.float64)
        self._inject_demo_laugh_clips()

    def _inject_demo_laugh_clips(self) -> None:
        """Load real pre-synthesized 48kHz WAV laugh clips if present, else soft fallback."""
        import os, wave
        laugh_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models", "laughs")
        for sid in ("gender_swap", "frost_deathlord", "goblin", "pop_harmony", "custom_forged"):
            wav_p = os.path.join(laugh_dir, f"{sid}.wav")
            if os.path.exists(wav_p):
                with wave.open(wav_p, "rb") as w:
                    pcm = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
                    self.slots[sid].laugh_clips["belly_laugh"] = pcm
                continue
            # Minimal quiet fallback only if laugh WAVs haven't been generated yet
            t = np.linspace(0, 0.5, int(self.sr * 0.5), endpoint=False, dtype=np.float32)
            self.slots[sid].laugh_clips["belly_laugh"] = (0.05 * np.sin(2 * math.pi * 180.0 * t) * np.exp(-5.0 * t)).astype(np.float32)

    @property
    def active_slot(self) -> VoiceSlot:
        return self.slots[self.active_slot_id]

    def set_ic_mode(self, ic_enabled: bool) -> None:
        self.crossfader.target_ic = ic_enabled

    def trigger_paralinguistic_laugh(self, intensity: float = 0.85) -> bool:
        clips = self.active_slot.laugh_clips
        key = "belly_laugh" if intensity >= 0.7 and "belly_laugh" in clips else next(iter(clips), "")
        if not key:
            return False
        self.laugh_mixer.trigger(clips[key], intensity=intensity)
        return True

    def _denoise_nearfield(self, x: np.ndarray) -> np.ndarray:
        rms = float(np.sqrt(np.mean(x * x)) + 1e-8)
        if rms >= self.gate_floor_linear * 2.5:
            return x
        ratio = rms / (self.gate_floor_linear * 2.5)
        attenuation = (1.0 - self.denoise_strength) + self.denoise_strength * (ratio ** 1.5)
        return (x * float(np.clip(attenuation, 0.08, 1.0))).astype(np.float32)

    def _apply_character_fx(self, x: np.ndarray, slot: VoiceSlot, emotion_boost: float) -> np.ndarray:
        y = x.copy()
        if slot.chest_cut_hz > 80.0:
            cb, ca = _biquad_highpass_coeffs(slot.chest_cut_hz, self.sr)
            y, self._chest_zi = _biquad_filter(y, cb, ca, self._chest_zi)

        if slot.nasal_peak_hz > 200.0:
            nb, na = _biquad_peaking_coeffs(slot.nasal_peak_hz, 2.4, 9.5, self.sr)
            y, self._nasal_zi = _biquad_filter(y, nb, na, self._nasal_zi)
            # Add sharp raspy vocal-fry grit for Goblin/creature timbre
            y = np.tanh(y * 3.8) * 0.45 + y * 0.55

        if slot.sub_octave_mix > 0.01:
            sub = np.empty_like(y)
            for i, s in enumerate(y):
                sign = s >= 0.0
                if sign and not self._prev_sign:
                    self._sub_phase = -self._sub_phase
                self._prev_sign = sign
                sub[i] = abs(s) * self._sub_phase
            mix = min(0.55, slot.sub_octave_mix * (0.85 + 0.3 * emotion_boost))
            y = (1.0 - 0.4 * mix) * y + mix * sub

        if slot.reverb_wet > 0.01:
            wet = min(0.45, slot.reverb_wet * (0.9 + 0.25 * emotion_boost))
            n_rev = len(self._rev_buf)
            out = np.empty_like(y)
            idx = self._rev_idx
            for i, s in enumerate(y):
                delayed = self._rev_buf[idx]
                out[i] = s + wet * delayed
                self._rev_buf[idx] = s + 0.40 * delayed
                idx = (idx + 1) % n_rev
            self._rev_idx = idx
            y = out

        return (0.89 * np.tanh(y * (1.0 + 0.25 * emotion_boost))).astype(np.float32)

    def process_block(self, pcm_in: np.ndarray) -> np.ndarray:
        x = np.asarray(pcm_in, dtype=np.float32)
        clean_ooc = self._denoise_nearfield(x)
        transients, _ = self.bbox.process(x)

        rms_db = 20.0 * math.log10(float(np.sqrt(np.mean(clean_ooc * clean_ooc)) + 1e-6))
        emotion_boost = float(np.clip((rms_db + 34.0) / 22.0, 0.0, 1.0))

        slot = self.active_slot
        if self._vc_fn is not None:
            voiced = self._vc_fn(clean_ooc, slot, emotion_boost)
        elif slot.harmony_mix > 0.01:
            voiced = self.pop_harmony.process(clean_ooc, slot.harmony_mix)
        else:
            voiced = self.pitch_shifter.process(clean_ooc, slot.pitch_semitones)

        ic_voice = self._apply_character_fx(voiced, slot, emotion_boost)
        ic_voice = np.clip(ic_voice + transients * (0.45 * slot.transient_boost), -0.98, 0.98).astype(np.float32)
        ic_voice = self.laugh_mixer.mix(ic_voice)

        mixed = self.crossfader.mix(ic_voice, clean_ooc)
        return np.clip(mixed * self.output_gain, -0.70, 0.70).astype(np.float32)
