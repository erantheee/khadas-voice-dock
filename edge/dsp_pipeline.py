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
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Dict, Optional

import numpy as np

from edge.rubberband_shifter import RubberBandStream


@dataclass
class VoiceSlot:
    slot_id: str
    name: str
    pitch_semitones: float = 0.0
    target_f0_hz: float = 0.0  # >0 enables auto male/female speaker F0 detection & adaptive pitch shift
    formant_scale: float = 1.0 # <1.0 deepens vocal tract (male), >1.0 brightens vocal tract (female/goblin)
    sub_octave_mix: float = 0.0
    harmony_mix: float = 0.0   # >0 enables Speech-to-Singing + 3-voice Pop harmony
    nasal_peak_hz: float = 0.0
    chest_cut_hz: float = 95.0
    reverb_wet: float = 0.08
    transient_boost: float = 1.0
    onnx_model_path: Optional[str] = None
    laugh_clips: Dict[str, np.ndarray] = field(default_factory=dict)


DEFAULT_SLOTS: Dict[str, VoiceSlot] = {
    "gender_swap": VoiceSlot(
        slot_id="gender_swap",
        name="性别转换 (女→男 · 零原声泄露)",
        pitch_semitones=-7.5,
        target_f0_hz=0.0,    # Fixed locked shift (no mid-sentence gender flip!)
        formant_scale=0.76,   # Deep male vocal tract
        chest_cut_hz=60.0,    # Keep male chest low-end!
        reverb_wet=0.05,
        transient_boost=0.0,  # CRITICAL: NEVER mix dry >4.5kHz female sibilance back into male voice
    ),
    "frost_deathlord": VoiceSlot(
        slot_id="frost_deathlord",
        name="巫妖王 (原版 135Hz 浑厚双魂)",
        pitch_semitones=-8.5, # Aligns female (~220Hz) -> ~135Hz (exact Lich King median F0)
        target_f0_hz=0.0,
        formant_scale=0.78,
        sub_octave_mix=0.22,  # Now used for clean RubberBand -12st dual-soul layer (no harsh square wave!)
        chest_cut_hz=55.0,
        reverb_wet=0.24,
        transient_boost=0.0,
    ),
    "goblin": VoiceSlot(
        slot_id="goblin",
        name="地精 (尖利嘶哑狡猾)",
        pitch_semitones=7.5,
        target_f0_hz=310.0,
        formant_scale=1.32,
        nasal_peak_hz=2450.0,
        chest_cut_hz=300.0,
        reverb_wet=0.04,
        transient_boost=1.55,
    ),
    "pop_harmony": VoiceSlot(
        slot_id="pop_harmony",
        name="豪华和声 Pop 歌手 (RubberBand 成曲)",
        pitch_semitones=0.0,
        harmony_mix=0.78,
        chest_cut_hz=100.0,
        reverb_wet=0.22,
        transient_boost=1.10,
    ),
    "custom_forged": VoiceSlot(
        slot_id="custom_forged",
        name="云端定制声线 (20s 采声)",
        pitch_semitones=0.0,
        reverb_wet=0.08,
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


def _biquad_lowpass_coeffs(cutoff_hz: float, sample_rate: int) -> tuple[np.ndarray, np.ndarray]:
    w0 = 2.0 * math.pi * cutoff_hz / sample_rate
    cos_w0 = math.cos(w0)
    alpha = math.sin(w0) / math.sqrt(2.0)
    a0 = 1.0 + alpha
    b = np.array([(1.0 - cos_w0) * 0.5 / a0, (1.0 - cos_w0) / a0, (1.0 - cos_w0) * 0.5 / a0], dtype=np.float64)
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
    """Real-time Speech-to-Singing Engine.

    Forces flat spoken F0 onto a randomized Pop melody progression (with natural 5.5Hz
    singer vibrato) whenever a phrase is spoken, then layers +4st (major 3rd), +7st (5th),
    and +12st (octave air) luxury harmonies so every sentence comes out sung.
    """

    # Classic Pop vocal melody motifs in MIDI notes (C4=60 .. A4=69)
    _MELODY_MOTIFS = [
        [64, 67, 69, 67, 65, 64, 62, 60],  # 3-5-6-5-4-3-2-1 (uplifting Pop chorus)
        [69, 67, 64, 67, 69, 72, 71, 69],  # 6-5-3-5-6-1'-7-6 (emotional ballad)
        [60, 64, 67, 72, 71, 67, 69, 64],  # 1-3-5-1'-7-5-6-3 (arpeggio pop hook)
        [67, 69, 72, 69, 67, 64, 65, 67],  # 5-6-1'-6-5-3-4-5 (upbeat R&B/Pop)
    ]

    def __init__(self, sample_rate: int = 48000) -> None:
        self.sr = sample_rate
        self._ring = np.zeros(2048, dtype=np.float32)
        self._lead_shifter = RubberBandStream(sample_rate, finer_r3=False)
        self._third_shifter = RubberBandStream(sample_rate, finer_r3=False)
        self._fifth_shifter = RubberBandStream(sample_rate, finer_r3=False)
        self._smooth_f0 = 155.0
        self._smooth_shift = 0.0
        self._motif_idx = 0
        self._note_idx = 0
        self._note_samples = 0
        self._note_dur_samples = int(0.32 * sample_rate)
        self._silence_blocks = 0
        self._vib_phase = 0.0

    def _estimate_singing_shift(self, x: np.ndarray) -> float:
        n = len(x)
        self._ring = np.roll(self._ring, -n)
        self._ring[-n:] = x
        ds = self._ring[::4]  # 12kHz
        rms = float(np.sqrt(np.mean(ds * ds)))

        if rms < 0.0025:
            self._silence_blocks += 1
            if self._silence_blocks == 25:  # ~250ms pause -> pick a new random Pop melody motif!
                self._motif_idx = (self._motif_idx + int(time.time_ns() % 3) + 1) % len(self._MELODY_MOTIFS)
                self._note_idx = 0
                self._note_samples = 0
            return self._smooth_shift

        self._silence_blocks = 0
        self._note_samples += n
        if self._note_samples >= self._note_dur_samples:
            self._note_samples = 0
            self._note_idx = (self._note_idx + 1) % len(self._MELODY_MOTIFS[self._motif_idx])

        # Estimate current spoken F0
        min_lag = int(12000 / 420)
        max_lag = int(12000 / 75)
        acf = np.correlate(ds, ds, mode="full")[len(ds) - 1 :]
        if acf[0] > 1e-8:
            seg = acf[min_lag:max_lag]
            best_idx = int(np.argmax(seg))
            if seg[best_idx] / acf[0] > 0.38:
                f0 = 12000.0 / (min_lag + best_idx)
                self._smooth_f0 = 0.72 * self._smooth_f0 + 0.28 * f0

        spoken_midi = 69.0 + 12.0 * math.log2(max(self._smooth_f0, 60.0) / 440.0)
        target_midi = float(self._MELODY_MOTIFS[self._motif_idx][self._note_idx])
        # Keep target melody within comfortable vocal octave relative to speaker
        while target_midi - spoken_midi > 12.0:
            target_midi -= 12.0
        while spoken_midi - target_midi > 7.0:
            target_midi += 12.0

        # Add natural 5.5Hz singer vibrato (+/- 0.25 semitone)
        self._vib_phase = (self._vib_phase + 2.0 * math.pi * 5.5 * (n / self.sr)) % (2.0 * math.pi)
        vibrato = 0.25 * math.sin(self._vib_phase)

        target_shift = float(np.clip((target_midi - spoken_midi) + vibrato, -10.0, 14.0))
        self._smooth_shift = 0.60 * self._smooth_shift + 0.40 * target_shift
        return self._smooth_shift

    def process(self, x: np.ndarray, mix: float) -> np.ndarray:
        tune_st = self._estimate_singing_shift(x)
        lead = self._lead_shifter.process(x, tune_st, formant_scale=1.0)
        third = self._third_shifter.process(x, tune_st + 4.0, formant_scale=1.0)
        fifth = self._fifth_shifter.process(x, tune_st + 7.0, formant_scale=1.0)
        harmony = 0.56 * third + 0.44 * fifth
        return ((1.0 - 0.28 * mix) * lead + (0.65 * mix) * harmony).astype(np.float32)


class SmoothHallReverb:
    """4-tap prime-length modulated reverb with damping (no metallic single-comb ring)."""

    def __init__(self, sample_rate: int = 48000) -> None:
        primes_ms = (29.7, 37.1, 41.9, 53.3)
        self._bufs = [np.zeros(int(sample_rate * ms / 1000.0), dtype=np.float32) for ms in primes_ms]
        self._idxs = [0, 0, 0, 0]
        self._lp = 0.0

    def process(self, x: np.ndarray, wet: float) -> np.ndarray:
        if wet <= 0.01:
            return x
        out = np.empty_like(x)
        g_fb = 0.46
        lp = self._lp
        for i in range(len(x)):
            xi = float(x[i])
            acc = 0.0
            for k in range(4):
                buf = self._bufs[k]
                idx = self._idxs[k]
                d = float(buf[idx])
                acc += d
                buf[idx] = xi + g_fb * d * (1.0 if k % 2 == 0 else -1.0)
                self._idxs[k] = (idx + 1) % len(buf)
            # Soft high-cut damping on reverb tail to eliminate metallic sizzle
            lp = 0.65 * lp + 0.35 * (acc * 0.25)
            out[i] = xi + wet * lp
        self._lp = lp
        return out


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
        self.active_slot_id: str = "gender_swap"
        self.denoise_strength: float = 0.94
        self.gate_floor_linear: float = 10.0 ** (-36.0 / 20.0)
        self.input_preamp: float = 1.8     # Mild +5dB preamp so mic floor stays clean
        self.output_gain: float = 0.65
        self._gate_env: float = 0.0        # Smooth attack/release noise gate envelope
        self.speaker_f0_hz: float = 0.0
        self.speaker_gender: str = "检测中"
        self.applied_shift_st: float = 0.0
        self._f0_ring = np.zeros(2048, dtype=np.float32)
        self.bbox = BBoxTransientDetector(sample_rate, align_delay_samples=vc_align_delay_samples)
        self.crossfader = IcOocCrossfader(sample_rate, fade_ms=15.0)
        self.laugh_mixer = LaughTriggerMixer(sample_rate)
        self.pitch_shifter = RubberBandStream(sample_rate, finer_r3=True)
        self.lich_soul_shifter = RubberBandStream(sample_rate, finer_r3=False)
        self.pop_harmony = PopHarmonyEngine(sample_rate)
        self.hall_reverb = SmoothHallReverb(sample_rate)
        self._vc_fn = vc_fn

        # Filter & FX states
        self._chest_zi = np.zeros(2, dtype=np.float64)
        self._nasal_zi = np.zeros(2, dtype=np.float64)
        self._lich_chest_zi = np.zeros(2, dtype=np.float64)
        self._lich_dark_zi = np.zeros(2, dtype=np.float64)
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
        target_g = 1.0 if rms >= self.gate_floor_linear else float(np.clip((rms / self.gate_floor_linear) ** 2.2 * 0.08, 0.015, 0.25))
        # Fast 3ms attack when voice starts, smooth 90ms release to avoid choppy cutoff
        alpha = 0.75 if target_g > self._gate_env else 0.12
        self._gate_env = (1.0 - alpha) * self._gate_env + alpha * target_g
        return (x * self._gate_env).astype(np.float32)

    def _apply_character_fx(self, x: np.ndarray, slot: VoiceSlot, emotion_boost: float) -> np.ndarray:
        y = x.copy()
        if slot.chest_cut_hz > 80.0:
            cb, ca = _biquad_highpass_coeffs(slot.chest_cut_hz, self.sr)
            y, self._chest_zi = _biquad_filter(y, cb, ca, self._chest_zi)

        if slot.nasal_peak_hz > 200.0:
            nb, na = _biquad_peaking_coeffs(slot.nasal_peak_hz, 2.4, 9.5, self.sr)
            y, self._nasal_zi = _biquad_filter(y, nb, na, self._nasal_zi)
            y = np.tanh(y * 3.5) * 0.42 + y * 0.58

        if slot.sub_octave_mix > 0.01:
            # Lich King acoustic profile (matched to IC_Lich_King_Fin01.ogg):
            # 1) +6.5dB chest boost @ 165Hz (45.9% energy in 100-250Hz)
            lb, la = _biquad_peaking_coeffs(165.0, 0.9, 6.5, self.sr)
            y, self._lich_chest_zi = _biquad_filter(y, lb, la, self._lich_chest_zi)
            # 2) Darken sibilance > 3400Hz (only 5.2% energy >1.8kHz)
            db, da = _biquad_lowpass_coeffs(3400.0, self.sr)
            y, self._lich_dark_zi = _biquad_filter(y, db, da, self._lich_dark_zi)
            # 3) Clean RubberBand dual-soul shadow (-12st below lead, 22% blend, zero square aliasing)
            soul = self.lich_soul_shifter.process(y, -12.0, formant_scale=0.80)
            y = (1.0 - 0.18 * slot.sub_octave_mix) * y + (slot.sub_octave_mix * 0.65) * soul

        if slot.reverb_wet > 0.01:
            y = self.hall_reverb.process(y, min(0.32, slot.reverb_wet * (0.9 + 0.2 * emotion_boost)))

        return (0.92 * np.tanh(y * (1.0 + 0.2 * emotion_boost))).astype(np.float32)

    def _update_speaker_f0(self, x: np.ndarray) -> None:
        n = len(x)
        self._f0_ring = np.roll(self._f0_ring, -n)
        self._f0_ring[-n:] = x
        ds = self._f0_ring[::4]  # 12kHz
        if float(np.sqrt(np.mean(ds * ds))) < 0.008:
            return
        min_lag = int(12000 / 380)
        max_lag = int(12000 / 75)
        acf = np.correlate(ds, ds, mode="full")[len(ds) - 1 :]
        if acf[0] <= 1e-8:
            return
        seg = acf[min_lag:max_lag]
        best_idx = int(np.argmax(seg))
        if seg[best_idx] / acf[0] > 0.42:
            f0 = 12000.0 / (min_lag + best_idx)
            self.speaker_f0_hz = round(f0 if self.speaker_f0_hz <= 0.0 else (0.78 * self.speaker_f0_hz + 0.22 * f0), 1)
            self.speaker_gender = "女声" if self.speaker_f0_hz >= 172.0 else "男声"

    def _compute_adaptive_shift(self, slot: VoiceSlot) -> tuple[float, float]:
        if slot.target_f0_hz <= 0.0 or self.speaker_f0_hz <= 40.0:
            self.applied_shift_st = slot.pitch_semitones
            return slot.pitch_semitones, slot.formant_scale
        target = slot.target_f0_hz
        formant = slot.formant_scale
        if slot.slot_id == "gender_swap":
            if self.speaker_f0_hz >= 172.0:
                target = 108.0   # Female -> deep male
                formant = 0.76   # Lengthen vocal tract so NO female timbre leaks through
            else:
                target = 225.0   # Male -> natural female
                formant = 1.24   # Shorten vocal tract for female resonance
        shift = 12.0 * math.log2(target / self.speaker_f0_hz)
        self.applied_shift_st = round(float(np.clip(shift, -14.0, 13.0)), 1)
        return self.applied_shift_st, formant

    def process_block(self, pcm_in: np.ndarray) -> np.ndarray:
        x_raw = np.asarray(pcm_in, dtype=np.float32)
        x = np.tanh(x_raw * self.input_preamp).astype(np.float32)
        clean_ooc = self._denoise_nearfield(x)
        transients, _ = self.bbox.process(x)
        self._update_speaker_f0(clean_ooc)

        rms_db = 20.0 * math.log10(float(np.sqrt(np.mean(clean_ooc * clean_ooc)) + 1e-6))
        emotion_boost = float(np.clip((rms_db + 34.0) / 22.0, 0.0, 1.0))

        slot = self.active_slot
        shift_st, formant = self._compute_adaptive_shift(slot)
        if self._vc_fn is not None:
            voiced = self._vc_fn(clean_ooc, slot, emotion_boost, shift_st, formant)
        elif slot.harmony_mix > 0.01:
            voiced = self.pop_harmony.process(clean_ooc, slot.harmony_mix)
        else:
            voiced = self.pitch_shifter.process(clean_ooc, shift_st, formant_scale=formant)

        ic_voice = self._apply_character_fx(voiced, slot, emotion_boost)
        if slot.transient_boost > 0.01:
            ic_voice = np.clip(ic_voice + transients * (0.40 * slot.transient_boost), -0.98, 0.98).astype(np.float32)
        ic_voice = self.laugh_mixer.mix(ic_voice)

        mixed = self.crossfader.mix(ic_voice, clean_ooc)
        return np.clip(mixed * self.output_gain, -0.88, 0.88).astype(np.float32)
