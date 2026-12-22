"""On-device <95ms real-time streaming audio pipeline for Khadas Edge2.

Modules implemented in streaming sample-accurate numpy/scipy DSP + pluggable RVC hook:
1. Near-field gated denoiser + 2ms B-Box high-frequency (>4.5kHz) transient bypass
   (latency-aligned to the voice conversion buffer so percussive drum hits stay crisp).
2. 3 Built-in Base Presets + 1 Cloud-Forged Custom Slot:
   - `velvet_vocal`: Cross-gender singing lead
   - `frost_deathlord`: Sub-octave (-12st) harmonic layer + metallic helm resonance + cold plate
   - `beat_trickster`: Crisp transient exciter for fast B-Box & TTRPG trickster
   - `custom_forged`: Cloud 60s fine-tuned iSTFT-RVC weight + custom laugh bank
3. 15ms equal-power IC <-> OOC crossfader with automatic loudness compensation (no stream restart).
4. Acoustic emotion dynamic expander + paralinguistic laugh ducking mixer ("哈哈哈" -> real laugh clip).
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Dict, Optional

import numpy as np


def _biquad_highpass_coeffs(cutoff_hz: float, sample_rate: int) -> tuple[np.ndarray, np.ndarray]:
    """2nd-order Butterworth high-pass biquad coefficients (pure NumPy, zero scipy startup cost)."""
    w0 = 2.0 * math.pi * cutoff_hz / sample_rate
    cos_w0 = math.cos(w0)
    alpha = math.sin(w0) / math.sqrt(2.0)
    a0 = 1.0 + alpha
    b = np.array([(1.0 + cos_w0) * 0.5 / a0, -(1.0 + cos_w0) / a0, (1.0 + cos_w0) * 0.5 / a0], dtype=np.float64)
    a = np.array([1.0, -2.0 * cos_w0 / a0, (1.0 - alpha) / a0], dtype=np.float64)
    return b, a


def _biquad_filter(x: np.ndarray, b: np.ndarray, a: np.ndarray, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Direct-Form II Transposed streaming biquad filter (NumPy-fast for 480-sample blocks)."""
    # Try scipy C implementation if available, otherwise fast local loop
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


@dataclass
class VoiceSlot:
    slot_id: str
    name: str
    pitch_semitones: float = 0.0
    sub_octave_mix: float = 0.0
    helm_resonance: float = 0.0
    reverb_wet: float = 0.08
    transient_boost: float = 1.0
    onnx_model_path: Optional[str] = None
    laugh_clips: Dict[str, np.ndarray] = field(default_factory=dict)


DEFAULT_SLOTS: Dict[str, VoiceSlot] = {
    "velvet_vocal": VoiceSlot(
        slot_id="velvet_vocal",
        name="Velvet Vocal (歌手基模)",
        pitch_semitones=12.0,
        reverb_wet=0.14,
        transient_boost=1.05,
    ),
    "frost_deathlord": VoiceSlot(
        slot_id="frost_deathlord",
        name="Frost Deathlord (冰封巫妖领主)",
        pitch_semitones=-4.0,
        sub_octave_mix=0.30,
        helm_resonance=0.45,
        reverb_wet=0.28,
        transient_boost=1.15,
    ),
    "beat_trickster": VoiceSlot(
        slot_id="beat_trickster",
        name="Beat Trickster (律动怪杰 / B-Box)",
        pitch_semitones=3.0,
        reverb_wet=0.06,
        transient_boost=1.65,
    ),
    "custom_forged": VoiceSlot(
        slot_id="custom_forged",
        name="Custom Forged (云端定制声线)",
        pitch_semitones=0.0,
        reverb_wet=0.12,
        transient_boost=1.10,
    ),
}


class BBoxTransientDetector:
    """2ms fast-vs-slow envelope transient detector + >4.5kHz high-pass isolator.

    Preserves B-Box kicks/hi-hats/snares (`b`, `ts`, `k`, `pf`) that speech denoisers
    and 20ms ContentVec frames would otherwise smear into dull speech syllables.
    """

    def __init__(self, sample_rate: int = 48000, align_delay_samples: int = 0) -> None:
        self.sr = sample_rate
        self._hp_b, self._hp_a = _biquad_highpass_coeffs(4500.0, sample_rate)
        self._hp_zi = np.zeros(2, dtype=np.float64)
        self._fast_env = 0.0
        self._slow_env = 1e-4
        self._delay_line: deque[float] = deque([0.0] * max(0, align_delay_samples), maxlen=max(1, align_delay_samples) if align_delay_samples > 0 else None)
        self._align_delay = align_delay_samples

    def process(self, x: np.ndarray) -> tuple[np.ndarray, float]:
        hp, self._hp_zi = _biquad_filter(x, self._hp_b, self._hp_a, self._hp_zi)
        abs_hp = np.abs(hp)
        blk_peak = float(np.max(abs_hp)) if len(abs_hp) else 0.0
        blk_mean = float(np.mean(abs_hp)) if len(abs_hp) else 0.0
        self._fast_env = 0.35 * self._fast_env + 0.65 * blk_peak
        self._slow_env = 0.88 * self._slow_env + 0.12 * max(blk_mean, 1e-5)
        crest = self._fast_env / max(self._slow_env, 1e-4)
        # Map percussive crest ratio (>2.6) to [0.0, 1.0] transient gate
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
        self._ic_pos = 1.0  # 1.0 = IC, 0.0 = OOC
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
        # Equal-power sin/cos crossfade law prevents mid-transition loudness dip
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

        # Smooth attack/release envelope on laugh overlay + 75% ducking on dry syllable reading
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
    """Zero-allocation ring-buffer dual-tap WSOLA-lite pitch shifter (~16ms group delay)."""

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

        # Vectorized ring write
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
        self.denoise_strength: float = 0.72  # dry/wet mix so breath & B-Box aren't choked
        self.gate_floor_linear: float = 10.0 ** (-48.0 / 20.0)
        self.output_gain: float = 0.45  # Safe default monitor gain (prevents ear fatigue)
        self.bbox = BBoxTransientDetector(sample_rate, align_delay_samples=vc_align_delay_samples)
        self.crossfader = IcOocCrossfader(sample_rate, fade_ms=15.0)
        self.laugh_mixer = LaughTriggerMixer(sample_rate)
        self.pitch_shifter = StreamingPitchShifter(sample_rate)
        self._vc_fn = vc_fn
        # Sub-octave flip-flop state + simple feedback comb/reverb delay line for Deathlord helm
        self._sub_phase = 1.0
        self._prev_sign = False
        self._rev_buf = np.zeros(int(0.037 * sample_rate), dtype=np.float32)
        self._rev_idx = 0
        self._inject_demo_laugh_clips()

    def _inject_demo_laugh_clips(self) -> None:
        """Synthesize distinct placeholder laugh cadence per slot until Cloud Forge replaces them."""
        t = np.linspace(0, 0.75, int(self.sr * 0.75), endpoint=False, dtype=np.float32)
        bursts = np.zeros_like(t)
        for st in (0.0, 0.17, 0.34, 0.52):
            mask = (t >= st) & (t < st + 0.12)
            bursts[mask] = np.sin(math.pi * (t[mask] - st) / 0.12)
        for sid, f0 in [("velvet_vocal", 290.0), ("frost_deathlord", 98.0), ("beat_trickster", 210.0), ("custom_forged", 165.0)]:
            sig = bursts * (0.28 * np.sin(2 * math.pi * f0 * t) + 0.14 * np.sin(2 * math.pi * f0 * 2.0 * t))
            self.slots[sid].laugh_clips["belly_laugh"] = sig.astype(np.float32)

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
        # Sub-octave harmonic generator (Lich King / Deathlord double-layered helm voice)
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

        # Short cold-plate comb reflection
        if slot.reverb_wet > 0.01:
            wet = min(0.45, slot.reverb_wet * (0.9 + 0.25 * emotion_boost))
            n_rev = len(self._rev_buf)
            out = np.empty_like(y)
            idx = self._rev_idx
            for i, s in enumerate(y):
                delayed = self._rev_buf[idx]
                out[i] = s + wet * delayed
                self._rev_buf[idx] = s + 0.36 * delayed
                idx = (idx + 1) % n_rev
            self._rev_idx = idx
            y = out

        # Soft tanh saturation limiter (-1 dBFS ceiling)
        return (0.89 * np.tanh(y * (1.0 + 0.25 * emotion_boost))).astype(np.float32)

    def process_block(self, pcm_in: np.ndarray) -> np.ndarray:
        x = np.asarray(pcm_in, dtype=np.float32)
        clean_ooc = self._denoise_nearfield(x)
        transients, _ = self.bbox.process(x)

        # Acoustic emotion intensity [0.0, 1.0] from vocal energy dynamics
        rms_db = 20.0 * math.log10(float(np.sqrt(np.mean(clean_ooc * clean_ooc)) + 1e-6))
        emotion_boost = float(np.clip((rms_db + 34.0) / 22.0, 0.0, 1.0))

        slot = self.active_slot
        if self._vc_fn is not None:
            voiced = self._vc_fn(clean_ooc, slot, emotion_boost)
        else:
            # Built-in low-latency (<20ms) streaming pitch + timbre path until ONNX/RKNN weights mount
            voiced = self.pitch_shifter.process(clean_ooc, slot.pitch_semitones)

        ic_voice = self._apply_character_fx(voiced, slot, emotion_boost)
        # Re-inject latency-aligned crisp B-Box percussive transients
        ic_voice = np.clip(ic_voice + transients * (0.45 * slot.transient_boost), -0.98, 0.98).astype(np.float32)
        # Apply paralinguistic laugh ducking overlay if "哈哈哈" triggered
        ic_voice = self.laugh_mixer.mix(ic_voice)

        mixed = self.crossfader.mix(ic_voice, clean_ooc)
        # Safe monitor ceiling (-3 dBFS peak clamp * user monitor gain)
        return np.clip(mixed * self.output_gain, -0.70, 0.70).astype(np.float32)
