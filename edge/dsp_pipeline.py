"""On-device <95ms real-time streaming audio pipeline for Khadas Edge2.

Architecture:
1. Same-Gender Age-Tier Presets (eliminates synthetic cross-gender phase-vocoder artifacts):
   - Female Bank (`gender_bank="female"`):
     * `girl_young`   : 少女 · 青年女孩 (+2.2st, formant 1.08, airy 3.6kHz brightness)
     * `woman_middle` : 熟女 · 中年妇女 (-1.6st, formant 0.94, warm 210Hz alto chest)
     * `woman_elder`  : 老妪 · 老年女人 (-2.8st, formant 0.90, 1.65kHz dry resonance + 5.2Hz vocal tremor)
   - Male Bank (`gender_bank="male"`):
     * `man_young`    : 少年 · 青年男生 (+2.0st, formant 1.07, crisp 3.2kHz clarity)
     * `man_middle`   : 叔音 · 中年男人 (-1.5st, formant 0.94, rich 145Hz chest + 2.8kHz presence)
     * `man_elder`    : 老者 · 老年男人 (-2.6st, formant 0.90, 1.45kHz woody resonance + 5.0Hz vocal tremor)
2. Character & Singing Presets:
   - `frost_deathlord`: 巫妖王 · 冰冠双魂 (Blizzard commit 47ab510 recipe: -0.35st dual-soul + 150Hz chest + 3.5kHz clarity)
   - `goblin`         : 地精 · 尖利嘶哑狡猾 (BV17X4y1V7PD profile: 340Hz cut, 1.15k/2.38k dual bark + 44Hz throat rasp)
   - `pop_harmony`    : 豪华和声 Pop 歌手 (YIN F0 melody lock + 3-voice Pop harmony)
3. `custom_forged`    : ElevenLabs 自捏声线 (8766-style explicit gender Voice Design + both <20ms acoustic fit & cloud STS stream)
"""

from __future__ import annotations

import math
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

import numpy as np

from edge.rubberband_shifter import RubberBandStream


def estimate_f0_yin(
    x: np.ndarray,
    sr: int = 12000,
    fmin: float = 80.0,
    fmax: float = 340.0,
    threshold: float = 0.22,
) -> float:
    """Vectorized YIN CMNDF fundamental frequency estimator.

    Prevents the classic autocorrelation `argmax` octave-doubling / F1-formant bug
    (which previously false-locked a ~193Hz female voice to 386.8Hz).
    """
    n = len(x)
    tau_min = max(2, int(sr / fmax))
    tau_max = min(n // 2, int(sr / fmin))
    if tau_max <= tau_min + 2:
        return 0.0
    rms = float(np.sqrt(np.mean(x * x)))
    if rms < 0.006:
        return 0.0

    # Compute squared difference d(tau) = sum_{j=0}^{W-1} (x[j] - x[j+tau])^2 via FFT
    w = n - tau_max
    x0 = x[:w].astype(np.float64)
    xf = x.astype(np.float64)
    fft_len = 1 << (n * 2 - 1).bit_length()
    X0 = np.fft.rfft(x0, n=fft_len)
    XF = np.fft.rfft(xf, n=fft_len)
    corr = np.fft.irfft(np.conj(X0) * XF, n=fft_len)[: tau_max + 1]

    e0 = float(np.dot(x0, x0))
    csum = np.concatenate(([0.0], np.cumsum(xf * xf)))
    etau = csum[w : w + tau_max + 1] - csum[: tau_max + 1]
    d = np.maximum(0.0, e0 + etau - 2.0 * corr)

    # Cumulative Mean Normalized Difference Function d'(tau)
    cmndf = np.ones(tau_max + 1, dtype=np.float64)
    running_sum = np.cumsum(d[1:])
    taus = np.arange(1, tau_max + 1, dtype=np.float64)
    valid = running_sum > 1e-12
    cmndf[1:][valid] = d[1:][valid] * taus[valid] / running_sum[valid]

    # Pick FIRST local minimum below threshold in [tau_min, tau_max) -> true fundamental T0!
    best_tau = -1
    for tau in range(tau_min, tau_max):
        if cmndf[tau] < threshold and cmndf[tau] <= cmndf[tau + 1]:
            best_tau = tau
            break
    if best_tau < 0:
        seg = cmndf[tau_min:tau_max]
        idx = int(np.argmin(seg))
        if seg[idx] > 0.42:
            return 0.0
        best_tau = tau_min + idx

    # Parabolic refinement around best_tau
    if 1 <= best_tau < tau_max:
        y0, y1, y2 = cmndf[best_tau - 1], cmndf[best_tau], cmndf[best_tau + 1]
        denom = 2.0 * (2.0 * y1 - y0 - y2)
        if abs(denom) > 1e-9:
            best_tau_f = best_tau + float(np.clip((y0 - y2) / denom, -0.5, 0.5))
        else:
            best_tau_f = float(best_tau)
    else:
        best_tau_f = float(best_tau)

    return float(sr / max(best_tau_f, 1.0))


@dataclass
class VoiceSlot:
    slot_id: str
    name: str
    gender_group: str = "shared"     # "female" | "male" | "shared"
    pitch_semitones: float = 0.0
    male_pitch_semitones: Optional[float] = None  # Override when speaker gender_bank == "male"
    target_f0_hz: float = 0.0
    formant_scale: float = 1.0
    sub_octave_mix: float = 0.0
    harmony_mix: float = 0.0
    nasal_peak_hz: float = 0.0
    body_hz: float = 0.0
    body_gain_db: float = 0.0
    presence_hz: float = 0.0
    presence_gain_db: float = 0.0
    lowpass_hz: float = 0.0
    chest_cut_hz: float = 95.0
    rasp_drive: float = 0.0          # >0 enables Goblin creaky vocal-fry rasp modulation
    age_tremor: float = 0.0          # >0 enables elderly physiological ~5.1Hz vocal tremor
    reverb_wet: float = 0.0
    transient_boost: float = 0.0
    elevenlabs_voice_id: str = ""
    target_gender: str = ""
    onnx_model_path: Optional[str] = None
    laugh_clips: Dict[str, np.ndarray] = field(default_factory=dict)


DEFAULT_SLOTS: Dict[str, VoiceSlot] = {
    # --- Female Same-Gender Age Tiers ---
    "girl_young": VoiceSlot(
        slot_id="girl_young",
        name="少女 · 青年女孩",
        gender_group="female",
        pitch_semitones=2.2,
        formant_scale=1.08,
        chest_cut_hz=135.0,
        body_hz=240.0,
        body_gain_db=-1.5,
        presence_hz=3600.0,
        presence_gain_db=3.5,
        reverb_wet=0.0,
        transient_boost=0.0,
    ),
    "woman_middle": VoiceSlot(
        slot_id="woman_middle",
        name="熟女 · 中年妇女",
        gender_group="female",
        pitch_semitones=-1.6,
        formant_scale=0.94,
        chest_cut_hz=85.0,
        body_hz=210.0,
        body_gain_db=3.2,
        presence_hz=4200.0,
        presence_gain_db=-2.0,
        reverb_wet=0.0,
        transient_boost=0.0,
    ),
    "woman_elder": VoiceSlot(
        slot_id="woman_elder",
        name="老妪 · 老年女人",
        gender_group="female",
        pitch_semitones=-2.8,
        formant_scale=0.90,
        chest_cut_hz=160.0,
        body_hz=1650.0,
        body_gain_db=3.5,
        lowpass_hz=4200.0,
        age_tremor=0.36,
        reverb_wet=0.0,
        transient_boost=0.0,
    ),
    # --- Male Same-Gender Age Tiers ---
    "man_young": VoiceSlot(
        slot_id="man_young",
        name="少年 · 青年男生",
        gender_group="male",
        pitch_semitones=2.0,
        formant_scale=1.07,
        chest_cut_hz=115.0,
        presence_hz=3200.0,
        presence_gain_db=3.2,
        reverb_wet=0.0,
        transient_boost=0.0,
    ),
    "man_middle": VoiceSlot(
        slot_id="man_middle",
        name="叔音 · 中年男人",
        gender_group="male",
        pitch_semitones=-1.5,
        formant_scale=0.94,
        chest_cut_hz=70.0,
        body_hz=145.0,
        body_gain_db=3.5,
        presence_hz=2800.0,
        presence_gain_db=2.0,
        reverb_wet=0.0,
        transient_boost=0.0,
    ),
    "man_elder": VoiceSlot(
        slot_id="man_elder",
        name="老者 · 老年男人",
        gender_group="male",
        pitch_semitones=-2.6,
        formant_scale=0.90,
        chest_cut_hz=125.0,
        body_hz=1450.0,
        body_gain_db=3.5,
        lowpass_hz=4000.0,
        age_tremor=0.38,
        reverb_wet=0.0,
        transient_boost=0.0,
    ),
    # --- Character, Singing & Custom ElevenLabs Slots ---
    "frost_deathlord": VoiceSlot(
        slot_id="frost_deathlord",
        name="巫妖王 · 冰冠双魂",
        gender_group="shared",
        pitch_semitones=-6.5,
        male_pitch_semitones=-2.4,
        formant_scale=0.82,
        sub_octave_mix=0.28,  # Exact user-approved commit 47ab510 dual-soul recipe!
        chest_cut_hz=75.0,
        reverb_wet=0.0,
        transient_boost=0.0,
    ),
    "goblin": VoiceSlot(
        slot_id="goblin",
        name="地精 · 尖利嘶哑狡猾",
        gender_group="shared",
        pitch_semitones=5.2,
        male_pitch_semitones=8.2,
        formant_scale=1.24,
        chest_cut_hz=340.0,   # Matches BV17X4y1V7PD (<3% energy below 300Hz)
        body_hz=1150.0,       # Pharyngeal constriction resonance (300-1.5kHz = 45.6%)
        body_gain_db=5.5,
        nasal_peak_hz=2380.0, # Shrill nasal bark (1.5-3.5kHz = 43.8%)
        lowpass_hz=5600.0,    # Tame digital fizz after rasp overdrive
        rasp_drive=0.55,      # Creaky 44Hz arytenoid rasp + asymmetric grit
        reverb_wet=0.02,
        transient_boost=0.18, # Allows B-Box transients without leaking dry female sibilance
    ),
    "pop_harmony": VoiceSlot(
        slot_id="pop_harmony",
        name="豪华和声 Pop 歌手",
        gender_group="shared",
        pitch_semitones=0.0,
        harmony_mix=0.78,
        chest_cut_hz=100.0,
        reverb_wet=0.20,
        transient_boost=0.35,
    ),
    "custom_forged": VoiceSlot(
        slot_id="custom_forged",
        name="🎛️ ElevenLabs 自捏声线",
        gender_group="shared",
        pitch_semitones=0.0,
        reverb_wet=0.04,
        transient_boost=0.0,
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
        gate = float(np.clip((crest - 2.6) / 3.0, 0.0, 1.0)) if blk_peak > 0.012 else 0.0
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


class StsPlaybackFifo:
    """Lock-free-ish thread-safe PCM playback FIFO for streamed ElevenLabs STS audio."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._chunks: deque[np.ndarray] = deque()
        self._offset: int = 0
        self.busy: bool = False

    def push(self, pcm_48k: np.ndarray) -> None:
        if len(pcm_48k) == 0:
            return
        with self._lock:
            self._chunks.append(np.asarray(pcm_48k, dtype=np.float32))

    def clear(self) -> None:
        with self._lock:
            self._chunks.clear()
            self._offset = 0

    def pop_into(self, n: int) -> tuple[np.ndarray, bool]:
        out = np.zeros(n, dtype=np.float32)
        filled = 0
        with self._lock:
            while filled < n and self._chunks:
                head = self._chunks[0]
                avail = len(head) - self._offset
                take = min(n - filled, avail)
                out[filled : filled + take] = head[self._offset : self._offset + take]
                filled += take
                self._offset += take
                if self._offset >= len(head):
                    self._chunks.popleft()
                    self._offset = 0
        return out, filled > 0


class PopHarmonyEngine:
    """Real-time Speech-to-Singing Engine with YIN F0 lock + 3-voice Pop Harmony."""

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
        self._smooth_f0 = 195.0
        self._smooth_shift = 0.0
        self._motif_idx = 0
        self._note_idx = 0
        self._note_samples = 0
        self._note_dur_samples = int(0.36 * sample_rate)
        self._silence_blocks = 0
        self._vib_phase = 0.0

    def _estimate_singing_shift(self, x: np.ndarray) -> float:
        n = len(x)
        self._ring = np.roll(self._ring, -n)
        self._ring[-n:] = x
        ds = self._ring[::4]  # 12kHz
        rms = float(np.sqrt(np.mean(ds * ds)))

        if rms < 0.004:
            self._silence_blocks += 1
            if self._silence_blocks == 28:
                self._motif_idx = (self._motif_idx + int(time.time_ns() % 3) + 1) % len(self._MELODY_MOTIFS)
                self._note_idx = 0
                self._note_samples = 0
            return self._smooth_shift

        self._silence_blocks = 0
        self._note_samples += n
        if self._note_samples >= self._note_dur_samples:
            self._note_samples = 0
            self._note_idx = (self._note_idx + 1) % len(self._MELODY_MOTIFS[self._motif_idx])

        f0 = estimate_f0_yin(ds, sr=12000, fmin=80.0, fmax=330.0)
        if f0 > 0.0:
            self._smooth_f0 = 0.82 * self._smooth_f0 + 0.18 * f0

        spoken_midi = 69.0 + 12.0 * math.log2(max(self._smooth_f0, 65.0) / 440.0)
        target_midi = float(self._MELODY_MOTIFS[self._motif_idx][self._note_idx])
        while target_midi - spoken_midi > 9.0:
            target_midi -= 12.0
        while spoken_midi - target_midi > 6.0:
            target_midi += 12.0

        self._vib_phase = (self._vib_phase + 2.0 * math.pi * 5.2 * (n / self.sr)) % (2.0 * math.pi)
        vibrato = 0.18 * math.sin(self._vib_phase)

        target_shift = float(np.clip((target_midi - spoken_midi) + vibrato, -8.0, 10.0))
        self._smooth_shift = 0.78 * self._smooth_shift + 0.22 * target_shift
        return self._smooth_shift

    def process(self, x: np.ndarray, mix: float) -> np.ndarray:
        tune_st = self._estimate_singing_shift(x)
        lead = self._lead_shifter.process(x, tune_st, formant_scale=1.0)
        third = self._third_shifter.process(x, tune_st + 4.0, formant_scale=1.0)
        fifth = self._fifth_shifter.process(x, tune_st + 7.0, formant_scale=1.0)
        harmony = 0.56 * third + 0.44 * fifth
        return ((1.0 - 0.24 * mix) * lead + (0.58 * mix) * harmony).astype(np.float32)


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
        vc_fn: Optional[Callable[..., np.ndarray]] = None,
    ) -> None:
        self.sr = sample_rate
        self.slots: Dict[str, VoiceSlot] = {
            k: VoiceSlot(**{**v.__dict__, "laugh_clips": dict(v.laugh_clips)})
            for k, v in DEFAULT_SLOTS.items()
        }
        self.gender_bank: str = "female"   # "female" (少女/熟女/老妪) | "male" (少年/叔音/老者)
        self.active_slot_id: str = "girl_young"
        self.custom_sts_enabled: bool = False  # True = stream utterances through ElevenLabs STS
        self.denoise_strength: float = 0.94
        self.gate_floor_linear: float = 10.0 ** (-36.0 / 20.0)
        self.input_preamp: float = 1.8
        self.output_gain: float = 0.65
        self._gate_env: float = 0.0
        self.speaker_f0_hz: float = 0.0
        self.speaker_gender: str = "检测中"
        self.applied_shift_st: float = 0.0
        self._f0_ring = np.zeros(2048, dtype=np.float32)
        self._rasp_phase: float = 0.0
        self._tremor_phase: float = 0.0

        self.bbox = BBoxTransientDetector(sample_rate, align_delay_samples=vc_align_delay_samples)
        self.crossfader = IcOocCrossfader(sample_rate, fade_ms=15.0)
        self.laugh_mixer = LaughTriggerMixer(sample_rate)
        self.sts_fifo = StsPlaybackFifo()
        self.pitch_shifter = RubberBandStream(sample_rate, finer_r3=False)
        self.lich_soul_shifter = RubberBandStream(sample_rate, finer_r3=False)
        self.pop_harmony = PopHarmonyEngine(sample_rate)
        self.hall_reverb = SmoothHallReverb(sample_rate)
        self._vc_fn = vc_fn

        # VAD buffer for ElevenLabs phrase-level STS streaming
        self._sts_utt_chunks: List[np.ndarray] = []
        self._sts_silence_blocks: int = 0
        self.on_sts_utterance: Optional[Callable[[np.ndarray, str], None]] = None

        # Biquad filter states
        self._chest_zi = np.zeros(2, dtype=np.float64)
        self._body_zi = np.zeros(2, dtype=np.float64)
        self._pres_zi = np.zeros(2, dtype=np.float64)
        self._nasal_zi = np.zeros(2, dtype=np.float64)
        self._lp_zi = np.zeros(2, dtype=np.float64)
        self._lich_chest_zi = np.zeros(2, dtype=np.float64)
        self._lich_pres_zi = np.zeros(2, dtype=np.float64)
        self._inject_demo_laugh_clips()

    def visible_slots(self) -> List[VoiceSlot]:
        """Return the 3 same-gender age-tier presets for `self.gender_bank` + shared character/custom slots."""
        return [
            s for s in self.slots.values()
            if s.gender_group in (self.gender_bank, "shared")
        ]

    def set_gender_bank(self, bank: str) -> None:
        self.gender_bank = "male" if bank == "male" else "female"
        cur = self.slots.get(self.active_slot_id)
        if cur and cur.gender_group not in ("shared", self.gender_bank):
            self.active_slot_id = "man_young" if self.gender_bank == "male" else "girl_young"

    def _inject_demo_laugh_clips(self) -> None:
        """Load real pre-synthesized 48kHz ElevenLabs WAV laugh clips."""
        import os
        import wave

        laugh_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models", "laughs")
        fallback_map = {
            "girl_young": "gender_swap.wav",
            "woman_middle": "gender_swap.wav",
            "woman_elder": "gender_swap.wav",
            "man_young": "gender_swap.wav",
            "man_middle": "frost_deathlord.wav",
            "man_elder": "frost_deathlord.wav",
        }
        for sid, slot in self.slots.items():
            wav_p = os.path.join(laugh_dir, f"{sid}.wav")
            if not os.path.exists(wav_p) and sid in fallback_map:
                wav_p = os.path.join(laugh_dir, fallback_map[sid])
            if os.path.exists(wav_p):
                with wave.open(wav_p, "rb") as w:
                    pcm = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
                    slot.laugh_clips["belly_laugh"] = pcm
                continue
            t = np.linspace(0, 0.5, int(self.sr * 0.5), endpoint=False, dtype=np.float32)
            slot.laugh_clips["belly_laugh"] = (0.05 * np.sin(2 * math.pi * 180.0 * t) * np.exp(-5.0 * t)).astype(np.float32)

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
        alpha = 0.75 if target_g > self._gate_env else 0.12
        self._gate_env = (1.0 - alpha) * self._gate_env + alpha * target_g
        return (x * self._gate_env).astype(np.float32)

    def _apply_character_fx(self, x: np.ndarray, slot: VoiceSlot, emotion_boost: float) -> np.ndarray:
        y = x.copy()
        n = len(y)

        if slot.chest_cut_hz > 65.0:
            cb, ca = _biquad_highpass_coeffs(slot.chest_cut_hz, self.sr)
            y, self._chest_zi = _biquad_filter(y, cb, ca, self._chest_zi)

        if slot.body_hz > 60.0 and abs(slot.body_gain_db) > 0.1:
            bb, ba = _biquad_peaking_coeffs(slot.body_hz, 1.25, slot.body_gain_db, self.sr)
            y, self._body_zi = _biquad_filter(y, bb, ba, self._body_zi)

        if slot.presence_hz > 200.0 and abs(slot.presence_gain_db) > 0.1:
            pb, pa = _biquad_peaking_coeffs(slot.presence_hz, 1.35, slot.presence_gain_db, self.sr)
            y, self._pres_zi = _biquad_filter(y, pb, pa, self._pres_zi)

        if slot.rasp_drive > 0.01:
            # Goblin vocal-fry / creaky arytenoid rasp: 44Hz roughness AM + asymmetric grit overdrive
            t_idx = np.arange(n, dtype=np.float32)
            phases = self._rasp_phase + (2.0 * math.pi * 44.0 / self.sr) * t_idx
            self._rasp_phase = float((phases[-1] + 2.0 * math.pi * 44.0 / self.sr) % (2.0 * math.pi))
            rough_mod = 1.0 - (0.28 * slot.rasp_drive) * (0.5 + 0.5 * np.sin(phases))
            y = y * rough_mod
            # Asymmetric soft tube saturation creates odd+even vocal-fry harmonics ("嘶哑感")
            asym = np.tanh(y * (2.6 + 1.8 * slot.rasp_drive) + 0.14 * np.abs(y))
            y = (0.54 * asym + 0.46 * y).astype(np.float32)

        if slot.nasal_peak_hz > 200.0:
            nb, na = _biquad_peaking_coeffs(slot.nasal_peak_hz, 2.1, 8.5, self.sr)
            y, self._nasal_zi = _biquad_filter(y, nb, na, self._nasal_zi)

        if slot.age_tremor > 0.01:
            # Elderly physiological ~5.1Hz amplitude shimmer
            t_idx = np.arange(n, dtype=np.float32)
            t_ph = self._tremor_phase + (2.0 * math.pi * 5.1 / self.sr) * t_idx
            shimmer = 1.0 + (0.14 * slot.age_tremor) * np.sin(t_ph)
            y = (y * shimmer).astype(np.float32)

        if slot.lowpass_hz > 500.0:
            lpb, lpa = _biquad_lowpass_coeffs(slot.lowpass_hz, self.sr)
            y, self._lp_zi = _biquad_filter(y, lpb, lpa, self._lp_zi)

        if slot.sub_octave_mix > 0.01:
            # User-approved commit 47ab510 Blizzard Lich King recipe:
            # crisp 3.5kHz consonant articulation + 150Hz chest resonance + -0.35st dual-soul layer
            pb, pa = _biquad_peaking_coeffs(3500.0, 1.2, 5.0, self.sr)
            y, self._lich_pres_zi = _biquad_filter(y, pb, pa, self._lich_pres_zi)
            lb, la = _biquad_peaking_coeffs(150.0, 1.1, 2.5, self.sr)
            y, self._lich_chest_zi = _biquad_filter(y, lb, la, self._lich_chest_zi)
            soul = self.lich_soul_shifter.process(y, -0.35, formant_scale=0.88)
            y = 0.80 * y + 0.24 * soul

        if slot.reverb_wet > 0.01:
            y = self.hall_reverb.process(y, min(0.30, slot.reverb_wet * (0.9 + 0.2 * emotion_boost)))

        return (0.92 * np.tanh(y * (1.0 + 0.18 * emotion_boost))).astype(np.float32)

    def _update_speaker_f0(self, x: np.ndarray) -> None:
        n = len(x)
        self._f0_ring = np.roll(self._f0_ring, -n)
        self._f0_ring[-n:] = x
        ds = self._f0_ring[::4]  # 12kHz
        f0 = estimate_f0_yin(ds, sr=12000, fmin=80.0, fmax=330.0)
        if f0 > 0.0:
            self.speaker_f0_hz = round(f0 if self.speaker_f0_hz <= 0.0 else (0.80 * self.speaker_f0_hz + 0.20 * f0), 1)
            self.speaker_gender = "女声" if self.speaker_f0_hz >= 170.0 else "男声"

    def _compute_adaptive_shift(self, slot: VoiceSlot, n_samples: int) -> tuple[float, float]:
        base_st = (
            slot.male_pitch_semitones
            if (self.gender_bank == "male" and slot.male_pitch_semitones is not None)
            else slot.pitch_semitones
        )
        if slot.target_f0_hz > 0.0 and 75.0 <= self.speaker_f0_hz <= 320.0:
            base_st = float(np.clip(12.0 * math.log2(slot.target_f0_hz / self.speaker_f0_hz), -9.0, 9.5))

        if slot.age_tremor > 0.01:
            # Subtle 5.1Hz physiological pitch vibrato (+/- 0.16st) for elderly presets
            self._tremor_phase = (self._tremor_phase + 2.0 * math.pi * 5.1 * (n_samples / self.sr)) % (2.0 * math.pi)
            base_st += (0.42 * slot.age_tremor) * math.sin(self._tremor_phase)

        self.applied_shift_st = round(base_st, 1)
        return base_st, slot.formant_scale

    def _capture_sts_vad(self, clean_ooc: np.ndarray, voice_id: str) -> None:
        rms = float(np.sqrt(np.mean(clean_ooc * clean_ooc)))
        speaking = rms >= (self.gate_floor_linear * 1.15)
        if speaking:
            self._sts_silence_blocks = 0
            if len(self._sts_utt_chunks) < 750:  # Max 7.5s per phrase
                self._sts_utt_chunks.append(clean_ooc.copy())
            if len(self._sts_utt_chunks) >= 750:
                self._flush_sts_utterance(voice_id)
        elif self._sts_utt_chunks:
            self._sts_silence_blocks += 1
            self._sts_utt_chunks.append(clean_ooc.copy())
            if self._sts_silence_blocks >= 34:  # ~340ms natural phrase pause -> stream to ElevenLabs STS!
                self._flush_sts_utterance(voice_id)

    def _flush_sts_utterance(self, voice_id: str) -> None:
        chunks = self._sts_utt_chunks
        self._sts_utt_chunks = []
        self._sts_silence_blocks = 0
        if len(chunks) < 48 or self.on_sts_utterance is None:  # Require >= 0.48s speech
            return
        utt_48k = np.concatenate(chunks)
        if float(np.sqrt(np.mean(utt_48k * utt_48k))) < self.gate_floor_linear * 0.9:
            return
        self.on_sts_utterance(utt_48k, voice_id)

    def process_block(self, pcm_in: np.ndarray) -> np.ndarray:
        x_raw = np.asarray(pcm_in, dtype=np.float32)
        n = len(x_raw)
        x = np.tanh(x_raw * self.input_preamp).astype(np.float32)
        clean_ooc = self._denoise_nearfield(x)
        transients, _ = self.bbox.process(x)
        self._update_speaker_f0(clean_ooc)

        slot = self.active_slot

        # Cloud ElevenLabs live phrase-STS mode (100% genuine neural cross-gender/custom timbre)
        if (
            self.crossfader.target_ic
            and self.custom_sts_enabled
            and slot.slot_id == "custom_forged"
            and slot.elevenlabs_voice_id
        ):
            self._capture_sts_vad(clean_ooc, slot.elevenlabs_voice_id)
            sts_audio, has_sts = self.sts_fifo.pop_into(n)
            # Soft -22dB self-cue while talking so speaker feels mic is live without DAF speech-jamming
            ic_voice = sts_audio if has_sts else (clean_ooc * 0.08).astype(np.float32)
            ic_voice = self.laugh_mixer.mix(ic_voice)
            mixed = self.crossfader.mix(ic_voice, clean_ooc)
            return np.clip(mixed * self.output_gain, -0.88, 0.88).astype(np.float32)

        rms_db = 20.0 * math.log10(float(np.sqrt(np.mean(clean_ooc * clean_ooc)) + 1e-6))
        emotion_boost = float(np.clip((rms_db + 34.0) / 22.0, 0.0, 1.0))

        shift_st, formant = self._compute_adaptive_shift(slot, n)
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
