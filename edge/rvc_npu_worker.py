"""Asynchronous non-blocking RK3588 NPU RVC engine for <95ms real-time voice dock.

Runs a dedicated inference worker thread so the 10ms ALSA duplex I/O loop never blocks:
- Input ring accumulates 48kHz PCM, downsamples 3:1 -> 16kHz (`2640 samples = 165ms -> 8 ContentVec frames`)
- Swift F0 + ContentVec INT8 + RKNNLite 3-core NPU (`husband_16.fp16.rknn`) run every 80ms hop
- Outputs 3840 samples (80ms @ 48kHz) with 15ms SOLA crossfade into the playback ring
"""

from __future__ import annotations

import math
import threading
import time
from collections import deque
from typing import Optional

import numpy as np
import onnxruntime as ort


class NpuRvcWorker:
    """Real-time RVC inference worker backed by RKNNLite NPU + ONNX ContentVec/Swift."""

    def __init__(
        self,
        contentvec_onnx: str,
        swift_onnx: str,
        rknn_path: str,
        hop_ms: int = 80,
        model_sr: int = 32000,
        target_sr: int = 48000,
    ) -> None:
        from rknnlite.api import RKNNLite

        self.model_sr = model_sr
        self.upp = model_sr // 100  # 320 for 32kHz, 480 for 48kHz
        self.target_sr = target_sr
        self.hop_48k = int(target_sr * hop_ms / 1000)
        self.hop_model = int(model_sr * hop_ms / 1000)
        self.hop_16k = int(16000 * hop_ms / 1000)
        self.win_16k = 2640                              # 165ms -> 8 ContentVec frames -> 16 RVC frames
        self.sola_len = min(self.hop_48k // 3, int(0.018 * target_sr))

        so = ort.SessionOptions()
        so.intra_op_num_threads = 4
        so.inter_op_num_threads = 1
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self.cv_sess = ort.InferenceSession(contentvec_onnx, sess_options=so, providers=["CPUExecutionProvider"])
        self.f0_sess = ort.InferenceSession(swift_onnx, sess_options=so, providers=["CPUExecutionProvider"])
        self.cv_in = self.cv_sess.get_inputs()[0].name
        self._rknn_path = rknn_path
        self.lite = None
        self._ready_ev = threading.Event()
        self._init_err: Optional[Exception] = None

        self._in_ring_16k = np.zeros(self.win_16k, dtype=np.float32)
        self._in_accum_16k: deque[float] = deque(maxlen=self.hop_16k * 4)
        self._out_fifo: deque[float] = deque(maxlen=self.hop_48k * 6)
        self._sola_tail = np.zeros(self.sola_len, dtype=np.float32)
        self._lock = threading.Lock()
        self._event = threading.Event()
        self._stop = threading.Event()

        self.pitch_shift_st: float = 0.0
        self.last_infer_ms: float = 0.0
        self._sin_phase = 0.0

        self._thread = threading.Thread(target=self._worker_loop, name="rvc-npu-worker", daemon=True)
        self._thread.start()
        self._ready_ev.wait(timeout=10.0)
        if self._init_err is not None:
            raise self._init_err
        self.underruns = 0
        self._primed = False

    @staticmethod
    def _hz_to_mel_coarse(f0: np.ndarray) -> np.ndarray:
        f0_mel = 1127.0 * np.log(1.0 + f0 / 700.0)
        f0_mel_min = 1127.0 * math.log(1.0 + 50.0 / 700.0)
        f0_mel_max = 1127.0 * math.log(1.0 + 1100.0 / 700.0)
        voiced = f0 > 1.0
        out = np.ones_like(f0, dtype=np.int64)
        scaled = (f0_mel[voiced] - f0_mel_min) * 254.0 / (f0_mel_max - f0_mel_min) + 1.0
        out[voiced] = np.clip(np.rint(scaled), 1, 255).astype(np.int64)
        return out

    def _build_harmonic_source(self, f0_16: np.ndarray, upp: int = 480) -> np.ndarray:
        """Fast vectorized sine+noise harmonic excitation source [1, 1, 16 * 480]."""
        total = len(f0_16) * upp
        f0_up = np.repeat(f0_16, upp)
        voiced = f0_up > 1.0
        phase_inc = np.where(voiced, 2.0 * math.pi * f0_up / self.model_sr, 0.0)
        phases = self._sin_phase + np.cumsum(phase_inc)
        self._sin_phase = float(phases[-1] % (2.0 * math.pi))
        sine = np.where(voiced, 0.1 * np.sin(phases), 0.0)
        noise = np.random.normal(0.0, 0.003, size=total)
        return (sine + noise).astype(np.float32)[None, None, :]

    def push_and_pull(self, block_48k: np.ndarray, pitch_shift_st: float) -> np.ndarray:
        self.pitch_shift_st = pitch_shift_st
        # Decimate 48kHz -> 16kHz (3:1)
        x16 = block_48k[::3]
        with self._lock:
            self._in_accum_16k.extend(x16.tolist())
            if len(self._in_accum_16k) >= self.hop_16k:
                self._event.set()
            n = len(block_48k)
            if not self._primed:
                if len(self._out_fifo) >= self.hop_48k:
                    self._primed = True
                else:
                    return np.zeros_like(block_48k, dtype=np.float32)
            if len(self._out_fifo) >= n:
                return np.array([self._out_fifo.popleft() for _ in range(n)], dtype=np.float32)
            self.underruns += 1
        return np.zeros_like(block_48k, dtype=np.float32)

    def _worker_loop(self) -> None:
        from concurrent.futures import ThreadPoolExecutor
        from rknnlite.api import RKNNLite

        try:
            self.lite = RKNNLite(verbose=False)
            if self.lite.load_rknn(self._rknn_path) != 0:
                raise RuntimeError(f"Failed to load RKNN model: {self._rknn_path}")
            if self.lite.init_runtime(core_mask=RKNNLite.NPU_CORE_0_1_2) != 0:
                raise RuntimeError("Failed to init RKNNLite 3-core NPU runtime")
        except Exception as exc:
            self._init_err = exc
            self._ready_ev.set()
            return
        self._ready_ev.set()

        rnd = np.random.normal(0.0, 1.0, size=(1, 192, 16)).astype(np.float32)
        feat_pool = ThreadPoolExecutor(max_workers=2)
        prev_inputs = None

        while not self._stop.is_set():
            self._event.wait(timeout=0.05)
            self._event.clear()
            while not self._stop.is_set():
                with self._lock:
                    if len(self._in_accum_16k) < self.hop_16k:
                        break
                    hop16 = np.array([self._in_accum_16k.popleft() for _ in range(self.hop_16k)], dtype=np.float32)
                    shift_st = self.pitch_shift_st

                t0 = time.perf_counter()
                self._in_ring_16k = np.roll(self._in_ring_16k, -len(hop16))
                self._in_ring_16k[-len(hop16) :] = hop16

                is_silent = float(np.sqrt(np.mean(self._in_ring_16k ** 2))) < 0.0008
                if is_silent:
                    if prev_inputs is not None:
                        out_wav = self.lite.inference(inputs=prev_inputs)[0].reshape(-1)
                        prev_inputs = None
                        self._push_audio_hop(out_wav)
                    with self._lock:
                        self._out_fifo.extend([0.0] * self.hop_48k)
                    continue

                wav_copy = self._in_ring_16k[None, :].copy()
                fut_cv = feat_pool.submit(self.cv_sess.run, None, {self.cv_in: wav_copy})
                fut_f0 = feat_pool.submit(
                    self.f0_sess.run,
                    None,
                    {
                        "audio": wav_copy,
                        "fmin": np.array(50.0, dtype=np.float32),
                        "fmax": np.array(900.0, dtype=np.float32),
                    },
                )
                # Run RKNN on worker thread concurrently while feat_pool extracts next hop!
                if prev_inputs is not None:
                    out_wav = self.lite.inference(inputs=prev_inputs)[0].reshape(-1)
                    self._push_audio_hop(out_wav)

                feats = fut_cv.result()[0]
                f0_raw, conf = fut_f0.result()
                feats8 = feats[:, -8:, :] if feats.shape[1] >= 8 else np.pad(feats, ((0, 0), (8 - feats.shape[1], 0), (0, 0)))
                phone = np.repeat(feats8, 2, axis=1).astype(np.float32)

                f0_1d = f0_raw[0].astype(np.float32)
                f0_1d[conf[0] < 0.30] = 0.0
                if abs(shift_st) > 0.05:
                    f0_1d = f0_1d * (2.0 ** (shift_st / 12.0))
                f0_16 = np.interp(np.linspace(0, max(1, len(f0_1d) - 1), 16), np.arange(len(f0_1d)), f0_1d).astype(np.float32)

                pitch = self._hz_to_mel_coarse(f0_16)[None, :]
                source = self._build_harmonic_source(f0_16, upp=self.upp)
                prev_inputs = [phone, pitch, source, rnd]
                self.last_infer_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        if self.lite is not None:
            self.lite.release()

    def _push_audio_hop(self, out_wav: np.ndarray) -> None:
        hop_m = out_wav[-self.hop_model :].astype(np.float32)
        if self.model_sr != self.target_sr:
            x_old = np.arange(len(hop_m), dtype=np.float64)
            x_new = np.linspace(0, max(1, len(hop_m) - 1), self.hop_48k)
            hop_out = np.interp(x_new, x_old, hop_m).astype(np.float32)
        else:
            hop_out = hop_m
        hop_out = np.tanh(hop_out * 3.8) * 0.85
        fade = np.linspace(0.0, 1.0, self.sola_len, dtype=np.float32)
        hop_out[: self.sola_len] = self._sola_tail * (1.0 - fade) + hop_out[: self.sola_len] * fade
        self._sola_tail = hop_out[-self.sola_len :].copy()
        with self._lock:
            self._out_fifo.extend(hop_out.tolist())

    def close(self) -> None:
        self._stop.set()
        self._event.set()
        self._thread.join(timeout=1.5)
