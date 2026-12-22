"""Lightweight on-board HTTP Touch Console & Cloud Model Receiver for Khadas Edge2.

Serves BOTH:
1. Smartphone Fullscreen Companion UI (over 5G hotspot / USB tethering)
2. On-board MIPI/HDMI Touchscreen Kiosk (`chromium --kiosk http://127.0.0.1:8080`)
"""

from __future__ import annotations

import argparse
import json
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, Optional

from edge.alsa_duplex import AlsaDuplexRunner
from edge.audio_devices import list_alsa_devices, select_io_pair
from edge.dsp_pipeline import EdgeVoicePipeline, VoiceSlot
import os
import numpy as np
from cloud.elevenlabs_client import (
    STYLE_PRESET_PROMPTS,
    design_voice_previews,
    float32_to_wav_bytes,
    save_designed_voice,
    synthesize_laugh_pcm,
)


TOUCH_UI_HTML = """<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1,maximum-scale=1,user-scalable=no"/>
<meta name="apple-mobile-web-app-capable" content="yes"/>
<title>Khadas AI Voice Dock · CES</title>
<style>
  :root { --bg:#0b0f17; --card:#151c2c; --ic:#38bdf8; --ooc:#64748b; --acc:#a855f7; --txt:#f1f5f9; }
  * { box-sizing:border-box; user-select:none; -webkit-tap-highlight-color:transparent; }
  body { margin:0; font-family:-apple-system,BlinkMacSystemFont,sans-serif; background:var(--bg); color:var(--txt); padding:14px; }
  .banner { display:flex; justify-content:space-between; align-items:center; padding:12px 16px; border-radius:14px; margin-bottom:12px; border:2px solid var(--ic); background:#0f172a; }
  .banner.ooc { border-color:var(--ooc); opacity:0.85; }
  .icooc-btn { width:100%; padding:22px; border:none; border-radius:16px; font-size:22px; font-weight:800; cursor:pointer; margin-bottom:14px; color:#081018; background:var(--ic); }
  .icooc-btn.ooc { background:#475569; color:#f8fafc; }
  .grid { display:grid; grid-template-columns:1fr 1fr; gap:10px; margin-bottom:14px; }
  .slot { padding:16px 12px; border-radius:14px; background:var(--card); border:2px solid transparent; color:var(--txt); font-size:15px; font-weight:700; text-align:left; cursor:pointer; }
  .slot.active { border-color:var(--acc); background:#1e1b4b; }
  .forge { background:var(--card); border-radius:14px; padding:14px; }
  input, button { font-size:15px; }
  .prompt { width:100%; padding:11px; border-radius:10px; border:1px solid #334155; background:#090d16; color:#fff; margin:8px 0; }
  .row { display:flex; gap:8px; }
  .act { flex:1; padding:12px; border-radius:10px; border:none; font-weight:700; background:var(--acc); color:#fff; cursor:pointer; }
  .laugh { background:#ea580c; }
  .meta { font-size:12px; color:#94a3b8; margin-top:8px; }
</style>
</head>
<body>
  <div id="banner" class="banner">
    <div><strong id="modeLabel">IC · 角色入戏态</strong><div id="ioInfo" class="meta">检测板载音频接口中...</div></div>
    <div id="activeName" style="font-weight:700;color:#38bdf8;">Frost Deathlord</div>
  </div>

  <button id="icBtn" class="icooc-btn" onclick="toggleIc()">⚔️ 一键切换 IC / OOC (当前: IC 入戏)</button>

  <div class="forge" style="margin-bottom:12px;">
    <div style="display:flex;justify-content:space-between;align-items:center;">
      <span style="font-weight:700;">🎧 安全监听音量: <span id="volLabel">35%</span></span>
      <span id="meterLabel" class="meta" style="margin:0;">IN: -100dB | OUT: -100dB | 0.0ms</span>
    </div>
    <input id="volSlider" type="range" min="10" max="75" value="35" style="width:100%;margin-top:8px;" oninput="setVol(this.value)"/>
    <div class="row" style="margin-top:10px;">
      <button id="micOnboardBtn" class="act" style="background:#334155;" onclick="setMicSrc('auto')">🎤 专用/板载麦</button>
      <button id="micHeadsetBtn" class="act" style="background:#334155;" onclick="setMicSrc('headset')">🎧 临时用耳机麦</button>
      <button id="swapDirBtn" class="act" style="background:#1e293b;" onclick="toggleSwapDir()">⇄ 变声方向: 女→男</button>
    </div>
  </div>

  <div id="slots" class="grid"></div>

  <div class="forge">
    <div style="font-weight:700;">🎙️ 20s 真实采声 + 8765 同款生成样本选声上板</div>
    <div class="row" style="margin:8px 0;">
      <button class="act" style="background:#1e293b;" onclick="pickPreset('gender_swap', '自然性别转换：保留本人语调，音色变为自然磁性异性')">性别转换</button>
      <button class="act" style="background:#1e293b;" onclick="pickPreset('frost_deathlord', '冰封巫妖王：低沉沙哑带寒冰死亡压迫感')">巫妖王</button>
      <button class="act" style="background:#1e293b;" onclick="pickPreset('goblin', '地精/鱼人：尖细滑稽沙哑鼻音，语速狡黠')">地精</button>
      <button class="act" style="background:#1e293b;" onclick="pickPreset('pop_harmony', '豪华Pop歌手：清亮通透带呼吸感与演唱会磁性')">豪华Pop</button>
    </div>
    <input id="prompt" class="prompt" placeholder="或输入英文/中文风格描述，例如：Deep gravelly dwarven tavern keeper"/>
    <div class="row">
      <button id="recBtn" class="act" onclick="startVoiceprint20s()">🎙️ 录 20s 声纹并生成 3 组样本</button>
      <button class="act laugh" onclick="triggerLaugh()">😂 测试“哈哈哈”真笑</button>
    </div>
    <div id="candidates" style="margin-top:10px;display:flex;flex-direction:column;gap:8px;"></div>
    <div id="statusMsg" class="meta">实时链路 100% 板端离线运行；点击录音后直接对着当前麦克风朗读 20 秒。</div>
  </div>

<script>
let state = { ic_mode: true, active_slot: "frost_deathlord", slots: [] };
async function refresh() {
  const r = await fetch("/api/state");
  state = await r.json();
  render();
}
function render() {
  const b = document.getElementById("banner");
  const btn = document.getElementById("icBtn");
  b.className = state.ic_mode ? "banner" : "banner ooc";
  btn.className = state.ic_mode ? "icooc-btn" : "icooc-btn ooc";
  document.getElementById("modeLabel").textContent = state.ic_mode ? "IC · 角色入戏态 (<95ms 端侧)" : "OOC · 玩家场外原声 (报骰/规则)";
  btn.textContent = state.ic_mode ? "⚔️ 一键切 OOC 原声 (当前: IC 入戏)" : "🎭 一键切回 IC 角色 (当前: OOC 场外)";
  document.getElementById("ioInfo").textContent = `输入: ${state.input_dev} | 输出: ${state.output_dev} (${state.audio_running ? "LIVE" : "IDLE"})`;
  if (state.hw_volume_pct !== undefined) {
    document.getElementById("volLabel").textContent = state.hw_volume_pct + "%";
    document.getElementById("volSlider").value = state.hw_volume_pct;
  }
  document.getElementById("micOnboardBtn").style.background = state.mic_source === "auto" ? "#0284c7" : "#334155";
  document.getElementById("micHeadsetBtn").style.background = state.mic_source === "headset" ? "#0284c7" : "#334155";
  document.getElementById("swapDirBtn").textContent = state.swap_dir === "m2f" ? "⇄ 变声方向: 男→女" : "⇄ 变声方向: 女→男";
  document.getElementById("meterLabel").textContent = `IN: ${state.in_peak_db}dB | OUT: ${state.out_peak_db}dB | 基频:${state.speaker_f0_hz}Hz(${state.speaker_gender} ${state.applied_shift_st>=0?'+':''}${state.applied_shift_st}st)`;
  const grid = document.getElementById("slots");
  grid.innerHTML = "";
  for (const s of state.slots) {
    if (s.slot_id === state.active_slot) document.getElementById("activeName").textContent = s.name;
    const el = document.createElement("button");
    el.className = "slot" + (s.slot_id === state.active_slot ? " active" : "");
    el.textContent = s.name;
    el.onclick = async () => {
      await fetch("/api/slot", {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify({slot_id:s.slot_id})});
      refresh();
    };
    grid.appendChild(el);
  }
}
async function toggleIc() {
  await fetch("/api/ic_ooc", {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify({ic_mode:!state.ic_mode})});
  refresh();
}
async function triggerLaugh() {
  const r = await fetch("/api/laugh", {method:"POST"});
  const d = await r.json();
  document.getElementById("statusMsg").textContent = d.message;
}
let selectedStyleKey = "";
function pickPreset(key, txt) {
  selectedStyleKey = key;
  document.getElementById("prompt").value = txt;
}
async function startVoiceprint20s() {
  const btn = document.getElementById("recBtn");
  const p = document.getElementById("prompt").value.trim() || "自然性别转换，磁性清晰";
  btn.disabled = true;
  document.getElementById("candidates").innerHTML = "";
  await fetch("/api/record/start", {method:"POST"});
  for (let sec = 20; sec >= 1; sec--) {
    btn.textContent = `🔴 板端正在采声 (${sec}s)... 请自然朗读`;
    await new Promise(r => setTimeout(r, 1000));
  }
  btn.textContent = "☁️ 正在上传 20s 声纹生成 3 组试听样本...";
  document.getElementById("statusMsg").textContent = "正在调用云端生成 3 组调音样本，约 8-12 秒...";
  try {
    const r = await fetch("/api/forge/design", {
      method:"POST",
      headers:{"Content-Type":"application/json"},
      body:JSON.stringify({prompt:p, style_key:selectedStyleKey})
    });
    const d = await r.json();
    if (!r.ok || !d.previews) throw new Error(d.error || "生成失败");
    const box = document.getElementById("candidates");
    d.previews.forEach((cand, idx) => {
      const row = document.createElement("div");
      row.style.cssText = "display:flex;align-items:center;gap:8px;background:#0f172a;padding:8px;border-radius:10px;";
      const aud = document.createElement("audio");
      aud.controls = true;
      aud.src = `data:${cand.media_type};base64,${cand.audio_base_64}`;
      aud.style.flex = "1";
      const useBtn = document.createElement("button");
      useBtn.className = "act";
      useBtn.style.flex = "0 0 auto";
      useBtn.textContent = `选样本 ${idx+1} 上板`;
      useBtn.onclick = () => selectCandidate(cand.generated_voice_id, p);
      row.appendChild(aud);
      row.appendChild(useBtn);
      box.appendChild(row);
    });
    document.getElementById("statusMsg").textContent = `已生成 ${d.previews.length} 组样本（参考录音 ${d.rec_seconds}s），试听后点击“选样本上板”！`;
  } catch (e) {
    document.getElementById("statusMsg").textContent = "样本生成失败: " + e.message;
  }
  btn.disabled = false;
  btn.textContent = "🎙️ 录 20s 声纹并生成 3 组样本";
}
async function selectCandidate(genId, promptTxt) {
  document.getElementById("statusMsg").textContent = "正在保存选定音色并生成专属真笑切片注入板端...";
  const r = await fetch("/api/forge/select", {
    method:"POST",
    headers:{"Content-Type":"application/json"},
    body:JSON.stringify({generated_voice_id:genId, prompt:promptTxt})
  });
  const d = await r.json();
  document.getElementById("statusMsg").textContent = d.message || "已锁定上板！";
  refresh();
}
let _volTimer = null;
function setVol(v) {
  document.getElementById("volLabel").textContent = v + "%";
  clearTimeout(_volTimer);
  _volTimer = setTimeout(() => {
    fetch("/api/volume", {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify({volume_pct:Number(v)})});
  }, 80);
}
async function setMicSrc(src) {
  await fetch("/api/input_source", {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify({source:src})});
  refresh();
}
async function toggleSwapDir() {
  const next = (state.swap_dir === "m2f") ? "f2m" : "m2f";
  await fetch("/api/swap_dir", {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify({dir:next})});
  refresh();
}
setInterval(refresh, 1000);
refresh();
</script>
</body>
</html>
"""


class DockStateController:
    def __init__(self, start_audio: bool = True, initial_vol_pct: int = 55) -> None:
        self.npu_rvc = None
        self.recording_active = False
        self._rec_chunks: list[np.ndarray] = []
        cv_p = "models/contentvec_int8.onnx"
        f0_p = "models/swift.onnx"
        rknn_lich = "models/lich_king_32k_16.fp16.rknn"
        rknn_fallback = "models/husband_16.fp16.rknn"
        rknn_p = rknn_lich if os.path.exists(rknn_lich) else rknn_fallback
        model_sr = 32000 if rknn_p == rknn_lich else 48000
        hop_ms = 90 if model_sr == 32000 else 120
        if os.path.exists(cv_p) and os.path.exists(f0_p) and os.path.exists(rknn_p):
            try:
                from edge.rvc_npu_worker import NpuRvcWorker
                self.npu_rvc = NpuRvcWorker(cv_p, f0_p, rknn_p, hop_ms=hop_ms, model_sr=model_sr, target_sr=48000)
                print(f"[khadas-voice-dock] Loaded RK3588 NPU RVC engine ({model_sr}Hz):", rknn_p)
            except Exception as exc:
                print("[khadas-voice-dock] NPU RVC load skipped:", exc)

        def _vc_hook(audio_48k, slot, _emo, shift_st, formant):
            if self.npu_rvc is not None and slot.slot_id == "frost_deathlord":
                return self.npu_rvc.push_and_pull(audio_48k, shift_st)
            if slot.harmony_mix > 0.01:
                return self.pipeline.pop_harmony.process(audio_48k, slot.harmony_mix)
            return self.pipeline.pitch_shifter.process(audio_48k, shift_st, formant_scale=formant)

        self.pipeline = EdgeVoicePipeline(
            sample_rate=48000,
            vc_fn=_vc_hook,
        )
        self.lock = threading.Lock()
        self.last_forge_prompt: str = ""
        self.hw_volume_pct: int = max(10, min(75, initial_vol_pct))
        self.mic_source: str = "auto"  # "auto" (USB dynamic/onboard PDM) | "headset" (USB-C inline mic)
        self.swap_dir: str = "f2m"     # "f2m" (female->male) | "m2f" (male->female)
        self.runner: Optional[AlsaDuplexRunner] = None
        self.pinned_in_name = "未检测到麦克风"
        self.pinned_out_name = "待插入 USB-C 耳机"
        self._out_card: Optional[int] = None
        if start_audio:
            self.start_audio_loop()

    def _on_audio_block(self, mono_48k: np.ndarray) -> np.ndarray:
        if self.recording_active:
            # Cap at 25 seconds @ 48kHz
            if len(self._rec_chunks) < 2500:
                self._rec_chunks.append(mono_48k.copy())
        return self.pipeline.process_block(mono_48k)

    def start_recording(self) -> None:
        with self.lock:
            self._rec_chunks = []
            self.recording_active = True

    def stop_recording_wav_16k(self) -> tuple[Optional[bytes], float]:
        with self.lock:
            self.recording_active = False
            chunks = list(self._rec_chunks)
        if not chunks:
            return None, 0.0
        full_48k = np.concatenate(chunks)
        dur = round(len(full_48k) / 48000.0, 1)
        wav_bytes = float32_to_wav_bytes(full_48k[::3], sample_rate=16000)
        return wav_bytes, dur

    def _apply_safe_mixer(self, card: int, vol_pct: int, enable_headset_mic: bool = False) -> None:
        vol_pct = max(10, min(75, int(vol_pct)))
        self.hw_volume_pct = vol_pct
        for ctrl in ("PCM", "Headphone", "Speaker", "Master"):
            subprocess.run(["amixer", "-c", str(card), "sset", ctrl, f"{vol_pct}%", "unmute"], capture_output=True)
        if enable_headset_mic:
            subprocess.run(["amixer", "-c", str(card), "sset", "Mic", "100%", "unmute"], capture_output=True)
        else:
            subprocess.run(["amixer", "-c", str(card), "sset", "Mic", "0%", "mute"], capture_output=True)

    def start_audio_loop(self) -> None:
        if self.runner is not None:
            self.runner.stop()
            self.runner = None
        caps, plays = list_alsa_devices()
        mic, hp = select_io_pair(caps, plays)
        if self.mic_source == "headset" and hp is not None:
            headset_cap = next((c for c in caps if c.card == hp.card), None)
            if headset_cap is not None:
                mic = headset_cap
        if mic:
            self.pinned_in_name = f"{mic.hw_id} ({mic.card_id})"
        if hp:
            self.pinned_out_name = f"{hp.hw_id} ({hp.card_id})"
            self._out_card = hp.card
        # Only start live monitor when a real USB headset/DAC (non-HDMI/DP) is attached
        if mic and hp and not any(k in hp.card_id.lower() for k in ("rockchipdp", "rockchiphdmi")):
            use_headset_mic = (mic.card == hp.card)
            self._apply_safe_mixer(hp.card, self.hw_volume_pct, enable_headset_mic=use_headset_mic)
            self.runner = AlsaDuplexRunner(
                capture_hw=mic.hw_id,
                playback_hw=hp.hw_id,
                process_cb=self._on_audio_block,
                sample_rate=48000,
                block_frames=480,
                in_channels=2,
                out_channels=2,
            )
            self.runner.start()

    def set_mic_source(self, src: str) -> None:
        if src not in ("auto", "headset"):
            return
        self.mic_source = src
        self.start_audio_loop()

    def set_volume(self, vol_pct: int) -> None:
        vol_pct = max(10, min(75, int(vol_pct)))
        self.hw_volume_pct = vol_pct
        if self._out_card is not None:
            for ctrl in ("PCM", "Headphone", "Speaker", "Master"):
                subprocess.run(["amixer", "-c", str(self._out_card), "sset", ctrl, f"{vol_pct}%", "unmute"], capture_output=True)

    def snapshot(self) -> Dict[str, Any]:
        with self.lock:
            return {
                "ic_mode": self.pipeline.crossfader.target_ic,
                "active_slot": self.pipeline.active_slot_id,
                "input_dev": self.pinned_in_name,
                "output_dev": self.pinned_out_name,
                "audio_running": bool(self.runner and self.runner.running),
                "audio_error": self.runner.last_error if self.runner else "",
                "in_peak_db": self.runner.in_peak_db if self.runner else -100.0,
                "out_peak_db": self.runner.out_peak_db if self.runner else -100.0,
                "loop_ms": self.runner.loop_ms if self.runner else 0.0,
                "hw_volume_pct": self.hw_volume_pct,
                "mic_source": self.mic_source,
                "swap_dir": self.swap_dir,
                "speaker_f0_hz": self.pipeline.speaker_f0_hz,
                "speaker_gender": self.pipeline.speaker_gender,
                "applied_shift_st": self.pipeline.applied_shift_st,
                "slots": [
                    {"slot_id": s.slot_id, "name": s.name, "pitch": s.pitch_semitones}
                    for s in self.pipeline.slots.values()
                ],
                "last_forge_prompt": self.last_forge_prompt,
                "ts": time.time(),
            }


def make_handler(ctrl: DockStateController):
    class Handler(BaseHTTPRequestHandler):
        def _send_json(self, payload: Dict[str, Any], code: int = 200) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _read_json(self) -> Dict[str, Any]:
            n = int(self.headers.get("Content-Length", "0") or "0")
            return json.loads(self.rfile.read(n).decode("utf-8")) if n > 0 else {}

        def do_GET(self) -> None:
            if self.path == "/" or self.path.startswith("/index.html"):
                raw = TOUCH_UI_HTML.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return
            if self.path == "/api/state":
                self._send_json(ctrl.snapshot())
                return
            self._send_json({"error": "not_found"}, 404)

        def do_POST(self) -> None:
            data = self._read_json()
            if self.path == "/api/ic_ooc":
                with ctrl.lock:
                    ctrl.pipeline.set_ic_mode(bool(data.get("ic_mode", True)))
                self._send_json(ctrl.snapshot())
                return
            if self.path == "/api/slot":
                sid = str(data.get("slot_id", ""))
                with ctrl.lock:
                    if sid in ctrl.pipeline.slots:
                        ctrl.pipeline.active_slot_id = sid
                self._send_json(ctrl.snapshot())
                return
            if self.path == "/api/laugh":
                with ctrl.lock:
                    ok = ctrl.pipeline.trigger_paralinguistic_laugh(0.9)
                msg = "已触发角色专属真笑切片混流" if ok else "当前槽位尚未加载真笑切片（待云端/基模包注入）"
                self._send_json({"ok": ok, "message": msg})
                return
            if self.path == "/api/volume":
                ctrl.set_volume(int(data.get("volume_pct", 35)))
                self._send_json(ctrl.snapshot())
                return
            if self.path == "/api/input_source":
                ctrl.set_mic_source(str(data.get("source", "auto")))
                self._send_json(ctrl.snapshot())
                return
            if self.path == "/api/swap_dir":
                d = str(data.get("dir", "f2m"))
                with ctrl.lock:
                    ctrl.swap_dir = "m2f" if d == "m2f" else "f2m"
                    gs = ctrl.pipeline.slots["gender_swap"]
                    lk = ctrl.pipeline.slots["frost_deathlord"]
                    if ctrl.swap_dir == "m2f":
                        gs.pitch_semitones = 7.5
                        gs.formant_scale = 1.24
                        gs.chest_cut_hz = 200.0
                        gs.name = "性别转换 (男→女 · 零原声泄露)"
                        lk.pitch_semitones = -1.5
                        lk.formant_scale = 0.84
                    else:
                        gs.pitch_semitones = -7.5
                        gs.formant_scale = 0.76
                        gs.chest_cut_hz = 60.0
                        gs.name = "性别转换 (女→男 · 零原声泄露)"
                        lk.pitch_semitones = -8.5
                        lk.formant_scale = 0.78
                self._send_json(ctrl.snapshot())
                return
            if self.path == "/api/record/start":
                ctrl.start_recording()
                self._send_json({"ok": True})
                return
            if self.path == "/api/forge/design":
                try:
                    raw_prompt = str(data.get("prompt", "")).strip()
                    style_key = str(data.get("style_key", "")).strip()
                    desc = STYLE_PRESET_PROMPTS.get(style_key, raw_prompt)
                    if style_key and raw_prompt:
                        desc = f"{STYLE_PRESET_PROMPTS[style_key]} ({raw_prompt})"
                    wav_bytes, dur = ctrl.stop_recording_wav_16k()
                    previews = design_voice_previews(
                        voice_description=desc or "Warm expressive fantasy character voice",
                        reference_wav_bytes=wav_bytes,
                        prompt_strength=0.65,
                    )
                    self._send_json({"ok": True, "rec_seconds": dur, "previews": previews})
                except Exception as exc:
                    self._send_json({"ok": False, "error": str(exc)}, 500)
                return
            if self.path == "/api/forge/select":
                try:
                    gen_id = str(data["generated_voice_id"])
                    prompt_txt = str(data.get("prompt", "Custom Voice"))
                    saved = save_designed_voice(f"Dock-{int(time.time())}", prompt_txt, gen_id)
                    vid = saved["voice_id"]
                    laugh_pcm = synthesize_laugh_pcm(vid, target_sr=48000)
                    with ctrl.lock:
                        ctrl.last_forge_prompt = prompt_txt
                        slot = VoiceSlot(slot_id="custom_forged", name=f"Custom · {prompt_txt[:10]}")
                        slot.laugh_clips["belly_laugh"] = laugh_pcm
                        ctrl.pipeline.slots["custom_forged"] = slot
                        ctrl.pipeline.active_slot_id = "custom_forged"
                    self._send_json({"ok": True, "voice_id": vid, "message": f"已保存音色 {vid[:8]} 并注入专属真笑切片！(点击测试哈哈哈可听)"})
                except Exception as exc:
                    self._send_json({"ok": False, "error": str(exc)}, 500)
                return
            if self.path == "/api/forge_stub":
                with ctrl.lock:
                    ctrl.last_forge_prompt = str(data.get("prompt", ""))
                    ctrl.pipeline.slots["custom_forged"] = VoiceSlot(
                        slot_id="custom_forged",
                        name=f"Custom · {ctrl.last_forge_prompt[:12]}",
                    )
                self._send_json({"ok": True})
                return
            self._send_json({"error": "not_found"}, 404)

        def log_message(self, fmt: str, *args: Any) -> None:
            return

    return Handler


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8080)
    args = ap.parse_args()
    ctrl = DockStateController()
    srv = ThreadingHTTPServer((args.host, args.port), make_handler(ctrl))
    print(f"[khadas-voice-dock] Touch & Phone Companion UI listening on http://{args.host}:{args.port}")
    srv.serve_forever()


if __name__ == "__main__":
    main()
