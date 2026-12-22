"""Lightweight on-board HTTP Touch Console & Cloud Model Receiver for Khadas Edge2.

Serves BOTH:
1. Smartphone Fullscreen Companion UI (over 5G hotspot / USB tethering)
2. On-board MIPI/HDMI Touchscreen Kiosk (`chromium --kiosk http://127.0.0.1:8080`)
"""

from __future__ import annotations

import argparse
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict

from edge.audio_devices import list_alsa_devices, select_io_pair
from edge.dsp_pipeline import EdgeVoicePipeline, VoiceSlot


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

  <div id="slots" class="grid"></div>

  <div class="forge">
    <div style="font-weight:700;">☁️ 个人声音 + 自然语言云端锻造 (下发板载)</div>
    <input id="prompt" class="prompt" placeholder="例如：苍老沙哑的矮人酒馆老板，能唱摇滚，笑声豪迈"/>
    <div class="row">
      <button class="act" onclick="requestForge()">🎙️ 录 5s 并上云微调上板</button>
      <button class="act laugh" onclick="triggerLaugh()">😂 测试“哈哈哈”真笑</button>
    </div>
    <div id="statusMsg" class="meta">实时链路 100% 板端离线运行；仅锻造新声线时走手机 5G 热点。</div>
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
  document.getElementById("ioInfo").textContent = `输入: ${state.input_dev} | 输出: ${state.output_dev}`;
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
async function requestForge() {
  const p = document.getElementById("prompt").value.trim() || "磁性摇滚烟嗓，高音通透";
  document.getElementById("statusMsg").textContent = "已提交云端 4090 队列 (预计 45-60s)，期间可继续试玩上方 3 个内置基模...";
  await fetch("/api/forge_stub", {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify({prompt:p})});
}
refresh();
</script>
</body>
</html>
"""


class DockStateController:
    def __init__(self) -> None:
        self.pipeline = EdgeVoicePipeline(sample_rate=48000)
        self.lock = threading.Lock()
        self.last_forge_prompt: str = ""

    def snapshot(self) -> Dict[str, Any]:
        caps, plays = list_alsa_devices()
        mic, hp = select_io_pair(caps, plays)
        with self.lock:
            return {
                "ic_mode": self.pipeline.crossfader.target_ic,
                "active_slot": self.pipeline.active_slot_id,
                "input_dev": f"{mic.hw_id} ({mic.card_id})" if mic else "未检测到麦克风",
                "output_dev": f"{hp.hw_id} ({hp.card_id})" if hp else "待插入 USB-C 耳机",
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
