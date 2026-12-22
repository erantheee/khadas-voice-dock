"""Lightweight on-board HTTP Touch Console & ElevenLabs Voice Designer for Khadas Edge2.

Serves BOTH:
1. Smartphone Fullscreen Companion UI (over 5G hotspot / USB tethering)
2. On-board MIPI/HDMI Touchscreen Kiosk (`chromium --kiosk http://127.0.0.1:8080`)
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List, Optional

import numpy as np

from cloud.elevenlabs_client import (
    clone_voice_ivc,
    design_voice_previews,
    float32_to_wav_bytes,
    list_elevenlabs_voices,
    save_designed_voice,
    stream_sts_pcm_48k,
    synthesize_calibration_profile,
    synthesize_laugh_pcm,
)
from edge.alsa_duplex import AlsaDuplexRunner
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
  :root { --bg:#0b0f17; --card:#151c2c; --card2:#0f172a; --ic:#38bdf8; --ooc:#64748b; --acc:#a855f7; --txt:#f1f5f9; --mut:#94a3b8; }
  * { box-sizing:border-box; user-select:none; -webkit-tap-highlight-color:transparent; }
  body { margin:0; font-family:-apple-system,BlinkMacSystemFont,"PingFang SC",sans-serif; background:var(--bg); color:var(--txt); padding:12px; max-width:760px; margin-inline:auto; }
  .banner { display:flex; justify-content:space-between; align-items:center; padding:11px 14px; border-radius:14px; margin-bottom:10px; border:2px solid var(--ic); background:var(--card2); gap:10px; }
  .banner.ooc { border-color:var(--ooc); opacity:0.85; }
  .top-row { display:grid; grid-template-columns:1fr auto; gap:8px; margin-bottom:12px; }
  .icooc-btn { width:100%; padding:18px 14px; border:none; border-radius:14px; font-size:19px; font-weight:800; cursor:pointer; color:#081018; background:var(--ic); }
  .icooc-btn.ooc { background:#475569; color:#f8fafc; }
  .laugh-top { padding:18px 16px; border:none; border-radius:14px; font-size:16px; font-weight:800; cursor:pointer; background:#ea580c; color:#fff; white-space:nowrap; }
  .panel { background:var(--card); border-radius:14px; padding:13px; margin-bottom:12px; }
  .grid { display:grid; grid-template-columns:1fr 1fr; gap:9px; margin-bottom:12px; }
  .slot { padding:14px 12px; border-radius:13px; background:var(--card); border:2px solid #1e293b; color:var(--txt); font-size:14.5px; font-weight:700; text-align:left; cursor:pointer; display:flex; flex-direction:column; gap:4px; }
  .slot small { font-size:11.5px; color:var(--mut); font-weight:500; }
  .slot.active { border-color:var(--acc); background:#1e1b4b; }
  input, select, textarea, button { font-size:14px; font-family:inherit; }
  .ctrl-in { width:100%; padding:10px; border-radius:10px; border:1px solid #334155; background:#090d16; color:#fff; margin:6px 0; user-select:text; }
  .row { display:flex; gap:8px; flex-wrap:wrap; align-items:center; }
  .act { flex:1; padding:10px 12px; border-radius:10px; border:1px solid transparent; font-weight:700; background:#334155; color:#fff; cursor:pointer; min-width:110px; }
  .act.pri { background:var(--acc); }
  .act.sel { background:#0284c7; border-color:#38bdf8; box-shadow:0 0 0 2px rgba(56,189,248,0.35); }
  .act.gender-sel { background:#7c3aed; border-color:#e9d5ff; box-shadow:0 0 0 2px rgba(192,132,252,0.45); }
  .chip { padding:6px 10px; border-radius:99px; border:1px solid #334155; background:#0f172a; color:#cbd5e1; font-size:12.5px; cursor:pointer; }
  .chip:hover { border-color:#a855f7; color:#fff; }
  .meta { font-size:12px; color:var(--mut); margin-top:6px; line-height:1.45; }
  .subbox { background:var(--card2); border:1px solid #1e293b; border-radius:10px; padding:10px; margin-top:8px; }
</style>
</head>
<body>
  <div id="banner" class="banner">
    <div>
      <strong id="modeLabel">IC · 角色入戏态</strong>
      <div id="ioInfo" class="meta" style="margin-top:2px;">检测板载音频接口中...</div>
    </div>
    <div id="activeName" style="font-weight:800;color:#38bdf8;text-align:right;">少女 · 青年女孩</div>
  </div>

  <div class="top-row">
    <button id="icBtn" class="icooc-btn" onclick="toggleIc()">⚔️ 一键切 OOC 原声 (当前: IC 入戏)</button>
    <button class="laugh-top" onclick="triggerLaugh()">😂 哈哈哈真笑</button>
  </div>

  <div class="panel">
    <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;">
      <span style="font-weight:700;">🎧 安全监听音量: <span id="volLabel">55%</span></span>
      <span id="meterLabel" class="meta" style="margin:0;">IN: -100dB | OUT: -100dB</span>
    </div>
    <input id="volSlider" type="range" min="10" max="75" value="55" style="width:100%;margin-top:8px;" oninput="setVol(this.value)"/>
    <div class="row" style="margin-top:8px;">
      <button id="micOnboardBtn" class="act" onclick="setMicSrc('auto')">🎤 专用/板载麦</button>
      <button id="micHeadsetBtn" class="act" onclick="setMicSrc('headset')">🎧 临时用耳机麦</button>
    </div>
    <div style="margin-top:8px;font-size:12px;color:var(--mut);">说话人本人声底（同性别零假音年龄段切换）：</div>
    <div class="row" style="margin-top:5px;">
      <button id="bankFemaleBtn" type="button" class="act" onclick="setGenderBank('female')">👩 我是女声 (青/中/老年女)</button>
      <button id="bankMaleBtn" type="button" class="act" onclick="setGenderBank('male')">👨 我是男声 (青/中/老年男)</button>
    </div>
  </div>

  <div id="slots" class="grid"></div>

  <!-- Custom Slot Runtime Mode Bar (shown when custom voice has an ElevenLabs voice_id) -->
  <div id="customModeBar" class="panel" style="display:none;border:1px solid #7c3aed;">
    <div style="font-weight:700;margin-bottom:6px;">🎛️ 当前自捏声线运行模式：<span id="customVoiceBadge" style="color:#c084fc;"></span></div>
    <div class="row">
      <button id="modeLocalFitBtn" class="act" onclick="setStsMode(false)">⚡ &lt;20ms 端侧声学拟合 (零延迟耳返/可唱歌)</button>
      <button id="modeCloudStsBtn" class="act" onclick="setStsMode(true)">☁️ ElevenLabs 真声同传 STS (真男声/零假音)</button>
    </div>
    <div id="stsHint" class="meta">提示：跨性别捏男声推荐开启“☁️ ElevenLabs 真声同传 STS”，说完每句停顿 0.3s 自动流式输出 100% 真实男声到耳机。</div>
  </div>

  <!-- 8766-Style ElevenLabs Voice Designer -->
  <div class="panel">
    <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:6px;">
      <div style="font-weight:800;font-size:16px;">🎛️ ElevenLabs 捏声音工作台 (8766 同款性别锁定)</div>
      <span class="meta" style="margin:0;">ElevenLabs ttv_v3 / IVC / STS</span>
    </div>

    <div style="margin-top:10px;font-size:12.5px;color:var(--mut);font-weight:600;">① 目标音色性别（必选，明确告诉 ElevenLabs 你要捏什么性别）</div>
    <div class="row" style="margin-top:6px;">
      <button id="tgMale" type="button" class="act gender-sel" onclick="setTargetGender('male')">✓ 👨 我要男声</button>
      <button id="tgFemale" type="button" class="act" onclick="setTargetGender('female')">👩 我要女声</button>
      <button id="tgCreature" type="button" class="act" onclick="setTargetGender('creature')">👹 奇幻/非人怪物</button>
    </div>

    <div style="margin-top:10px;font-size:12.5px;color:var(--mut);font-weight:600;">② 捏声方式</div>
    <select id="forgeMode" class="ctrl-in" onchange="onForgeModeChange()">
      <option value="design">✨ 方式 A：纯提示词直接生成 3 组样本来选（无需录音，最快）</option>
      <option value="morph">🎙️ 方式 B：录我 12s 声纹 + 提示词融合变形（保留你语调 + 跨性别预移调）</option>
      <option value="library">🧬 方式 C：从账号已有 ElevenLabs 音色库选声 / 上传参考音频克隆</option>
    </select>

    <!-- Mode B: User Voiceprint Morph Options (from 8766) -->
    <div id="morphBox" class="subbox" style="display:none;">
      <div style="font-size:12.5px;color:var(--mut);">跨性别/音域声底预处理（先移调再送 ElevenLabs 融合，防止漏原声）：</div>
      <select id="preshiftSel" class="ctrl-in">
        <option value="auto">自动匹配（女捏男自动 -4.5 半音；同性别 0 半音；生物 +6 半音）</option>
        <option value="-4.5">女 → 男声底转换 (-4.5 半音，沉稳男声)</option>
        <option value="0">保持本人原声底 (0 半音，同性别角色)</option>
        <option value="4.5">男 → 女声底转换 (+4.5 半音，清亮女声)</option>
        <option value="6.0">地精 / 细嗓生物声底 (+6.0 半音)</option>
      </select>
      <div style="font-size:12.5px;color:var(--mut);margin-top:4px;">
        角色质感变形强度：<strong id="strengthLbl" style="color:#c084fc;">48%</strong>（越高越贴近提示词，越低越像本人）
      </div>
      <input id="strengthRange" type="range" min="20" max="80" step="4" value="48" style="width:100%;margin-top:4px;" oninput="document.getElementById('strengthLbl').textContent=this.value+'%'"/>
    </div>

    <!-- Mode C: Saved ElevenLabs Voices & Audio Upload IVC Clone -->
    <div id="libraryBox" class="subbox" style="display:none;">
      <div style="font-size:12.5px;color:var(--mut);margin-bottom:4px;">账号已有 ElevenLabs 自捏/克隆与精选音色：</div>
      <div class="row">
        <select id="savedVoicesSel" class="ctrl-in" style="flex:2;margin:0;"></select>
        <button class="act pri" style="flex:0 0 auto;" onclick="mountSavedVoice()">⚡ 一键挂载上板</button>
      </div>
      <div style="border-top:1px dashed #334155;margin-top:10px;padding-top:8px;">
        <div style="font-size:12.5px;color:var(--mut);margin-bottom:6px;">或直接上传参考音频（WAV/MP3/OGG，如地精/角色原声）克隆上板：</div>
        <div class="row">
          <input id="cloneName" class="ctrl-in" style="flex:1;margin:0;" placeholder="克隆音色名称，例：魔兽地精"/>
          <label class="act" style="flex:0 0 auto;text-align:center;position:relative;overflow:hidden;background:#0284c7;">
            📁 上传音频克隆
            <input type="file" accept="audio/*,.wav,.mp3,.ogg,.m4a" style="position:absolute;inset:0;opacity:0;cursor:pointer;" onchange="uploadCloneFile(event)"/>
          </label>
        </div>
      </div>
    </div>

    <!-- Modes A & B Prompt Controls -->
    <div id="promptSection">
      <div id="quickChips" class="row" style="margin-top:10px;gap:6px;"></div>
      <textarea id="prompt" class="ctrl-in" rows="2" placeholder="输入中文或英文描述，例如：低沉磁性的三十岁冷峻男猎魔人，说话沉稳干脆有胸腔共鸣"></textarea>
      <input id="previewText" class="ctrl-in" placeholder="试听台词（选填，留空使用默认中文跑团试听台词）"/>
      <div class="row" style="margin-top:6px;">
        <button id="forgeBtn" class="act pri" onclick="runElevenLabsForge()">✨ 用 ElevenLabs 生成 3 组声音样本</button>
      </div>
    </div>

    <div id="candidates" style="margin-top:10px;display:flex;flex-direction:column;gap:8px;"></div>
    <div id="statusMsg" class="meta">同性别青/中/老年基模 100% 端侧 &lt;20ms 零假音运行；跨性别或特殊角色直接用上方 ElevenLabs 捏声。</div>
  </div>

<script>
const UI_VER = "20261222-v3";
let state = { ic_mode: true, gender_bank: "female", active_slot: "girl_young", slots: [], custom_sts_enabled: false, custom_voice_id: "" };
let targetGender = "male";
let selectedStyleKey = "male_young";
let lastAutoPrompt = "";

const GENDER_CHIPS = {
  male: [
    ["male_young", "阳光清朗青年男", "清朗干净的二十二岁青年男声，阳光干脆，吐字清晰自然"],
    ["male_middle", "低沉磁性中年叔音", "低沉磁性的三十八岁成熟男人，胸腔共鸣浑厚，沉稳有压迫感"],
    ["male_elder", "苍老沙哑老者", "七十岁苍老睿智的老者男声，略带沙哑与岁月沧桑感，语速沉稳"],
    ["frost_deathlord", "冰冠巫妖王男声", "冰封王座亡灵统帅男声，极低沉威严沙哑，带有寒冰王者压迫感"]
  ],
  female: [
    ["female_young", "灵动元气青年女孩", "清脆灵动的二十岁青年女孩，声音明亮带笑意与自然呼吸感"],
    ["female_middle", "沉稳干练中年熟女", "冷静干练的三十六岁成熟女性，中低音温润磁性，说话果断利落"],
    ["female_elder", "慈祥沙哑老年女人", "七十岁饱经风霜的老年女人，嗓音干涩温暖带轻微老年颤音"]
  ],
  creature: [
    ["goblin", "尖利嘶哑狡猾地精", "魔兽风尖利嘶哑又狡猾的地精商人，掐嗓鼻音重，贪婪滑稽语速快"],
    ["frost_deathlord", "深渊亡灵领主", "深渊亡灵骑士领主，低沉沙哑喉音与金属胸腔回响"],
    ["pop_harmony", "华丽流行主唱", "极具穿透力的现代流行歌手声线，高音通透明亮富有感染力"]
  ]
};

function renderChips() {
  const box = document.getElementById("quickChips");
  box.innerHTML = "";
  const list = GENDER_CHIPS[targetGender] || GENDER_CHIPS.male;
  list.forEach(([skey, label, desc]) => {
    const b = document.createElement("button");
    b.className = "chip";
    b.textContent = label;
    b.onclick = () => {
      selectedStyleKey = skey;
      lastAutoPrompt = desc;
      document.getElementById("prompt").value = desc;
    };
    box.appendChild(b);
  });
}

function _genderTitle(g) {
  return g === "male" ? "男声" : (g === "female" ? "女声" : "奇幻生物");
}

function _updateForgeBtnLabel() {
  const m = document.getElementById("forgeMode").value;
  const gTxt = _genderTitle(targetGender);
  document.getElementById("forgeBtn").textContent = m === "morph"
    ? `🎙️ 录 12s 声纹并用 ElevenLabs 捏 3 组【${gTxt}】样本`
    : `✨ 用 ElevenLabs 直接捏 3 组【${gTxt}】样本`;
}

function setTargetGender(g, silent) {
  targetGender = g;
  const mBtn = document.getElementById("tgMale");
  const fBtn = document.getElementById("tgFemale");
  const cBtn = document.getElementById("tgCreature");
  mBtn.className = "act" + (g === "male" ? " gender-sel" : "");
  fBtn.className = "act" + (g === "female" ? " gender-sel" : "");
  cBtn.className = "act" + (g === "creature" ? " gender-sel" : "");
  mBtn.textContent = (g === "male" ? "✓ " : "") + "👨 我要男声";
  fBtn.textContent = (g === "female" ? "✓ " : "") + "👩 我要女声";
  cBtn.textContent = (g === "creature" ? "✓ " : "") + "👹 奇幻/非人怪物";

  const def = (GENDER_CHIPS[g] || [])[0];
  const pEl = document.getElementById("prompt");
  const curVal = pEl.value.trim();
  const isPresetPrompt = !curVal || curVal === lastAutoPrompt || Object.values(GENDER_CHIPS).some(arr => arr.some(item => item[2] === curVal));
  if (def && isPresetPrompt) {
    selectedStyleKey = def[0];
    lastAutoPrompt = def[2];
    pEl.value = def[2];
  }
  renderChips();
  _updateForgeBtnLabel();
  if (!silent) {
    document.getElementById("statusMsg").textContent = `已锁定捏声目标性别：【${_genderTitle(g)}】— 可选上方快捷标签或改描述，点击紫色按钮生成 3 组 ${_genderTitle(g)} 样本。`;
  }
}

async function onForgeModeChange() {
  const m = document.getElementById("forgeMode").value;
  document.getElementById("morphBox").style.display = m === "morph" ? "block" : "none";
  document.getElementById("libraryBox").style.display = m === "library" ? "block" : "none";
  document.getElementById("promptSection").style.display = m === "library" ? "none" : "block";
  _updateForgeBtnLabel();
  if (m === "library") {
    await loadSavedElevenVoices();
  }
}

async function loadSavedElevenVoices() {
  const sel = document.getElementById("savedVoicesSel");
  sel.innerHTML = "<option>正在读取 ElevenLabs 音色库...</option>";
  try {
    const r = await fetch("/api/forge/voices");
    const d = await r.json();
    sel.innerHTML = "";
    (d.voices || []).forEach(v => {
      const opt = document.createElement("option");
      const tag = (v.category === "generated" || v.category === "cloned") ? "★自捏/克隆" : "官方";
      opt.value = v.voice_id;
      opt.dataset.name = v.name;
      opt.textContent = `[${tag}] ${v.name}`;
      sel.appendChild(opt);
    });
  } catch (e) {
    sel.innerHTML = "<option>读取失败: " + e.message + "</option>";
  }
}

async function refresh() {
  try {
    const r = await fetch("/api/state", {cache: "no-store"});
    const next = await r.json();
    if (next.ui_version && next.ui_version !== UI_VER) {
      location.reload();
      return;
    }
    state = next;
    render();
  } catch (_) {}
}

function render() {
  const b = document.getElementById("banner");
  const btn = document.getElementById("icBtn");
  b.className = state.ic_mode ? "banner" : "banner ooc";
  btn.className = state.ic_mode ? "icooc-btn" : "icooc-btn ooc";
  document.getElementById("modeLabel").textContent = state.ic_mode
    ? (state.active_slot === "custom_forged" && state.custom_sts_enabled ? "IC · ElevenLabs 云端真声同传态" : "IC · 角色入戏态 (<20ms 端侧)")
    : "OOC · 玩家场外原声 (报骰/规则)";
  btn.textContent = state.ic_mode ? "⚔️ 一键切 OOC 原声 (当前: IC)" : "🎭 一键切回 IC 角色 (当前: OOC)";
  document.getElementById("ioInfo").textContent = `输入: ${state.input_dev} | 输出: ${state.output_dev} (${state.audio_running ? "LIVE" : "IDLE"})`;
  if (state.hw_volume_pct !== undefined) {
    document.getElementById("volLabel").textContent = state.hw_volume_pct + "%";
    document.getElementById("volSlider").value = state.hw_volume_pct;
  }
  document.getElementById("micOnboardBtn").className = "act" + (state.mic_source === "auto" ? " sel" : "");
  document.getElementById("micHeadsetBtn").className = "act" + (state.mic_source === "headset" ? " sel" : "");
  const fBankBtn = document.getElementById("bankFemaleBtn");
  const mBankBtn = document.getElementById("bankMaleBtn");
  fBankBtn.className = "act" + (state.gender_bank === "female" ? " sel" : "");
  mBankBtn.className = "act" + (state.gender_bank === "male" ? " sel" : "");
  fBankBtn.textContent = (state.gender_bank === "female" ? "✓ " : "") + "👩 我是女声 (青/中/老年女)";
  mBankBtn.textContent = (state.gender_bank === "male" ? "✓ " : "") + "👨 我是男声 (青/中/老年男)";
  const shiftTxt = (state.applied_shift_st >= 0 ? "+" : "") + state.applied_shift_st + "st";
  document.getElementById("meterLabel").textContent = `IN:${state.in_peak_db}dB | OUT:${state.out_peak_db}dB | 基频:${state.speaker_f0_hz}Hz(${state.speaker_gender} ${shiftTxt})`;

  const customBar = document.getElementById("customModeBar");
  if (state.custom_voice_id) {
    customBar.style.display = "block";
    document.getElementById("customVoiceBadge").textContent = state.custom_voice_name || state.custom_voice_id.slice(0, 8);
    document.getElementById("modeLocalFitBtn").className = "act" + (!state.custom_sts_enabled ? " sel" : "");
    document.getElementById("modeCloudStsBtn").className = "act" + (state.custom_sts_enabled ? " gender-sel" : "");
  } else {
    customBar.style.display = "none";
  }

  const grid = document.getElementById("slots");
  grid.innerHTML = "";
  for (const s of state.slots) {
    if (s.slot_id === state.active_slot) document.getElementById("activeName").textContent = s.name;
    const el = document.createElement("button");
    el.className = "slot" + (s.slot_id === state.active_slot ? " active" : "");
    const pTxt = s.slot_id === "pop_harmony" ? "随机旋律成曲 + 三声部和声"
      : (s.slot_id === "custom_forged" && state.custom_voice_id
          ? (state.custom_sts_enabled ? "ElevenLabs STS 真声流式" : `端侧拟合 (${s.pitch>=0?'+':''}${s.pitch}st)`)
          : `端侧 <20ms (${s.pitch>=0?'+':''}${s.pitch}st)`);
    el.innerHTML = `<span>${s.name}</span><small>${pTxt}</small>`;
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
async function setGenderBank(bank) {
  const r = await fetch("/api/gender_bank", {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify({bank})});
  state = await r.json();
  render();
  document.getElementById("statusMsg").textContent = bank === "male"
    ? "已切至【男声说话人年龄组】（少年/叔音/老者）；若你是女声想变真男声，请用下方 ElevenLabs 捏声。"
    : "已切至【女声说话人年龄组】（少女/熟女/老妪）。";
}
async function setStsMode(enabled) {
  await fetch("/api/forge/sts_mode", {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify({enabled})});
  refresh();
}

async function runElevenLabsForge() {
  const btn = document.getElementById("forgeBtn");
  const mode = document.getElementById("forgeMode").value;
  const p = document.getElementById("prompt").value.trim() || (targetGender === "male" ? "低沉磁性自然的成年男性声音，吐字清晰" : "自然灵动的成年女性声音，吐字清晰");
  const previewText = document.getElementById("previewText").value.trim();
  const strength = Number(document.getElementById("strengthRange").value) / 100.0;
  const preshiftMode = document.getElementById("preshiftSel").value;

  btn.disabled = true;
  document.getElementById("candidates").innerHTML = "";

  try {
    if (mode === "morph") {
      await fetch("/api/record/start", {method:"POST"});
      for (let sec = 12; sec >= 1; sec--) {
        btn.textContent = `🔴 正在采集本人声纹 (${sec}s)... 请对着麦克风自然说话`;
        await new Promise(r => setTimeout(r, 1000));
      }
    }
    btn.textContent = "☁️ ElevenLabs 正在捏制 3 组候选音色 (~8s)...";
    document.getElementById("statusMsg").textContent = `正在按【${targetGender === 'male' ? '男声' : (targetGender === 'female' ? '女声' : '奇幻生物')}】调用 ElevenLabs ttv_v3 生成 3 组试听样本...`;

    const r = await fetch("/api/forge/design", {
      method:"POST",
      headers:{"Content-Type":"application/json"},
      body:JSON.stringify({
        prompt: p,
        target_gender: targetGender,
        style_key: selectedStyleKey,
        use_recording: mode === "morph",
        preshift: preshiftMode,
        prompt_strength: strength,
        preview_text: previewText
      })
    });
    const d = await r.json();
    if (!r.ok || !d.previews) throw new Error(d.error || "生成失败");

    const box = document.getElementById("candidates");
    d.previews.forEach((cand, idx) => {
      const row = document.createElement("div");
      row.style.cssText = "display:flex;align-items:center;gap:8px;background:#0f172a;padding:8px;border-radius:10px;border:1px solid #334155;";
      const aud = document.createElement("audio");
      aud.controls = true;
      aud.src = `data:${cand.media_type};base64,${cand.audio_base_64}`;
      aud.style.flex = "1";
      const useBtn = document.createElement("button");
      useBtn.className = "act pri";
      useBtn.style.flex = "0 0 auto";
      useBtn.textContent = `选样本 ${idx+1} 上板`;
      useBtn.onclick = () => selectCandidate(cand.generated_voice_id, p);
      row.appendChild(aud);
      row.appendChild(useBtn);
      box.appendChild(row);
    });
    document.getElementById("statusMsg").textContent = `已生成 ${d.previews.length} 组 ElevenLabs 样本！先点播放试听，满意后点“选样本上板”。`;
  } catch (e) {
    document.getElementById("statusMsg").textContent = "样本生成失败: " + e.message;
  }
  btn.disabled = false;
  onForgeModeChange();
}

async function selectCandidate(genId, promptTxt) {
  document.getElementById("statusMsg").textContent = "正在保存 ElevenLabs 音色、测算声学基频并合成角色真笑切片上板...";
  try {
    const r = await fetch("/api/forge/select", {
      method:"POST",
      headers:{"Content-Type":"application/json"},
      body:JSON.stringify({generated_voice_id:genId, prompt:promptTxt, target_gender:targetGender})
    });
    const d = await r.json();
    if (!r.ok) throw new Error(d.error || "保存失败");
    document.getElementById("statusMsg").textContent = d.message || "已锁定上板！";
    refresh();
  } catch (e) {
    document.getElementById("statusMsg").textContent = "上板失败: " + e.message;
  }
}

async function mountSavedVoice() {
  const sel = document.getElementById("savedVoicesSel");
  const opt = sel.options[sel.selectedIndex];
  if (!opt || !opt.value) return;
  document.getElementById("statusMsg").textContent = `正在挂载 ElevenLabs 音色【${opt.dataset.name || opt.value}】并生成专属真笑与声学配置...`;
  try {
    const r = await fetch("/api/forge/mount_existing", {
      method:"POST",
      headers:{"Content-Type":"application/json"},
      body:JSON.stringify({voice_id:opt.value, name:opt.dataset.name || "自选音色", target_gender:targetGender})
    });
    const d = await r.json();
    if (!r.ok) throw new Error(d.error || "挂载失败");
    document.getElementById("statusMsg").textContent = d.message;
    refresh();
  } catch (e) {
    document.getElementById("statusMsg").textContent = "挂载失败: " + e.message;
  }
}

async function uploadCloneFile(ev) {
  const file = ev.target.files && ev.target.files[0];
  if (!file) return;
  const vname = document.getElementById("cloneName").value.trim() || file.name.replace(/\\.[^.]+$/, "");
  document.getElementById("statusMsg").textContent = `正在上传 ${file.name} 到 ElevenLabs 克隆音色并上板...`;
  try {
    const b64 = await new Promise((res, rej) => {
      const fr = new FileReader();
      fr.onload = () => res(String(fr.result).split(",")[1] || "");
      fr.onerror = rej;
      fr.readAsDataURL(file);
    });
    const r = await fetch("/api/forge/clone_upload", {
      method:"POST",
      headers:{"Content-Type":"application/json"},
      body:JSON.stringify({name:vname, filename:file.name, mime_type:file.type || "audio/wav", audio_base64:b64, target_gender:targetGender})
    });
    const d = await r.json();
    if (!r.ok) throw new Error(d.error || "克隆失败");
    document.getElementById("statusMsg").textContent = d.message;
    await loadSavedElevenVoices();
    refresh();
  } catch (e) {
    document.getElementById("statusMsg").textContent = "克隆失败: " + e.message;
  }
  ev.target.value = "";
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

setTargetGender("male", true);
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
        self._rec_chunks: List[np.ndarray] = []

        def _vc_hook(audio_48k, slot, _emo, shift_st, formant):
            if slot.harmony_mix > 0.01:
                return self.pipeline.pop_harmony.process(audio_48k, slot.harmony_mix)
            return self.pipeline.pitch_shifter.process(audio_48k, shift_st, formant_scale=formant)

        self.pipeline = EdgeVoicePipeline(
            sample_rate=48000,
            vc_fn=_vc_hook,
        )
        self.pipeline.on_sts_utterance = self._dispatch_sts_utterance
        self.lock = threading.Lock()
        self.last_forge_prompt: str = ""
        self.custom_voice_id: str = ""
        self.custom_voice_name: str = ""
        self.hw_volume_pct: int = max(10, min(75, initial_vol_pct))
        self.mic_source: str = "headset" if self._prefer_headset_boot() else "auto"
        self.runner: Optional[AlsaDuplexRunner] = None
        self.pinned_in_name = "未检测到麦克风"
        self.pinned_out_name = "待插入 USB-C 耳机"
        self._out_card: Optional[int] = None
        self._sts_inflight = threading.Semaphore(2)
        if start_audio:
            self.start_audio_loop()

    @staticmethod
    def _prefer_headset_boot() -> bool:
        """Default to USB-C headset mic when only onboard PDM + USB-C headset are connected."""
        try:
            caps, plays = list_alsa_devices()
            mic, hp = select_io_pair(caps, plays)
            if mic and hp and "rockchipsoundmi" in mic.card_id.lower():
                if any(c.card == hp.card for c in caps):
                    return True
        except Exception:
            pass
        return False

    def _dispatch_sts_utterance(self, utt_48k: np.ndarray, voice_id: str) -> None:
        """Stream recorded phrase through ElevenLabs STS (`pcm_24000` -> 48kHz) into headphone FIFO."""
        if not self._sts_inflight.acquire(blocking=False):
            return

        def _worker() -> None:
            try:
                wav_16k = float32_to_wav_bytes(utt_48k[::3], sample_rate=16000)
                for chunk_48k in stream_sts_pcm_48k(voice_id, wav_16k, stability=0.42, style=0.38):
                    self.pipeline.sts_fifo.push(chunk_48k)
            except Exception as exc:
                print("[khadas-voice-dock] ElevenLabs STS stream error:", exc)
            finally:
                self._sts_inflight.release()

        threading.Thread(target=_worker, daemon=True).start()

    def _on_audio_block(self, mono_48k: np.ndarray) -> np.ndarray:
        if self.recording_active:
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

    def mount_elevenlabs_voice(self, voice_id: str, label: str, target_gender: str) -> Dict[str, Any]:
        """Configure `custom_forged` slot with BOTH <20ms acoustic fit AND ElevenLabs STS + real laugh."""
        spk_f0 = self.pipeline.speaker_f0_hz if self.pipeline.speaker_f0_hz > 60.0 else (
            205.0 if self.pipeline.gender_bank == "female" else 125.0
        )
        prof = synthesize_calibration_profile(
            voice_id=voice_id,
            target_gender=target_gender,
            speaker_f0_hz=spk_f0,
        )
        laugh_pcm = synthesize_laugh_pcm(voice_id, target_sr=48000, target_gender=target_gender)

        cross_gender = (
            (self.pipeline.gender_bank == "female" and target_gender == "male")
            or (self.pipeline.gender_bank == "male" and target_gender == "female")
        )
        short_label = label.strip()[:14] or voice_id[:8]
        with self.lock:
            self.custom_voice_id = voice_id
            self.custom_voice_name = short_label
            self.last_forge_prompt = label
            slot = VoiceSlot(
                slot_id="custom_forged",
                name=f"🎛️ 自捏 · {short_label}",
                gender_group="shared",
                pitch_semitones=prof["pitch_semitones"],
                target_f0_hz=prof["target_f0_hz"],
                formant_scale=prof["formant_scale"],
                chest_cut_hz=prof["chest_cut_hz"],
                body_hz=175.0 if target_gender == "male" else 240.0,
                body_gain_db=prof["body_gain_db"],
                presence_hz=3000.0,
                presence_gain_db=prof["presence_gain_db"],
                reverb_wet=0.04,
                transient_boost=0.0,
                elevenlabs_voice_id=voice_id,
                target_gender=target_gender,
            )
            slot.laugh_clips["belly_laugh"] = laugh_pcm
            self.pipeline.slots["custom_forged"] = slot
            self.pipeline.active_slot_id = "custom_forged"
            self.pipeline.sts_fifo.clear()
            # Auto-enable ElevenLabs STS when cross-gender (e.g. female user forged a male voice!)
            self.pipeline.custom_sts_enabled = bool(cross_gender)
        mode_desc = "已自动开启【☁️ ElevenLabs 真声同传 STS】（跨性别真男声零假音，也可切回 <20ms 端侧拟合）" if cross_gender else "当前为【⚡ <20ms 端侧声学拟合】（可随时切云端 STS 真声）"
        return {
            "ok": True,
            "voice_id": voice_id,
            "profile": prof,
            "sts_enabled": bool(cross_gender),
            "message": f"已上板【{short_label}】(目标基频 {prof['target_f0_hz']}Hz, 移调 {prof['pitch_semitones']:+}st) + 专属真笑切片！{mode_desc}",
        }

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

    def resolve_preshift_semitones(self, preshift_arg: str, target_gender: str) -> float:
        if preshift_arg != "auto":
            try:
                return float(preshift_arg)
            except ValueError:
                pass
        spk_female = (self.pipeline.gender_bank == "female") or (self.pipeline.speaker_f0_hz >= 170.0)
        g = (target_gender or "male").lower()
        if g == "male" and spk_female:
            return -4.5
        if g == "female" and not spk_female:
            return 4.5
        if g == "creature":
            return 5.5
        return 0.0

    def snapshot(self) -> Dict[str, Any]:
        with self.lock:
            vis = self.pipeline.visible_slots()
            return {
                "ui_version": "20261222-v3",
                "ic_mode": self.pipeline.crossfader.target_ic,
                "gender_bank": self.pipeline.gender_bank,
                "swap_dir": "m2f" if self.pipeline.gender_bank == "male" else "f2m",
                "active_slot": self.pipeline.active_slot_id,
                "custom_sts_enabled": self.pipeline.custom_sts_enabled,
                "custom_voice_id": self.custom_voice_id,
                "custom_voice_name": self.custom_voice_name,
                "input_dev": self.pinned_in_name,
                "output_dev": self.pinned_out_name,
                "audio_running": bool(self.runner and self.runner.running),
                "audio_error": self.runner.last_error if self.runner else "",
                "in_peak_db": self.runner.in_peak_db if self.runner else -100.0,
                "out_peak_db": self.runner.out_peak_db if self.runner else -100.0,
                "loop_ms": self.runner.loop_ms if self.runner else 0.0,
                "hw_volume_pct": self.hw_volume_pct,
                "mic_source": self.mic_source,
                "speaker_f0_hz": self.pipeline.speaker_f0_hz,
                "speaker_gender": self.pipeline.speaker_gender,
                "applied_shift_st": self.pipeline.applied_shift_st,
                "slots": [
                    {
                        "slot_id": s.slot_id,
                        "name": s.name,
                        "pitch": (
                            s.male_pitch_semitones
                            if (self.pipeline.gender_bank == "male" and s.male_pitch_semitones is not None)
                            else s.pitch_semitones
                        ),
                    }
                    for s in vis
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
            self.send_header("Cache-Control", "no-store, no-cache, must-revalidate, max-age=0")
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
                self.send_header("Cache-Control", "no-store, no-cache, must-revalidate, max-age=0")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return
            if self.path == "/api/state":
                self._send_json(ctrl.snapshot())
                return
            if self.path == "/api/forge/voices":
                try:
                    self._send_json({"ok": True, "voices": list_elevenlabs_voices()})
                except Exception as exc:
                    self._send_json({"ok": False, "error": str(exc)}, 500)
                return
            self._send_json({"error": "not_found"}, 404)

        def do_POST(self) -> None:
            data = self._read_json()
            if self.path == "/api/ic_ooc":
                with ctrl.lock:
                    ctrl.pipeline.set_ic_mode(bool(data.get("ic_mode", True)))
                self._send_json(ctrl.snapshot())
                return
            if self.path == "/api/gender_bank":
                with ctrl.lock:
                    ctrl.pipeline.set_gender_bank(str(data.get("bank", "female")))
                self._send_json(ctrl.snapshot())
                return
            if self.path == "/api/swap_dir":
                # Backward-compatible handler if an older cached tab clicks swap_dir before hard reload
                d = str(data.get("dir", "f2m"))
                with ctrl.lock:
                    ctrl.pipeline.set_gender_bank("male" if d == "m2f" else "female")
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
                msg = f"已触发【{ctrl.pipeline.active_slot.name}】专属真笑切片混流" if ok else "当前槽位尚未加载真笑切片"
                self._send_json({"ok": ok, "message": msg})
                return
            if self.path == "/api/volume":
                ctrl.set_volume(int(data.get("volume_pct", 55)))
                self._send_json(ctrl.snapshot())
                return
            if self.path == "/api/input_source":
                ctrl.set_mic_source(str(data.get("source", "auto")))
                self._send_json(ctrl.snapshot())
                return
            if self.path == "/api/forge/sts_mode":
                with ctrl.lock:
                    ctrl.pipeline.custom_sts_enabled = bool(data.get("enabled", False))
                    ctrl.pipeline.sts_fifo.clear()
                self._send_json(ctrl.snapshot())
                return
            if self.path == "/api/record/start":
                ctrl.start_recording()
                self._send_json({"ok": True})
                return
            if self.path == "/api/forge/design":
                try:
                    raw_prompt = str(data.get("prompt", "")).strip()
                    target_gender = str(data.get("target_gender", "male")).strip()
                    style_key = str(data.get("style_key", "")).strip()
                    use_rec = bool(data.get("use_recording", False))
                    preshift_arg = str(data.get("preshift", "auto"))
                    strength = float(data.get("prompt_strength", 0.48))
                    preview_text = str(data.get("preview_text", "")).strip()

                    wav_bytes: Optional[bytes] = None
                    dur = 0.0
                    preshift_st = 0.0
                    if use_rec:
                        wav_bytes, dur = ctrl.stop_recording_wav_16k()
                        preshift_st = ctrl.resolve_preshift_semitones(preshift_arg, target_gender)

                    res = design_voice_previews(
                        voice_description=raw_prompt,
                        target_gender=target_gender,
                        style_key=style_key,
                        reference_wav_bytes=wav_bytes,
                        preshift_semitones=preshift_st,
                        prompt_strength=strength,
                        preview_text=preview_text,
                        prefer_zh=True,
                    )
                    self._send_json({"ok": True, "rec_seconds": dur, **res})
                except Exception as exc:
                    self._send_json({"ok": False, "error": str(exc)}, 500)
                return
            if self.path == "/api/forge/select":
                try:
                    gen_id = str(data["generated_voice_id"])
                    prompt_txt = str(data.get("prompt", "Custom Voice")).strip()
                    target_gender = str(data.get("target_gender", "male")).strip()
                    saved = save_designed_voice(f"Dock-{int(time.time())}", prompt_txt, gen_id)
                    vid = saved["voice_id"]
                    res = ctrl.mount_elevenlabs_voice(vid, prompt_txt, target_gender)
                    self._send_json(res)
                except Exception as exc:
                    self._send_json({"ok": False, "error": str(exc)}, 500)
                return
            if self.path == "/api/forge/mount_existing":
                try:
                    vid = str(data["voice_id"]).strip()
                    vname = str(data.get("name", "ElevenLabs")).strip()
                    target_gender = str(data.get("target_gender", "male")).strip()
                    res = ctrl.mount_elevenlabs_voice(vid, vname, target_gender)
                    self._send_json(res)
                except Exception as exc:
                    self._send_json({"ok": False, "error": str(exc)}, 500)
                return
            if self.path == "/api/forge/clone_upload":
                try:
                    vname = str(data.get("name", "DockClone")).strip()
                    fname = str(data.get("filename", "sample.wav")).strip()
                    mtype = str(data.get("mime_type", "audio/wav")).strip()
                    raw_audio = base64.b64decode(str(data["audio_base64"]))
                    target_gender = str(data.get("target_gender", "creature")).strip()
                    cloned = clone_voice_ivc(
                        voice_name=vname,
                        audio_bytes=raw_audio,
                        filename=fname,
                        mime_type=mtype,
                        description=f"Cloned via Khadas AI Voice Dock ({vname})",
                    )
                    vid = cloned["voice_id"]
                    res = ctrl.mount_elevenlabs_voice(vid, vname, target_gender)
                    self._send_json(res)
                except Exception as exc:
                    self._send_json({"ok": False, "error": str(exc)}, 500)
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
