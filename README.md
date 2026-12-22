# khadas-voice-dock

CES 独立走动演示版 **Khadas Edge2 麦克风智能声卡外挂盒（AI Voice Dock）**。

彻底脱离电脑，由 **心形动圈换壳话筒 + Khadas Edge2 外挂算力盒 + 头戴封闭式 USB-C 耳机 + 手机伴侣屏/板载触控屏** 组成 `<95ms` 端侧实时闭环，配合云端 4090 GPU 完成 60 秒“个人声音 + 自然语言描述”极速微调下发板载歌唱。

## 硬件与端云架构

```text
[心形动圈 USB 麦 / 板载硅麦]
        │ ALSA 48kHz 硬绑定 (自动屏蔽耳机自带麦)
        ▼
┌─────────────────── Khadas Edge2 (RK3588S 端侧 <95ms 离线闭环) ───────────────────┐
│ 1. 端侧抗噪与瞬态分流: 近场门限 + RNNoise 干湿混合 + 2ms B-Box 高频瞬态直通旁路 │
│ 2. 统一实时变声主干:   ContentVec (NPU/A76) + F0 追踪 + 轻量 iSTFT-NSF 声码器   │
│    ├─ 基模 1: Velvet Vocal (跨性别磁性歌手，主测唱歌连贯度)                     │
│    ├─ 基模 2: Frost Deathlord (冰封巫妖领主：下八度谐波 + 金属头盔寒冰混响)     │
│    ├─ 基模 3: Beat Trickster (高频瞬态增强，主测高速 B-Box 与跑团反差)          │
│    └─ 槽位 4: Custom Forged (云端微调下发板载的个人新声音，支持实时唱歌)        │
│ 3. TTRPG 一键 IC/OOC:  15ms 等功率无损交叉淡入淡出 + 自动响度对齐 (不断流)      │
│ 4. 感情与真笑触发器:   音高/能量动态扩展 + sherpa-onnx 180ms "哈哈哈"真笑混音   │
└───────────────────────────────────────┬─────────────────────────────────────────┘
                                        │ ALSA Playback
                                        ▼
                            [头戴封闭式 USB-C 监听耳机]

[手机全屏触控台 / 板载屏 :8080] ──(5G 热点仅在新建自定义声音时上云)──▶ [云端 4090 极速锻造 Worker]
  录 5-10s 原声 + 自然语言描述 ──▶ 扩写含哼唱滑音训练集 + 4段真笑切片 ──▶ 50步极速微调下发板端
```

## 目录结构

- `edge/` — Khadas Edge2 板载实时音频引擎与本地全屏触控 Web 控制台
  - `audio_devices.py` — ALSA 输入/输出声卡按名硬绑定（优先外接动圈麦、回退板载硅麦；锁死 USB-C 耳机输出并屏蔽耳机线控麦）
  - `dsp_pipeline.py` — `<95ms` 流式处理核心：降噪 + B-Box 瞬态旁路、`IC ⇄ OOC` 15ms 交叉切换、巫妖王下八度头盔音效链、情绪放大与真笑切片 Ducking 混音器
  - `server.py` — 零构建依赖的板载 HTTP/状态控制台（手机连热点或板载屏 Kiosk 同源访问 `:8080`）
- `cloud/` — 云端 4090 极速捏音与轻量 `iSTFT-RVC` 权重微调服务协议
- `scripts/` — Khadas Edge2 部署与自检脚本
- `tests/` — 端侧音频链路与状态切换单元测试

## 快速自检

```bash
pytest -q
python3 -m edge.audio_devices
python3 -m edge.server --port 8080
```
