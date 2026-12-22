from __future__ import annotations

import numpy as np

from edge.audio_devices import parse_alsa_list, select_io_pair
from edge.dsp_pipeline import EdgeVoicePipeline
from edge.server import DockStateController


def test_controller_initializes_without_audio():
    ctrl = DockStateController(start_audio=False)
    snap = ctrl.snapshot()
    assert snap["ic_mode"] is True
    assert len(snap["slots"]) == 5


def test_alsa_pinning_blocks_usbc_headset_mic_and_picks_dedicated_mic():
    arecord_txt = """
**** List of CAPTURE Hardware Devices ****
card 2: rockchipsoundmi [rockchip,sound-micarray], device 0: fe4b0000.pdm-dummy_codec dummy_codec-0 [pdm]
card 3: USBCHeadset [USB-C Headset], device 0: USB Audio [USB Audio]
card 4: Q2U [Samson Q2U Microphone], device 0: USB Audio [USB Audio]
"""
    aplay_txt = """
**** List of PLAYBACK Hardware Devices ****
card 0: rockchipdp0 [rockchip-dp0], device 0: spdif [spdif]
card 1: rockchiphdmi0 [rockchip-hdmi0], device 0: hdmi [hdmi]
card 3: USBCHeadset [USB-C Headset], device 0: USB Audio [USB Audio]
card 4: Q2U [Samson Q2U Microphone], device 0: USB Audio [USB Audio]
"""
    caps = parse_alsa_list(arecord_txt, "capture")
    plays = parse_alsa_list(aplay_txt, "playback")
    mic, hp = select_io_pair(caps, plays)
    assert hp is not None and hp.card == 3, "Must output to USB-C Headphones, not Q2U's 3.5mm jack or HDMI"
    assert mic is not None and mic.card == 4, "Must capture from Samson Q2U dynamic mic, NOT USB-C headset inline mic"


def test_alsa_pinning_falls_back_to_onboard_pdm_mic_when_only_usbc_headset_plugged():
    arecord_txt = """
card 2: rockchipsoundmi [rockchip,sound-micarray], device 0: fe4b0000.pdm-dummy_codec dummy_codec-0 [pdm]
card 3: USBCHeadset [USB-C Headset], device 0: USB Audio [USB Audio]
"""
    aplay_txt = """
card 1: rockchiphdmi0 [rockchip-hdmi0], device 0: hdmi [hdmi]
card 3: USBCHeadset [USB-C Headset], device 0: USB Audio [USB Audio]
"""
    mic, hp = select_io_pair(parse_alsa_list(arecord_txt, "capture"), parse_alsa_list(aplay_txt, "playback"))
    assert hp is not None and hp.card == 3
    assert mic is not None and mic.card == 2, "Must use onboard PDM mic instead of USB-C headset inline mic"


def test_ic_ooc_crossfade_and_laugh_ducking_and_bbox_transient():
    sr = 48000
    pipe = EdgeVoicePipeline(sample_rate=sr)
    # Inject synthetic 100ms laugh clip into frost_deathlord
    t = np.linspace(0, 0.1, int(sr * 0.1), endpoint=False, dtype=np.float32)
    laugh_clip = 0.6 * np.sin(2 * np.pi * 240.0 * t)
    pipe.active_slot.laugh_clips["belly_laugh"] = laugh_clip

    # 1. Process 20ms spoken frame in IC mode
    frame = (0.25 * np.sin(2 * np.pi * 140.0 * np.linspace(0, 0.02, 960, endpoint=False))).astype(np.float32)
    out_ic = pipe.process_block(frame)
    assert out_ic.shape == frame.shape
    assert np.isfinite(out_ic).all()

    # 2. Switch to OOC and verify click-free transition completes within 20ms block
    pipe.set_ic_mode(False)
    out_ooc = pipe.process_block(frame)
    assert out_ooc.shape == frame.shape
    assert np.max(np.abs(np.diff(out_ooc))) < 0.25, "Crossfade must not produce discontinuity click"

    # 3. Switch back to IC and trigger "哈哈哈" paralinguistic laugh overlay
    pipe.set_ic_mode(True)
    _ = pipe.process_block(frame)
    assert pipe.trigger_paralinguistic_laugh(0.95) is True
    out_laugh = pipe.process_block(frame * 0.05)
    assert float(np.sqrt(np.mean(out_laugh ** 2))) > 0.10, "Laugh clip must sound loudly even over quiet dry input"
