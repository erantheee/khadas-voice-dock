"""Zero-dependency ElevenLabs Voice Design & Laugh Clip Synthesizer (8765 protocol).

Uses standard library `urllib.request` so it runs directly on Khadas Edge2 without extra wheels.
"""

from __future__ import annotations

import base64
import io
import json
import os
import urllib.error
import urllib.request
import wave
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

BASE_URL = "https://api.elevenlabs.io"

STYLE_PRESET_PROMPTS: Dict[str, str] = {
    "gender_swap": (
        "Rich, natural adult opposite-gender voice with clear vocal cord closure, warm chest resonance, "
        "authentic human breath and conversational cadence, zero robotic artifacts."
    ),
    "frost_deathlord": (
        "Deep, menacing undead Lich King warlord voice, icy gravelly baritone with hollow cathedral "
        "authority, slow commanding rhythm and chilling royal gravitas."
    ),
    "goblin": (
        "High-pitched, pinched-throat mischievous goblin merchant / murloc-like raspy creature voice, "
        "sly fast-talking nasal cackle, hyper-expressive comedic fantasy timbre."
    ),
    "pop_harmony": (
        "Bright, polished modern pop lead vocalist with airy studio presence, silky vibrato, "
        "energetic melodic phrasing and warm upper-register clarity."
    ),
}


def load_env_key(name: str = "ELEVENLABS_API_KEY", env_path: str = ".env") -> str:
    val = os.getenv(name, "").strip()
    if val:
        return val
    p = Path(env_path)
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.startswith(f"{name}="):
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    return ""


def float32_to_wav_bytes(pcm: np.ndarray, sample_rate: int = 16000) -> bytes:
    pcm16 = np.clip(pcm * 32767.0, -32767.0, 32767.0).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(pcm16.tobytes())
    return buf.getvalue()


def _http_json(method: str, path: str, payload: Optional[Dict[str, Any]], api_key: str, timeout: float = 60.0) -> Any:
    body = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(
        f"{BASE_URL}{path}",
        data=body,
        method=method,
        headers={
            "xi-api-key": api_key,
            "Content-Type": "application/json",
            "Accept": "application/json",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:300]
        raise RuntimeError(f"ElevenLabs HTTP {exc.code}: {detail}") from exc


def _http_bytes(method: str, path: str, payload: Dict[str, Any], api_key: str, timeout: float = 60.0) -> bytes:
    req = urllib.request.Request(
        f"{BASE_URL}{path}",
        data=json.dumps(payload).encode("utf-8"),
        method=method,
        headers={
            "xi-api-key": api_key,
            "Content-Type": "application/json",
            "Accept": "audio/mpeg, audio/wav, */*",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.read()
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:300]
        raise RuntimeError(f"ElevenLabs TTS HTTP {exc.code}: {detail}") from exc


def design_voice_previews(
    voice_description: str,
    reference_wav_bytes: Optional[bytes] = None,
    prompt_strength: float = 0.65,
    preview_text: str = "",
    api_key: str = "",
) -> List[Dict[str, Any]]:
    """Call ElevenLabs /v1/text-to-voice/design (8765 protocol) -> returns up to 3 preview candidates."""
    key = api_key or load_env_key("ELEVENLABS_API_KEY")
    if not key:
        raise RuntimeError("Missing ELEVENLABS_API_KEY")

    default_text = (
        "Listen closely, friend! Our adventure begins right now—haha, stay sharp, "
        "keep your spirits high, and let everyone hear your true voice!"
    )
    text_to_use = preview_text.strip() if len(preview_text.strip()) >= 100 else default_text

    desc = (voice_description or "").strip()
    if len(desc) < 25:
        desc = (
            f"{desc}, rich natural expressive human voice with clear articulation, "
            "warm chest resonance and authentic conversational cadence."
        ).strip(", ")

    payload: Dict[str, Any] = {
        "voice_description": desc[:900],
        "model_id": "eleven_ttv_v3",
        "guidance_scale": 5.0,
        "should_enhance": False,
        "text": text_to_use[:320],
    }
    if reference_wav_bytes:
        payload["reference_audio_base64"] = base64.b64encode(reference_wav_bytes).decode("ascii")
        payload["prompt_strength"] = max(0.05, min(0.95, float(prompt_strength)))

    res = _http_json("POST", "/v1/text-to-voice/design", payload, key, timeout=65.0)
    previews = res.get("previews", [])
    return [
        {
            "generated_voice_id": p["generated_voice_id"],
            "audio_base_64": p["audio_base_64"],
            "media_type": p.get("media_type", "audio/mpeg"),
            "duration_secs": p.get("duration_secs", 0.0),
        }
        for p in previews
    ]


def save_designed_voice(
    voice_name: str,
    voice_description: str,
    generated_voice_id: str,
    api_key: str = "",
) -> Dict[str, Any]:
    key = api_key or load_env_key("ELEVENLABS_API_KEY")
    if not key:
        raise RuntimeError("Missing ELEVENLABS_API_KEY")
    payload = {
        "voice_name": voice_name[:60],
        "voice_description": voice_description[:500],
        "generated_voice_id": generated_voice_id,
    }
    try:
        return _http_json("POST", "/v1/text-to-voice", payload, key, timeout=30.0)
    except RuntimeError as exc:
        if "voice_limit_reached" not in str(exc):
            raise
        # Auto-free oldest generated/cloned slot (same strategy as 8765 voice_foundry.py)
        voices = _http_json("GET", "/v1/voices", None, key, timeout=15.0).get("voices", [])
        custom = [v for v in voices if v.get("category") in ("generated", "cloned")]
        if not custom:
            raise
        victim_id = custom[-1]["voice_id"]
        _http_json("DELETE", f"/v1/voices/{victim_id}", None, key, timeout=15.0)
        return _http_json("POST", "/v1/text-to-voice", payload, key, timeout=30.0)


def synthesize_laugh_pcm(
    voice_id: str,
    target_sr: int = 48000,
    api_key: str = "",
) -> np.ndarray:
    """Synthesize an authentic expressive laugh clip in PCM format using ElevenLabs."""
    key = api_key or load_env_key("ELEVENLABS_API_KEY")
    if not key:
        raise RuntimeError("Missing ELEVENLABS_API_KEY")
    pcm_bytes = _http_bytes(
        "POST",
        f"/v1/text-to-speech/{voice_id}?output_format=pcm_24000",
        {
            "text": "[laughs] Hahahaha! Oh, that's brilliant!",
            "model_id": "eleven_v3",
            "voice_settings": {
                "stability": 0.25,
                "similarity_boost": 0.90,
                "style": 0.85,
                "use_speaker_boost": True,
            },
        },
        key,
        timeout=35.0,
    )
    arr_24k = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0
    if target_sr == 24000:
        return arr_24k
    # Fast 2x linear/poly resample 24k -> 48k
    x_old = np.arange(len(arr_24k), dtype=np.float64)
    x_new = np.linspace(0, max(1, len(arr_24k) - 1), int(len(arr_24k) * target_sr / 24000))
    return np.interp(x_new, x_old, arr_24k).astype(np.float32)
