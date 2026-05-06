from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import requests


@dataclass
class ChatterboxNarrationSettings:
    base_url: str
    voice_path: Path | None = None
    exaggeration: float = 0.4
    cfg_weight: float = 0.65
    temperature: float = 0.72
    pace: float = 1.0
    model_variant: str = "500m"


def apply_paralinguistic_cues(text: str) -> str:
    """Convert simple inline paralinguistic tags into readable prosody cues.

    Supported tags include:
    - [[pause]] / [[pause:300ms]]
    - [[whisper]] / [[urgent]] / [[soft]]
    - [[emphasis]]
    """
    transformed = text

    # Time-bound and generic pause tags.
    transformed = re.sub(r"\[\[\s*pause\s*:\s*\d+\s*ms\s*\]\]", " ... ", transformed, flags=re.IGNORECASE)
    transformed = re.sub(r"\[\[\s*pause\s*\]\]", " ... ", transformed, flags=re.IGNORECASE)

    # Style tags mapped to lightweight spoken cues.
    transformed = re.sub(r"\[\[\s*whisper\s*\]\]", " softly, ", transformed, flags=re.IGNORECASE)
    transformed = re.sub(r"\[\[\s*soft\s*\]\]", " quietly, ", transformed, flags=re.IGNORECASE)
    transformed = re.sub(r"\[\[\s*urgent(?:\s*:\s*[0-9.]+)?\s*\]\]", " urgently, ", transformed, flags=re.IGNORECASE)
    transformed = re.sub(r"\[\[\s*emphasis\s*\]\]", " indeed, ", transformed, flags=re.IGNORECASE)

    # Remove unknown bracket tags so they do not get read literally.
    transformed = re.sub(r"\[\[[^\]]+\]\]", " ", transformed)

    # Normalize spacing after replacements.
    transformed = re.sub(r"\s{2,}", " ", transformed)
    transformed = re.sub(r"\n{3,}", "\n\n", transformed)
    return transformed.strip()


def _convert_to_wav(source_audio: Path, target_wav: Path) -> None:
    ffmpeg_path = shutil.which("ffmpeg")
    if ffmpeg_path:
        subprocess.run(
            [
                ffmpeg_path,
                "-y",
                "-i",
                str(source_audio),
                "-acodec",
                "pcm_s16le",
                "-ar",
                "44100",
                "-ac",
                "1",
                str(target_wav),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        return

    afconvert_path = shutil.which("afconvert")
    if afconvert_path:
        subprocess.run(
            [
                afconvert_path,
                "-f",
                "WAVE",
                "-d",
                "LEI16@44100",
                str(source_audio),
                str(target_wav),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        return

    raise RuntimeError("Narration conversion failed: neither ffmpeg nor afconvert is available")


def try_chatterbox_narration(
    text: str,
    output_wav: Path,
    settings: ChatterboxNarrationSettings,
    report: Callable[[str], None] | None = None,
) -> tuple[bool, str]:
    """Best-effort Chatterbox narration via HTTP endpoint, returning (ok, detail)."""
    base_url = (settings.base_url or "").rstrip("/")
    if not base_url:
        return False, "Chatterbox base URL is empty."

    payload = {
        "input": text,
        "text": text,
        "model": settings.model_variant,
        "speed": float(settings.pace),
        "temperature": float(settings.temperature),
        "cfg_weight": float(settings.cfg_weight),
        "exaggeration": float(settings.exaggeration),
        "format": "wav",
    }
    if settings.voice_path is not None and settings.voice_path.exists():
        payload["voice"] = str(settings.voice_path)
        payload["voice_path"] = str(settings.voice_path)

    attempted: list[str] = []
    endpoints = [
        f"{base_url}/v1/audio/speech",
        f"{base_url}/tts",
    ]

    output_wav.parent.mkdir(parents=True, exist_ok=True)

    for endpoint in endpoints:
        attempted.append(endpoint)
        try:
            if report is not None:
                report(f"Trying Chatterbox endpoint: {endpoint}")
            response = requests.post(endpoint, json=payload, timeout=180)
            if response.status_code >= 400:
                continue
            if not response.content:
                continue

            content_type = (response.headers.get("content-type") or "").lower()
            if "audio" in content_type or response.content[:4] == b"RIFF":
                output_wav.write_bytes(response.content)
                return True, f"Generated via Chatterbox endpoint {endpoint}"

            # Some servers return a path in JSON payload.
            try:
                body = response.json()
            except ValueError:
                continue
            for key in ("audio_path", "path", "file"):
                raw = body.get(key)
                if isinstance(raw, str) and raw:
                    src = Path(raw)
                    if src.exists() and src.is_file():
                        _convert_to_wav(src, output_wav)
                        return True, f"Generated via Chatterbox path response from {endpoint}"
        except Exception:
            continue

    return False, "No compatible Chatterbox API endpoint responded. Tried: " + ", ".join(attempted)


def narrate_with_say(text: str, output_wav: Path, narration_pace: float, temp_dir: Path) -> None:
    say_path = shutil.which("say")
    if not say_path:
        raise RuntimeError("macOS 'say' command not found for fallback narration")

    temp_dir.mkdir(parents=True, exist_ok=True)
    text_path = temp_dir / "narration_input.txt"
    aiff_path = temp_dir / "narration_output.aiff"
    text_path.write_text(text, encoding="utf-8")

    rate = max(90, min(320, int(round(175 * narration_pace))))
    subprocess.run([say_path, "-r", str(rate), "-f", str(text_path), "-o", str(aiff_path)], check=True)
    _convert_to_wav(aiff_path, output_wav)
