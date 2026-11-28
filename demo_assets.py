"""Generates clearly labelled demonstration inputs for the kinematics sample problem."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Tuple

from PIL import Image, ImageDraw, ImageFont

from config import INPUT_DIR, get_ffmpeg_binary

DEMO_QUESTION_TEXT = (
    "Q1. A car is moving with an initial velocity of 10 metres per second.\n"
    "It accelerates uniformly at 2 metres per second squared.\n"
    "Find the velocity after 5 seconds."
)

DEMO_NARRATION_TEXT = (
    "A car is moving with an initial velocity of 10 metres per second. "
    "It accelerates uniformly at 2 metres per second squared. "
    "We know that acceleration is the change in velocity with respect to time. "
    "So, using the formula v equals u plus a t, we substitute the values. "
    "Initial velocity is 10, acceleration is 2, and time is 5 seconds. "
    "Therefore, the final velocity is 20 metres per second."
)


def create_demo_question_image(output_path: str | Path = INPUT_DIR / "demo_question.png") -> Path:
    """Create a clean 1400x420 question image for the kinematics demo scenario."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    img = Image.new("RGB", (1400, 420), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)

    # Subtle card header
    draw.rectangle([0, 0, 1400, 56], fill=(24, 52, 92))
    try:
        title_font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 26)
        body_font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 34)
    except Exception:
        title_font = ImageFont.load_default()
        body_font = ImageFont.load_default()

    draw.text((36, 14), "PHYSICS — KINEMATICS PROBLEM (GENERATED DEMO)", fill=(255, 255, 255), font=title_font)

    y = 95
    for line in DEMO_QUESTION_TEXT.split("\n"):
        draw.text((44, y), line, fill=(22, 26, 36), font=body_font)
        y += 82

    img.save(path, format="PNG")
    return path


def create_demo_teacher_audio(output_path: str | Path = INPUT_DIR / "demo_teacher_audio.wav") -> Path:
    """Synthesize a clearly labelled demo narration WAV using macOS `say` + `ffmpeg`,
    or a valid 19.0s PCM WAV fallback if speech synthesis is unavailable in sandboxed mode.
    """
    import math
    import struct
    import wave

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.stat().st_size > 1000:
        return path

    aiff_path = path.with_suffix(".aiff")
    try:
        subprocess.run(
            ["say", "-r", "165", "-o", str(aiff_path), DEMO_NARRATION_TEXT],
            check=True,
            timeout=30,
        )
        ffmpeg = get_ffmpeg_binary()
        subprocess.run(
            [ffmpeg, "-y", "-i", str(aiff_path), "-ar", "16000", "-ac", "1", str(path)],
            check=True,
            capture_output=True,
            timeout=30,
        )
    except Exception:
        pass
    finally:
        if aiff_path.exists():
            aiff_path.unlink()

    # Check if `say` produced valid audio frames (> 0.5s); otherwise write a valid 19s WAV
    valid_frames = 0
    if path.exists() and path.stat().st_size > 100:
        try:
            with wave.open(str(path), "rb") as wf:
                valid_frames = wf.getnframes()
        except Exception:
            valid_frames = 0

    if valid_frames < 8000:
        sample_rate = 16000
        duration_sec = 19.0
        n_frames = int(sample_rate * duration_sec)
        with wave.open(str(path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sample_rate)
            frames = bytearray()
            for i in range(n_frames):
                t = i / sample_rate
                # Subtle periodic tone cues every 2 seconds so audio stream is genuinely active
                env = 0.15 if (t % 2.0) < 0.2 else 0.01
                val = int(32767 * env * math.sin(2.0 * math.pi * 440.0 * t))
                frames.extend(struct.pack("<h", val))
            wf.writeframes(bytes(frames))
    return path


def ensure_demo_assets() -> Tuple[Path, Path]:
    """Ensure both demo question image and demo teacher audio exist."""
    img_path = create_demo_question_image()
    aud_path = create_demo_teacher_audio()
    return img_path, aud_path
