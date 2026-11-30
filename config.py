"""Central configuration management for the Automated Annotation System."""

from __future__ import annotations

import logging
import os
import shutil
from pathlib import Path
from typing import Dict

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

INPUT_DIR = BASE_DIR / "input"
OUTPUT_DIR = BASE_DIR / "output"
INPUT_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TRANSCRIPT_OUTPUT_PATH = OUTPUT_DIR / "transcript.json"
ANNOTATION_PLAN_OUTPUT_PATH = OUTPUT_DIR / "annotation_plan.json"
FINAL_VIDEO_OUTPUT_PATH = OUTPUT_DIR / "final_annotated_video.mp4"
PIPELINE_LOG_PATH = OUTPUT_DIR / "pipeline.log"

SUPPORTED_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg"}
SUPPORTED_AUDIO_EXTENSIONS = {".mp3", ".wav", ".m4a", ".ogg", ".flac", ".aac", ".webm", ".mpeg"}

VIDEO_WIDTH = 1920
VIDEO_HEIGHT = 1080
VIDEO_FPS = 30
VIDEO_CODEC = "libx264"
AUDIO_CODEC = "aac"

PEN_COLORS: Dict[str, tuple[int, int, int]] = {
    "black": (24, 24, 36),
    "blue": (21, 101, 192),
    "green": (46, 125, 50),
    "red": (198, 40, 40),
    "yellow": (255, 238, 88),
    "orange": (230, 81, 0),
    "purple": (106, 27, 154),
}


def get_env(key: str, default: str = "") -> str:
    """Return environment variable value without logging secrets."""
    return os.getenv(key, default).strip()


def get_deepgram_api_key() -> str:
    return get_env("DEEPGRAM_API_KEY")


def get_gemini_api_key() -> str:
    return get_env("GEMINI_API_KEY")


def get_deepgram_model() -> str:
    return get_env("DEEPGRAM_MODEL", "nova-3") or "nova-3"


def get_gemini_model() -> str:
    return get_env("GEMINI_MODEL", "gemini-3.6-flash") or "gemini-3.6-flash"


def get_transcription_language() -> str:
    return get_env("TRANSCRIPTION_LANGUAGE", "multi") or "multi"


def get_annotation_lead_time() -> float:
    raw = get_env("ANNOTATION_LEAD_TIME", "0.4")
    try:
        val = float(raw)
        return max(0.0, min(val, 2.0))
    except ValueError:
        return 0.4


def is_api_key_configured(key_value: str) -> bool:
    """Check if an API key is present and not a placeholder."""
    if not key_value:
        return False
    placeholders = {"your_deepgram_key", "your_gemini_key", "changeme", "none", "null"}
    return key_value.lower() not in placeholders and len(key_value) > 8


def get_ffmpeg_binary() -> str:
    """Locate ffmpeg executable on PATH or via imageio-ffmpeg."""
    system_ffmpeg = shutil.which("ffmpeg")
    if system_ffmpeg:
        return system_ffmpeg
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as exc:
        raise RuntimeError(
            "FFmpeg executable not found. Install ffmpeg via Homebrew ('brew install ffmpeg') "
            "or ensure imageio-ffmpeg is installed."
        ) from exc


def get_ffprobe_binary() -> str | None:
    """Locate ffprobe executable if available."""
    return shutil.which("ffprobe")


def configure_logging(level: int = logging.INFO) -> logging.Logger:
    """Configure structured logging to console and output/pipeline.log."""
    logger = logging.getLogger("automated_annotation")
    if logger.handlers:
        return logger
    logger.setLevel(level)
    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    file_handler = logging.FileHandler(PIPELINE_LOG_PATH, mode="a", encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    return logger
