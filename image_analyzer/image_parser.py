"""Stage 1: Input validation, image layout & diagram detection, and caching."""

from __future__ import annotations

import hashlib
import json
import logging
import subprocess
import wave
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

from config import (
    OUTPUT_DIR,
    SUPPORTED_AUDIO_EXTENSIONS,
    SUPPORTED_IMAGE_EXTENSIONS,
    get_ffmpeg_binary,
    get_ffprobe_binary,
)
from image_analyzer.ocr import OCREngine
from schemas import BoundingBox, DiagramRegion, ImageAnalysisResult, OCRTextElement

logger = logging.getLogger("automated_annotation.image_parser")

_CACHE_DIR = OUTPUT_DIR / ".cache"


class InputValidationError(ValueError):
    """Raised when an input image or audio file fails validation."""


def validate_image(image_path: str | Path) -> Tuple[int, int]:
    """Validate question image file format, readability, and dimensions."""
    path = Path(image_path)
    if not path.exists() or not path.is_file():
        raise InputValidationError(f"Question image not found: {path}")
    if path.suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS:
        raise InputValidationError(
            f"Unsupported image format '{path.suffix}'. Supported: {sorted(SUPPORTED_IMAGE_EXTENSIONS)}"
        )
    if path.stat().st_size == 0:
        raise InputValidationError(f"Question image file is empty: {path}")

    try:
        with Image.open(path) as img:
            img.verify()
        with Image.open(path) as img:
            width, height = img.size
    except Exception as exc:
        raise InputValidationError(f"Unreadable or corrupted image '{path}': {exc}") from exc

    if width < 64 or height < 64:
        raise InputValidationError(
            f"Image dimensions ({width}x{height}) are too small; minimum is 64x64."
        )
    return width, height


def get_audio_duration(audio_path: str | Path) -> float:
    """Determine audio duration in seconds using wave or ffprobe/ffmpeg."""
    path = Path(audio_path)
    if path.suffix.lower() == ".wav":
        try:
            with wave.open(str(path), "rb") as wf:
                frames = wf.getnframes()
                rate = wf.getframerate()
                if rate > 0:
                    return frames / float(rate)
        except Exception:
            pass

    # For MP3/M4A/etc., measure exact decoded duration via ffmpeg -f null -
    # (VBR MP3 headers without Xing tags often report inaccurate container durations).
    ffmpeg = get_ffmpeg_binary()
    res_dec = subprocess.run(
        [ffmpeg, "-i", str(path), "-f", "null", "-"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    import re

    time_matches = re.findall(r"time=(\d+):(\d+):(\d+(?:\.\d+)?)", res_dec.stderr or "")
    if time_matches:
        h, m, s = int(time_matches[-1][0]), int(time_matches[-1][1]), float(time_matches[-1][2])
        decoded_dur = h * 3600 + m * 60 + s
        if decoded_dur > 0.1:
            return decoded_dur

    ffprobe = get_ffprobe_binary()
    if ffprobe:
        try:
            res = subprocess.run(
                [
                    ffprobe,
                    "-v",
                    "error",
                    "-show_entries",
                    "format=duration",
                    "-of",
                    "default=noprint_wrappers=1:nokey=1",
                    str(path),
                ],
                capture_output=True,
                text=True,
                timeout=15,
            )
            if res.returncode == 0 and res.stdout.strip():
                return float(res.stdout.strip())
        except Exception:
            pass

    match = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", res_dec.stderr or "")
    if match:
        h, m, s = int(match.group(1)), int(match.group(2)), float(match.group(3))
        return h * 3600 + m * 60 + s

    raise InputValidationError(f"Could not determine duration of audio file: {path}")


def validate_audio(audio_path: str | Path) -> float:
    """Validate teacher audio file format, readability, and duration."""
    path = Path(audio_path)
    if not path.exists() or not path.is_file():
        raise InputValidationError(f"Audio file not found: {path}")
    if path.suffix.lower() not in SUPPORTED_AUDIO_EXTENSIONS:
        raise InputValidationError(
            f"Unsupported audio format '{path.suffix}'. Supported: {sorted(SUPPORTED_AUDIO_EXTENSIONS)}"
        )
    if path.stat().st_size == 0:
        raise InputValidationError(f"Audio file is empty: {path}")

    duration = get_audio_duration(path)
    if duration < 0.2:
        raise InputValidationError(f"Audio duration ({duration:.2f}s) is too short.")
    return duration


def validate_inputs(image_path: str | Path, audio_path: str | Path) -> Tuple[Tuple[int, int], float]:
    """Validate both question image and teacher audio."""
    dims = validate_image(image_path)
    duration = validate_audio(audio_path)
    return dims, duration


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _detect_diagrams(
    image_bgr: np.ndarray, text_elements: List[OCRTextElement]
) -> List[DiagramRegion]:
    """Detect non-text visual structures (diagrams, figures, axes) using contour analysis."""
    h, w = image_bgr.shape[:2]
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    # Adaptive threshold to capture drawn lines/shapes
    thresh = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 25, 12
    )

    # Mask out OCR text regions so we don't confuse text with diagrams
    mask = thresh.copy()
    for elem in text_elements:
        b = elem.bbox
        pad = 6
        x1 = max(0, b.x - pad)
        y1 = max(0, b.y - pad)
        x2 = min(w, b.x2 + pad)
        y2 = min(h, b.y2 + pad)
        mask[y1:y2, x1:x2] = 0

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
    closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    diagrams: List[DiagramRegion] = []
    min_area = max(1500, int(w * h * 0.004))
    idx = 0
    for cnt in contours:
        x, y, cw, ch = cv2.boundingRect(cnt)
        if cw * ch < min_area:
            continue
        # Ignore full-page borders
        if cw > w * 0.92 and ch > h * 0.92:
            continue
        idx += 1
        diagrams.append(
            DiagramRegion(
                id=f"diagram_{idx:02d}",
                bbox=BoundingBox(x=x, y=y, width=cw, height=ch, confidence=0.8),
                description="Detected non-text visual diagram or figure",
            )
        )
    return diagrams


def _find_blank_regions(
    width: int,
    height: int,
    elements: List[OCRTextElement],
    diagrams: List[DiagramRegion],
) -> List[BoundingBox]:
    """Identify open blank regions suitable for writing annotations."""
    occupied = [e.bbox for e in elements] + [d.bbox for d in diagrams]
    if not occupied:
        return [BoundingBox(x=40, y=40, width=max(100, width - 80), height=max(100, height - 80))]

    max_y2 = max(b.y2 for b in occupied)
    max_x2 = max(b.x2 for b in occupied)
    blank_regions: List[BoundingBox] = []

    # Space below the question
    if height - max_y2 >= 120:
        blank_regions.append(
            BoundingBox(
                x=40,
                y=min(height - 10, max_y2 + 24),
                width=max(100, width - 80),
                height=max(80, height - max_y2 - 44),
            )
        )
    # Space to the right of the question
    if width - max_x2 >= 240:
        blank_regions.append(
            BoundingBox(
                x=min(width - 10, max_x2 + 24),
                y=40,
                width=max(100, width - max_x2 - 44),
                height=max(100, height - 80),
            )
        )
    return blank_regions


def analyze_image(
    image_path: str | Path,
    ocr_engine: Optional[OCREngine] = None,
    use_cache: bool = True,
) -> ImageAnalysisResult:
    """Perform Stage 1 image validation, OCR, diagram detection, and layout parsing."""
    path = Path(image_path)
    width, height = validate_image(path)

    _CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_file = _CACHE_DIR / f"ocr_{_file_sha256(path)[:16]}.json"
    if use_cache and cache_file.exists():
        try:
            data = json.loads(cache_file.read_text(encoding="utf-8"))
            cached = ImageAnalysisResult(**data)
            if cached.width == width and cached.height == height:
                logger.info("Loaded cached image analysis from %s", cache_file.name)
                return cached
        except Exception:
            pass

    image_bgr = cv2.imread(str(path))
    if image_bgr is None:
        raise InputValidationError(f"OpenCV failed to decode image: {path}")

    engine = ocr_engine or OCREngine()
    full_text, elements = engine.extract(image_bgr)
    numbers = [e for e in elements if e.element_type == "number"]
    formulas = [e for e in elements if e.element_type == "formula"]
    diagrams = _detect_diagrams(image_bgr, elements)
    blank_regions = _find_blank_regions(width, height, elements, diagrams)

    question_region: Optional[BoundingBox] = None
    if elements:
        qx1 = min(e.bbox.x for e in elements)
        qy1 = min(e.bbox.y for e in elements)
        qx2 = max(e.bbox.x2 for e in elements)
        qy2 = max(e.bbox.y2 for e in elements)
        question_region = BoundingBox(x=qx1, y=qy1, width=qx2 - qx1, height=qy2 - qy1)

    result = ImageAnalysisResult(
        image_path=str(path),
        width=width,
        height=height,
        full_text=full_text,
        elements=elements,
        numbers=numbers,
        formulas=formulas,
        diagrams=diagrams,
        blank_regions=blank_regions,
        question_region=question_region,
    )

    if use_cache:
        cache_file.write_text(result.model_dump_json(indent=2), encoding="utf-8")

    logger.info(
        "Stage 1 complete: %dx%d, %d OCR elements (%d numbers), %d diagrams",
        width,
        height,
        len(elements),
        len(numbers),
        len(diagrams),
    )
    return result
