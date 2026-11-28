"""Local OCR engine using RapidOCR with sub-token bounding-box refinement."""

from __future__ import annotations

import logging
import re
from typing import List, Optional, Tuple

import cv2
import numpy as np

from schemas import BoundingBox, OCRTextElement

logger = logging.getLogger("automated_annotation.ocr")

_NUMBER_UNIT_RE = re.compile(
    r"(?P<num>[-+]?\d+(?:\.\d+)?)\s*(?P<unit>(?:m/s\^?2|m/s²|m/s|km/h|cm|mm|m|kg|g|s|sec|seconds|metres per second squared|metres per second|meters per second squared|meters per second|N|J|W|V|A|Hz|°|deg)?)",
    re.IGNORECASE,
)
_FORMULA_RE = re.compile(r"[=+\-*/^×÷√∑∫]|(?:\b[a-zA-Z]\s*=\s*)")


class OCREngine:
    """Extracts text, numbers, formulas, and bounding boxes from question images."""

    def __init__(self) -> None:
        self._engine = None

    def _get_engine(self):
        if self._engine is None:
            from rapidocr_onnxruntime import RapidOCR

            self._engine = RapidOCR()
        return self._engine

    def extract(self, image_bgr: np.ndarray) -> Tuple[str, List[OCRTextElement]]:
        """Run OCR on a BGR image and return full text + structured elements."""
        engine = self._get_engine()
        result, _ = engine(image_bgr)
        if not result:
            logger.warning("OCR returned no text detections.")
            return "", []

        elements: List[OCRTextElement] = []
        lines: List[str] = []
        idx = 0

        # Sort top-to-bottom, left-to-right
        sorted_items = sorted(
            result,
            key=lambda item: (min(pt[1] for pt in item[0]), min(pt[0] for pt in item[0])),
        )

        for box_pts, text, conf in sorted_items:
            text_clean = str(text).strip()
            if not text_clean:
                continue
            lines.append(text_clean)

            xs = [int(round(pt[0])) for pt in box_pts]
            ys = [int(round(pt[1])) for pt in box_pts]
            x1 = max(0, min(xs))
            y1 = max(0, min(ys))
            x2 = max(x1 + 1, max(xs))
            y2 = max(y1 + 1, max(ys))
            bbox = BoundingBox(
                x=x1,
                y=y1,
                width=x2 - x1,
                height=y2 - y1,
                confidence=float(min(max(conf, 0.0), 1.0)),
            )

            elem_type = self._classify_text(text_clean)
            idx += 1
            elements.append(
                OCRTextElement(
                    id=f"ocr_{idx:03d}",
                    text=text_clean,
                    bbox=bbox,
                    element_type=elem_type,
                )
            )

            # Extract sub-boxes for embedded numbers/values so highlights target exact values
            sub_elements = self._extract_numeric_sub_elements(text_clean, bbox, start_idx=idx)
            for sub in sub_elements:
                idx += 1
                sub.id = f"ocr_{idx:03d}"
                elements.append(sub)

        full_text = "\n".join(lines)
        return full_text, elements

    @staticmethod
    def _classify_text(text: str) -> str:
        stripped = text.strip()
        if re.fullmatch(r"[-+]?\d+(?:\.\d+)?(?:\s*[a-zA-Z/²³^]+)?", stripped):
            return "number"
        if _FORMULA_RE.search(stripped) and any(ch.isdigit() or ch == "=" for ch in stripped):
            return "formula"
        # Only treat single-letter/point identifiers (e.g. 'A', 'B', 'P1') as diagram labels,
        # not multi-letter uppercase watermarks or section tags like 'PW', 'NEET', 'Q1.'
        if re.fullmatch(r"[A-Z](?:\d|')?", stripped):
            return "label"
        return "text"

    @staticmethod
    def _extract_numeric_sub_elements(
        line_text: str, line_bbox: BoundingBox, start_idx: int
    ) -> List[OCRTextElement]:
        """Estimate tighter bounding boxes for numeric values inside a longer text line."""
        from annotation.matcher import _CHAR_WEIGHTS

        sub_elements: List[OCRTextElement] = []
        total_len = max(len(line_text), 1)
        if total_len < 6:
            return sub_elements

        weights = [_CHAR_WEIGHTS.get(ch, 1.0) for ch in line_text]
        total_w = max(sum(weights), 1.0)

        for match in _NUMBER_UNIT_RE.finditer(line_text):
            matched_str = match.group(0).strip()
            if not matched_str:
                continue
            num_str = match.group("num")
            unit_str = (match.group("unit") or "").strip() or None
            try:
                num_val: Optional[float] = float(num_str)
            except ValueError:
                num_val = None

            char_start, char_end = match.span()
            # If the match covers almost the whole line, skip creating a duplicate
            if (char_end - char_start) >= total_len - 2:
                continue

            prefix_w = sum(weights[:char_start])
            span_w = sum(weights[char_start:char_end])
            sub_x = line_bbox.x + int(round((prefix_w / total_w) * line_bbox.width))
            sub_w = max(16, int(round((span_w / total_w) * line_bbox.width)))
            sub_x = max(line_bbox.x, min(sub_x, line_bbox.x2 - 8))
            sub_w = min(line_bbox.width, min(sub_w + 4, line_bbox.x2 - sub_x + 4))
            sub_bbox = BoundingBox(
                x=max(0, sub_x - 2),
                y=line_bbox.y,
                width=max(12, sub_w),
                height=line_bbox.height,
                confidence=line_bbox.confidence,
            )
            sub_elements.append(
                OCRTextElement(
                    id=f"ocr_{start_idx:03d}",
                    text=matched_str,
                    bbox=sub_bbox,
                    element_type="number",
                    numeric_value=num_val,
                    unit=unit_str,
                )
            )
        return sub_elements
