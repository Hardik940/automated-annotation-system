"""Natural teacher-style stroke-based handwriting, highlight, and diagram renderer."""

from __future__ import annotations

import hashlib
import math
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from annotation.planner import ScheduledAnnotation
from config import PEN_COLORS

# Authentic handwritten teacher stroke control points in normalized [0..1, 0..1] glyph space.
# Horizontal coordinates stay within [0.12, 0.86] so per-glyph advance widths never overlap.
_GLYPH_STROKES: Dict[str, List[List[Tuple[float, float]]]] = {
    "0": [[(0.52, 0.14), (0.24, 0.28), (0.18, 0.56), (0.28, 0.84), (0.54, 0.90), (0.80, 0.74), (0.82, 0.44), (0.70, 0.18), (0.48, 0.14)]],
    "1": [[(0.48, 0.10), (0.46, 0.90)]],
    "2": [[(0.22, 0.24), (0.44, 0.10), (0.72, 0.16), (0.74, 0.36), (0.50, 0.62), (0.20, 0.88), (0.54, 0.86), (0.84, 0.88)]],
    "3": [[(0.24, 0.18), (0.54, 0.08), (0.76, 0.20), (0.64, 0.42), (0.42, 0.48), (0.74, 0.56), (0.80, 0.78), (0.54, 0.92), (0.22, 0.84)]],
    "4": [[(0.58, 0.10), (0.18, 0.60), (0.84, 0.58)], [(0.62, 0.12), (0.60, 0.92)]],
    "5": [[(0.76, 0.12), (0.30, 0.12), (0.24, 0.46), (0.56, 0.44), (0.80, 0.58), (0.74, 0.84), (0.48, 0.92), (0.22, 0.84)]],
    "6": [[(0.70, 0.10), (0.42, 0.16), (0.24, 0.42), (0.20, 0.74), (0.40, 0.90), (0.70, 0.86), (0.78, 0.64), (0.58, 0.50), (0.24, 0.56)]],
    "7": [[(0.20, 0.12), (0.82, 0.10), (0.40, 0.92)]],
    "8": [[(0.52, 0.48), (0.26, 0.36), (0.28, 0.14), (0.54, 0.08), (0.76, 0.16), (0.74, 0.36), (0.48, 0.48), (0.22, 0.66), (0.26, 0.86), (0.54, 0.92), (0.78, 0.84), (0.76, 0.62), (0.52, 0.48)]],
    "9": [[(0.76, 0.34), (0.54, 0.52), (0.24, 0.44), (0.22, 0.20), (0.48, 0.08), (0.76, 0.20), (0.78, 0.56), (0.66, 0.86), (0.38, 0.92)]],
    "+": [[(0.50, 0.24), (0.48, 0.78)], [(0.20, 0.52), (0.80, 0.50)]],
    "-": [[(0.16, 0.52), (0.84, 0.50)]],
    "−": [[(0.16, 0.52), (0.84, 0.50)]],
    "=": [[(0.20, 0.40), (0.80, 0.42)], [(0.22, 0.62), (0.78, 0.60)]],
    "/": [[(0.76, 0.12), (0.24, 0.92)]],
    "*": [[(0.50, 0.24), (0.50, 0.76)], [(0.24, 0.38), (0.76, 0.64)], [(0.76, 0.38), (0.24, 0.64)]],
    "×": [[(0.24, 0.30), (0.76, 0.74)], [(0.76, 0.30), (0.24, 0.74)]],
    "÷": [[(0.18, 0.50), (0.82, 0.50)], [(0.48, 0.26), (0.52, 0.28)], [(0.48, 0.74), (0.52, 0.76)]],
    "(": [[(0.68, -0.04), (0.42, 0.26), (0.36, 0.52), (0.42, 0.78), (0.68, 1.04)]],
    ")": [[(0.32, -0.04), (0.58, 0.26), (0.64, 0.52), (0.58, 0.78), (0.32, 1.04)]],
    "[": [[(0.68, 0.06), (0.38, 0.06), (0.38, 0.94), (0.68, 0.94)]],
    "]": [[(0.32, 0.06), (0.62, 0.06), (0.62, 0.94), (0.32, 0.94)]],
    ".": [[(0.42, 0.84), (0.50, 0.88)]],
    ",": [[(0.50, 0.80), (0.38, 0.98)]],
    ":": [[(0.46, 0.38), (0.50, 0.40)], [(0.44, 0.78), (0.48, 0.80)]],
    "²": [[(0.22, 0.16), (0.44, 0.04), (0.68, 0.08), (0.66, 0.24), (0.24, 0.42), (0.74, 0.40)]],
    "³": [[(0.24, 0.08), (0.56, 0.04), (0.66, 0.18), (0.42, 0.24), (0.68, 0.32), (0.60, 0.44), (0.24, 0.42)]],
    "→": [[(0.14, 0.52), (0.86, 0.50)], [(0.64, 0.32), (0.86, 0.50), (0.64, 0.70)]],
    "⇒": [[(0.14, 0.42), (0.78, 0.42)], [(0.14, 0.60), (0.78, 0.60)], [(0.56, 0.26), (0.86, 0.51), (0.56, 0.76)]],
    "√": [[(0.14, 0.56), (0.30, 0.88), (0.52, 0.10), (0.86, 0.10)]],
    "a": [[(0.70, 0.42), (0.44, 0.36), (0.22, 0.50), (0.22, 0.78), (0.44, 0.88), (0.68, 0.74), (0.72, 0.40), (0.74, 0.86), (0.84, 0.88)]],
    "b": [[(0.24, 0.08), (0.24, 0.88)], [(0.24, 0.52), (0.52, 0.36), (0.76, 0.48), (0.74, 0.76), (0.50, 0.88), (0.24, 0.80)]],
    "c": [[(0.74, 0.44), (0.50, 0.36), (0.24, 0.50), (0.24, 0.78), (0.50, 0.88), (0.78, 0.80)]],
    "d": [[(0.72, 0.44), (0.44, 0.36), (0.20, 0.54), (0.22, 0.80), (0.48, 0.88), (0.72, 0.72)], [(0.74, 0.06), (0.74, 0.88)]],
    "e": [[(0.24, 0.62), (0.72, 0.58), (0.70, 0.40), (0.46, 0.36), (0.22, 0.52), (0.24, 0.80), (0.50, 0.88), (0.78, 0.80)]],
    "f": [[(0.70, 0.12), (0.48, 0.08), (0.40, 0.24), (0.40, 0.90)], [(0.22, 0.44), (0.66, 0.42)]],
    "g": [[(0.72, 0.44), (0.44, 0.36), (0.22, 0.50), (0.24, 0.76), (0.48, 0.84), (0.72, 0.70)], [(0.72, 0.38), (0.72, 0.96), (0.50, 1.08), (0.24, 1.00)]],
    "h": [[(0.24, 0.08), (0.24, 0.88)], [(0.24, 0.54), (0.48, 0.36), (0.72, 0.46), (0.74, 0.88)]],
    "i": [[(0.46, 0.40), (0.46, 0.88)], [(0.46, 0.16), (0.50, 0.18)]],
    "j": [[(0.56, 0.40), (0.56, 0.96), (0.40, 1.08), (0.22, 1.00)], [(0.56, 0.16), (0.60, 0.18)]],
    "k": [[(0.24, 0.08), (0.24, 0.88)], [(0.70, 0.38), (0.26, 0.64), (0.76, 0.88)]],
    "l": [[(0.40, 0.08), (0.42, 0.80), (0.60, 0.88)]],
    "m": [[(0.14, 0.40), (0.14, 0.88)], [(0.14, 0.52), (0.32, 0.36), (0.48, 0.48), (0.48, 0.88)], [(0.48, 0.52), (0.66, 0.36), (0.82, 0.48), (0.84, 0.88)]],
    "n": [[(0.22, 0.40), (0.22, 0.88)], [(0.22, 0.54), (0.48, 0.36), (0.72, 0.46), (0.76, 0.88)]],
    "o": [[(0.50, 0.36), (0.24, 0.48), (0.24, 0.76), (0.50, 0.88), (0.76, 0.76), (0.74, 0.46), (0.50, 0.36)]],
    "p": [[(0.24, 0.38), (0.24, 1.06)], [(0.24, 0.52), (0.52, 0.36), (0.74, 0.50), (0.72, 0.76), (0.46, 0.86), (0.24, 0.76)]],
    "q": [[(0.72, 0.44), (0.46, 0.36), (0.22, 0.50), (0.24, 0.76), (0.50, 0.86), (0.72, 0.72)], [(0.72, 0.38), (0.72, 1.06)]],
    "r": [[(0.26, 0.40), (0.26, 0.88)], [(0.26, 0.56), (0.48, 0.38), (0.72, 0.42)]],
    "s": [[(0.70, 0.42), (0.46, 0.36), (0.26, 0.48), (0.36, 0.62), (0.68, 0.68), (0.70, 0.82), (0.44, 0.88), (0.22, 0.82)]],
    "t": [[(0.46, 0.10), (0.44, 0.68), (0.54, 0.86), (0.76, 0.88)], [(0.20, 0.38), (0.78, 0.34)]],
    "u": [[(0.22, 0.38), (0.24, 0.76), (0.46, 0.88), (0.72, 0.72), (0.74, 0.38), (0.76, 0.86), (0.84, 0.88)]],
    "v": [[(0.18, 0.34), (0.44, 0.88), (0.70, 0.62), (0.82, 0.34)]],
    "w": [[(0.14, 0.38), (0.32, 0.88), (0.50, 0.54), (0.68, 0.88), (0.84, 0.38)]],
    "x": [[(0.22, 0.38), (0.76, 0.88)], [(0.76, 0.38), (0.22, 0.88)]],
    "y": [[(0.22, 0.38), (0.48, 0.84)], [(0.76, 0.38), (0.40, 1.06)]],
    "z": [[(0.22, 0.40), (0.76, 0.38), (0.22, 0.88), (0.78, 0.88)]],
    "A": [[(0.16, 0.88), (0.50, 0.10), (0.84, 0.88)], [(0.28, 0.60), (0.72, 0.58)]],
    "B": [[(0.24, 0.10), (0.24, 0.88)], [(0.24, 0.10), (0.64, 0.12), (0.74, 0.28), (0.60, 0.46), (0.24, 0.46), (0.68, 0.50), (0.78, 0.70), (0.64, 0.88), (0.24, 0.88)]],
    "C": [[(0.78, 0.20), (0.52, 0.10), (0.24, 0.26), (0.18, 0.52), (0.26, 0.78), (0.54, 0.88), (0.80, 0.76)]],
    "D": [[(0.24, 0.10), (0.24, 0.88)], [(0.24, 0.10), (0.62, 0.14), (0.78, 0.36), (0.78, 0.66), (0.60, 0.86), (0.24, 0.88)]],
    "E": [[(0.74, 0.10), (0.24, 0.10), (0.24, 0.88), (0.76, 0.88)], [(0.24, 0.48), (0.64, 0.48)]],
    "F": [[(0.74, 0.10), (0.24, 0.10), (0.24, 0.88)], [(0.24, 0.48), (0.64, 0.48)]],
    "G": [[(0.76, 0.20), (0.50, 0.10), (0.24, 0.26), (0.20, 0.56), (0.28, 0.80), (0.58, 0.88), (0.78, 0.72), (0.78, 0.52), (0.52, 0.52)]],
    "H": [[(0.24, 0.10), (0.24, 0.88)], [(0.74, 0.10), (0.74, 0.88)], [(0.24, 0.48), (0.74, 0.48)]],
    "I": [[(0.32, 0.10), (0.68, 0.10)], [(0.50, 0.10), (0.50, 0.88)], [(0.32, 0.88), (0.68, 0.88)]],
    "K": [[(0.24, 0.10), (0.24, 0.88)], [(0.74, 0.10), (0.26, 0.50), (0.78, 0.88)]],
    "L": [[(0.26, 0.10), (0.26, 0.88), (0.76, 0.88)]],
    "M": [[(0.16, 0.88), (0.20, 0.10), (0.50, 0.56), (0.80, 0.10), (0.84, 0.88)]],
    "N": [[(0.22, 0.88), (0.22, 0.10), (0.76, 0.88), (0.76, 0.10)]],
    "O": [[(0.50, 0.10), (0.22, 0.24), (0.18, 0.52), (0.24, 0.80), (0.50, 0.88), (0.76, 0.80), (0.80, 0.52), (0.74, 0.24), (0.50, 0.10)]],
    "P": [[(0.24, 0.10), (0.24, 0.88)], [(0.24, 0.10), (0.66, 0.12), (0.76, 0.30), (0.62, 0.50), (0.24, 0.50)]],
    "Q": [[(0.50, 0.10), (0.22, 0.24), (0.18, 0.52), (0.24, 0.80), (0.50, 0.88), (0.76, 0.80), (0.80, 0.52), (0.74, 0.24), (0.50, 0.10)], [(0.56, 0.68), (0.82, 0.94)]],
    "R": [[(0.24, 0.10), (0.24, 0.88)], [(0.24, 0.10), (0.66, 0.12), (0.76, 0.30), (0.62, 0.50), (0.24, 0.50)], [(0.48, 0.50), (0.78, 0.88)]],
    "S": [[(0.74, 0.20), (0.50, 0.10), (0.24, 0.20), (0.26, 0.42), (0.70, 0.54), (0.74, 0.76), (0.48, 0.88), (0.20, 0.78)]],
    "T": [[(0.16, 0.10), (0.84, 0.10)], [(0.50, 0.10), (0.50, 0.88)]],
    "U": [[(0.22, 0.10), (0.24, 0.70), (0.50, 0.88), (0.76, 0.70), (0.78, 0.10)]],
    "V": [[(0.18, 0.10), (0.50, 0.88), (0.82, 0.10)]],
    "W": [[(0.12, 0.10), (0.30, 0.88), (0.50, 0.44), (0.70, 0.88), (0.86, 0.10)]],
    "X": [[(0.20, 0.10), (0.78, 0.88)], [(0.78, 0.10), (0.20, 0.88)]],
    "Y": [[(0.18, 0.10), (0.50, 0.50), (0.80, 0.10)], [(0.50, 0.50), (0.50, 0.88)]],
    "Z": [[(0.20, 0.10), (0.78, 0.10), (0.20, 0.88), (0.80, 0.88)]],
}

# Explicit advance widths (fraction of cell_w) so digits/letters never collide
_ADVANCE_RATIOS: Dict[str, float] = {
    "i": 0.54,
    "l": 0.58,
    "j": 0.62,
    ".": 0.48,
    ",": 0.48,
    ":": 0.52,
    "1": 0.74,
    "(": 0.66,
    ")": 0.66,
    "[": 0.66,
    "]": 0.66,
    "/": 0.78,
    "²": 0.72,
    "³": 0.72,
    "m": 1.12,
    "w": 1.12,
    "M": 1.15,
    "W": 1.18,
    "=": 1.05,
    "+": 1.02,
    "-": 0.96,
    "−": 0.96,
    "→": 1.15,
}


def _catmull_rom_spline(pts: List[Tuple[float, float]], subdivisions: int = 4) -> List[Tuple[int, int]]:
    """Smooth a polyline using centripetal-style Catmull-Rom interpolation."""
    if len(pts) < 3:
        return [(int(round(x)), int(round(y))) for x, y in pts]

    padded = [pts[0]] + pts + [pts[-1]]
    smooth: List[Tuple[int, int]] = []
    for i in range(1, len(padded) - 2):
        p0, p1, p2, p3 = padded[i - 1], padded[i], padded[i + 1], padded[i + 2]
        for s in range(subdivisions):
            t = s / float(subdivisions)
            t2 = t * t
            t3 = t2 * t
            x = 0.5 * (
                (2.0 * p1[0])
                + (-p0[0] + p2[0]) * t
                + (2.0 * p0[0] - 5.0 * p1[0] + 4.0 * p2[0] - p3[0]) * t2
                + (-p0[0] + 3.0 * p1[0] - 3.0 * p2[0] + p3[0]) * t3
            )
            y = 0.5 * (
                (2.0 * p1[1])
                + (-p0[1] + p2[1]) * t
                + (2.0 * p0[1] - 5.0 * p1[1] + 4.0 * p2[1] - p3[1]) * t2
                + (-p0[1] + 3.0 * p1[1] - 3.0 * p2[1] + p3[1]) * t3
            )
            smooth.append((int(round(x)), int(round(y))))
    smooth.append((int(round(pts[-1][0])), int(round(pts[-1][1]))))
    return smooth


def _normalize_math_text(text: str) -> str:
    """Convert sqrt(...) and ^2/^3 notation into clean Unicode radical/superscript form."""
    s = text.replace("^2", "²").replace("^3", "³")
    out: List[str] = []
    i = 0
    low = s.lower()
    while i < len(s):
        if low.startswith("sqrt(", i):
            # Find matching closing parenthesis
            depth = 1
            j = i + 5
            while j < len(s) and depth > 0:
                if s[j] == "(":
                    depth += 1
                elif s[j] == ")":
                    depth -= 1
                j += 1
            if depth == 0:
                inner = _normalize_math_text(s[i + 5 : j - 1].strip())
                # Keep parentheses for compound expressions (e.g. 'a² + b²'), omit for simple terms ('25', 'x')
                has_op = any(op in inner for op in (" ", "+", "-", "−", "*", "×", "/", "÷"))
                out.append(f"√({inner})" if has_op else f"√{inner}")
                i = j
                continue
        out.append(s[i])
        i += 1
    return "".join(out)


def _find_radicand_spans(text: str) -> Dict[int, int]:
    """Map each '√' index in normalized text to the exclusive end index of its radicand."""
    spans: Dict[int, int] = {}
    i = 0
    while i < len(text):
        if text[i] == "√" and i + 1 < len(text):
            if text[i + 1] == "(":
                depth = 1
                j = i + 2
                while j < len(text) and depth > 0:
                    if text[j] == "(":
                        depth += 1
                    elif text[j] == ")":
                        depth -= 1
                    j += 1
                if depth == 0:
                    spans[i] = j
                    i += 1
                    continue
            j = i + 1
            while j < len(text) and (text[j].isalnum() or text[j] in ".²³"):
                j += 1
            if j > i + 1:
                spans[i] = j
        i += 1
    return spans


def _color_bgr(color_name: str) -> Tuple[int, int, int]:
    rgb = PEN_COLORS.get(color_name.lower().strip(), PEN_COLORS["black"])
    return (rgb[2], rgb[1], rgb[0])


class HandwritingRenderer:
    """Progressive stroke-by-stroke natural teacher handwriting & highlighter renderer."""

    def __init__(self) -> None:
        self._stroke_cache: Dict[str, Tuple[List[List[Tuple[int, int]]], Tuple[int, int, int, int]]] = {}

    def _build_text_strokes(
        self, scheduled: ScheduledAnnotation
    ) -> Tuple[List[List[Tuple[int, int]]], Tuple[int, int, int, int]]:
        """Convert annotation text into smooth, slanted, non-overlapping pixel strokes."""
        key = f"{scheduled.instruction.id}:{scheduled.x}:{scheduled.y}:{scheduled.font_scale:.2f}:{scheduled.instruction.content}"
        if key in self._stroke_cache:
            return self._stroke_cache[key]

        text = _normalize_math_text(scheduled.instruction.content)
        radicand_spans = _find_radicand_spans(text)
        active_radicals: List[Tuple[int, float, float, int]] = []  # (insert_idx, start_x, bar_y, end_char_idx)
        cell_h = int(42 * scheduled.font_scale)
        cell_w = int(26 * scheduled.font_scale)
        seed = int(hashlib.md5(key.encode("utf-8")).hexdigest()[:8], 16)

        all_strokes: List[List[Tuple[int, int]]] = []
        cursor_x = float(scheduled.x)
        cursor_y = float(scheduled.y)

        min_px, min_py = 10**9, 10**9
        max_px, max_py = 0, 0

        for idx, ch in enumerate(text):
            if ch == " ":
                cursor_x += cell_w * 0.62
            elif ch == "\n":
                cursor_x = float(scheduled.x)
                cursor_y += cell_h * 1.42
            else:
                # Controlled organic baseline & width micro-variation (teacher pen feel)
                jitter_y = (((seed + idx * 19) % 7) - 3) * 0.85
                width_var = 0.94 + (((seed + idx * 13) % 11) * 0.012)

                glyph = _GLYPH_STROKES.get(ch)
                if glyph is None and ch.upper() in _GLYPH_STROKES:
                    glyph = _GLYPH_STROKES[ch.upper()]

                if glyph is not None:
                    for stroke in glyph:
                        raw_pts: List[Tuple[float, float]] = []
                        for nx, ny in stroke:
                            # Subtle 6.5-degree natural forward slant
                            slant_dx = (0.5 - ny) * 0.11 * cell_w
                            px = cursor_x + nx * cell_w * width_var + slant_dx
                            py = cursor_y + ny * cell_h + jitter_y
                            raw_pts.append((px, py))
                        smooth_pts = _catmull_rom_spline(raw_pts, subdivisions=4)
                        if len(smooth_pts) >= 2:
                            all_strokes.append(smooth_pts)
                            for sx, sy in smooth_pts:
                                min_px = min(min_px, sx)
                                min_py = min(min_py, sy)
                                max_px = max(max_px, sx)
                                max_py = max(max_py, sy)
                    if ch == "√" and idx in radicand_spans and all_strokes:
                        # Anchor vinculum overbar to the top-right end of the √ stroke
                        peak_x, peak_y = all_strokes[-1][-1]
                        bar_y = min(float(peak_y), cursor_y + 0.04 * cell_h)
                        active_radicals.append((len(all_strokes), float(peak_x), bar_y, radicand_spans[idx]))
                    adv_ratio = _ADVANCE_RATIOS.get(ch, 0.96)
                    advance = cell_w * adv_ratio * width_var + max(2.0, cell_w * 0.08)
                else:
                    # Fallback box only if symbol truly unsupported
                    box_pts = [
                        (int(cursor_x + 4), int(cursor_y + cell_h * 0.25)),
                        (int(cursor_x + cell_w - 4), int(cursor_y + cell_h * 0.25)),
                        (int(cursor_x + cell_w - 4), int(cursor_y + cell_h * 0.85)),
                        (int(cursor_x + 4), int(cursor_y + cell_h * 0.85)),
                        (int(cursor_x + 4), int(cursor_y + cell_h * 0.25)),
                    ]
                    all_strokes.append(box_pts)
                    advance = cell_w * 1.05

                cursor_x += advance

            # Close any radical vinculum overbar whose radicand just finished
            for r_i in range(len(active_radicals) - 1, -1, -1):
                ins_idx, start_x, bar_y, end_char_idx = active_radicals[r_i]
                if idx + 1 >= end_char_idx:
                    end_x = max(start_x + cell_w * 0.4, cursor_x + 2.0)
                    mid_x = 0.5 * (start_x + end_x)
                    bar_pts = _catmull_rom_spline(
                        [(start_x, bar_y), (mid_x, bar_y - 1.0), (end_x, bar_y)],
                        subdivisions=4,
                    )
                    if len(bar_pts) >= 2:
                        all_strokes.insert(ins_idx, bar_pts)
                        for sx, sy in bar_pts:
                            min_px = min(min_px, sx)
                            min_py = min(min_py, sy)
                            max_px = max(max_px, sx)
                            max_py = max(max_py, sy)
                    active_radicals.pop(r_i)

        if max_px <= min_px:
            bbox = (scheduled.x, scheduled.y, scheduled.x + 60, scheduled.y + cell_h)
        else:
            bbox = (int(min_px), int(min_py), int(max_px), int(max_py))

        self._stroke_cache[key] = (all_strokes, bbox)
        return all_strokes, bbox

    @staticmethod
    def _stroke_lengths(strokes: List[List[Tuple[int, int]]]) -> Tuple[List[float], float]:
        lengths: List[float] = []
        total = 0.0
        for s in strokes:
            slen = 0.0
            for i in range(len(s) - 1):
                slen += math.hypot(s[i + 1][0] - s[i][0], s[i + 1][1] - s[i][1])
            lengths.append(slen)
            total += slen
        return lengths, max(total, 1.0)

    def render_annotation(
        self,
        canvas: np.ndarray,
        scheduled: ScheduledAnnotation,
        progress: float,
        show_pen_tip: bool = True,
    ) -> None:
        """Render a single annotation onto `canvas` at progress in [0.0, 1.0]."""
        progress = max(0.0, min(1.0, progress))
        if progress <= 0.0:
            return

        inst = scheduled.instruction
        color = _color_bgr(inst.color)

        if inst.action == "highlight":
            self._render_highlight(canvas, scheduled, progress, color)
            return

        if inst.action == "cross_out":
            self._render_cross_out(canvas, scheduled, progress, color)
            return

        if inst.type == "diagram":
            self._render_diagram(canvas, scheduled, progress, color)
            return

        strokes, tight_bbox = self._build_text_strokes(scheduled)
        if not strokes:
            return

        lengths, total_len = self._stroke_lengths(strokes)
        target_len = total_len * progress
        drawn_len = 0.0
        pen_tip: Optional[Tuple[int, int]] = None
        thickness = 3 if scheduled.font_scale >= 1.25 else 2

        for stroke, slen in zip(strokes, lengths):
            if drawn_len >= target_len:
                break
            if drawn_len + slen <= target_len:
                pts = np.array(stroke, dtype=np.int32).reshape((-1, 1, 2))
                cv2.polylines(canvas, [pts], False, color, thickness, lineType=cv2.LINE_AA)
                drawn_len += slen
                pen_tip = stroke[-1]
            else:
                rem = target_len - drawn_len
                partial_pts = [stroke[0]]
                for i in range(len(stroke) - 1):
                    seg_len = math.hypot(stroke[i + 1][0] - stroke[i][0], stroke[i + 1][1] - stroke[i][1])
                    if seg_len <= 0.0:
                        continue
                    if rem >= seg_len:
                        partial_pts.append(stroke[i + 1])
                        rem -= seg_len
                    else:
                        ratio = rem / seg_len
                        ix = int(round(stroke[i][0] + ratio * (stroke[i + 1][0] - stroke[i][0])))
                        iy = int(round(stroke[i][1] + ratio * (stroke[i + 1][1] - stroke[i][1])))
                        partial_pts.append((ix, iy))
                        pen_tip = (ix, iy)
                        break
                if len(partial_pts) >= 2:
                    pts = np.array(partial_pts, dtype=np.int32).reshape((-1, 1, 2))
                    cv2.polylines(canvas, [pts], False, color, thickness, lineType=cv2.LINE_AA)
                break

        if show_pen_tip and 0.0 < progress < 1.0 and pen_tip is not None:
            cv2.circle(canvas, pen_tip, 5, color, -1, lineType=cv2.LINE_AA)
            cv2.circle(canvas, pen_tip, 9, (190, 195, 205), 1, lineType=cv2.LINE_AA)

        # Clean visual emphasis when completed: underline formulas, box final red answers
        if progress >= 1.0:
            bx1, by1, bx2, by2 = tight_bbox
            if inst.type == "formula":
                cv2.line(canvas, (bx1 - 4, by2 + 8), (bx2 + 4, by2 + 8), color, 2, lineType=cv2.LINE_AA)
            elif inst.type == "correction" or (inst.color == "red" and inst.action == "draw" and "=" in inst.content):
                pad_x, pad_y = 14, 10
                cv2.rectangle(
                    canvas,
                    (max(0, bx1 - pad_x), max(0, by1 - pad_y)),
                    (min(canvas.shape[1] - 1, bx2 + pad_x), min(canvas.shape[0] - 1, by2 + pad_y)),
                    color,
                    3,
                    lineType=cv2.LINE_AA,
                )

    @staticmethod
    def _render_highlight(
        canvas: np.ndarray,
        scheduled: ScheduledAnnotation,
        progress: float,
        color: Tuple[int, int, int],
    ) -> None:
        """Render a smooth semi-transparent highlighter stroke across the exact target box."""
        x, y, w, h = scheduled.x, scheduled.y, scheduled.width, scheduled.height
        cur_w = max(4, int(round(w * progress)))
        pad_y = 3
        y1 = max(0, y - pad_y)
        y2 = min(canvas.shape[0], y + h + pad_y)
        x1 = max(0, x - 3)
        x2 = min(canvas.shape[1], x + cur_w + 3)
        if x2 <= x1 or y2 <= y1:
            return

        roi = canvas[y1:y2, x1:x2]
        overlay = np.full_like(roi, color, dtype=np.uint8)
        cv2.addWeighted(overlay, 0.36, roi, 0.64, 0, dst=roi)
        cv2.line(canvas, (x1, y2 - 2), (x2, y2 - 2), (0, 175, 225), 2, lineType=cv2.LINE_AA)

    @staticmethod
    def _render_cross_out(
        canvas: np.ndarray,
        scheduled: ScheduledAnnotation,
        progress: float,
        color: Tuple[int, int, int],
    ) -> None:
        """Render a progressive red strikethrough across a superseded annotation."""
        x, y, w, h = scheduled.x, scheduled.y, scheduled.width, scheduled.height
        cy = y + h // 2
        x_end = int(round(x + w * progress))
        cv2.line(canvas, (x - 6, cy + 4), (x_end + 6, cy - 4), color, 4, lineType=cv2.LINE_AA)

    @staticmethod
    def _render_diagram(
        canvas: np.ndarray,
        scheduled: ScheduledAnnotation,
        progress: float,
        color: Tuple[int, int, int],
    ) -> None:
        """Render simple schematic vector/arrow diagrams progressively."""
        x, y, w, h = scheduled.x, scheduled.y, scheduled.width, scheduled.height
        mid_y = y + h // 2
        end_x = int(round(x + min(w, 240) * progress))
        cv2.arrowedLine(canvas, (x, mid_y), (end_x, mid_y), color, 3, tipLength=0.12, line_type=cv2.LINE_AA)
