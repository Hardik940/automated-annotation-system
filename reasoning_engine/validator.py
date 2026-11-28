"""Stage 3: Python validation for AI-generated annotation plans."""

from __future__ import annotations

import logging
import re
from typing import Dict, List, Optional, Tuple

from sympy import sympify

from annotation.state_manager import AnnotationStateManager
from config import PEN_COLORS
from schemas import AnnotationInstruction, AnnotationLifecycle, AnnotationPlan, ImageAnalysisResult

logger = logging.getLogger("automated_annotation.validator")


def infer_lifecycle(inst: AnnotationInstruction) -> AnnotationLifecycle:
    """Determine explicit annotation lifecycle without relying on animation duration."""
    if inst.lifecycle is not None:
        return inst.lifecycle
    if inst.action == "remove" or inst.type == "removal":
        return "erase"
    if inst.action in ("update", "cross_out") or inst.type in ("correction", "cross_out"):
        return "correction"
    if inst.action == "highlight" or inst.type == "highlight":
        return "temporary"
    return "permanent"

_ARITH_EQ_RE = re.compile(r"([0-9+\-*/().\s]+)=([0-9+\-*/().\s]+)")


def normalize_latex_math(text: str) -> str:
    """Convert common LaTeX math commands into clean Unicode board notation."""
    s = text.strip()
    s = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"\1/\2", s)
    s = re.sub(r"\\text\{([^{}]*)\}", r"\1", s)
    s = s.replace("\\times", "×").replace("\\div", "÷").replace("\\cdot", "*")
    s = s.replace("\\rightarrow", "→").replace("\\Rightarrow", "⇒").replace("\\sqrt", "√")
    s = s.replace("^2", "²").replace("^3", "³")
    s = s.replace("{", "").replace("}", "").replace("\\", "")
    s = re.sub(r"\s+", " ", s).strip()
    return s


def check_arithmetic_equality(text: str) -> Optional[Tuple[bool, str]]:
    """Validate purely numeric equations like '10 + 2 * 5 = 20' using SymPy.

    Returns None if the text contains algebraic variables (e.g. '12t - 3t² = 0'),
    or (is_valid, message) for purely numeric equations.
    """
    cleaned = normalize_latex_math(text).replace("×", "*").replace("÷", "/").replace("²", "**2").replace("³", "**3")
    cleaned = re.sub(
        r"(?<![a-zA-Z])(m/s\*\*2|m/s\^?2|m/s|km/h|mol/L|Hz|Pa|kg|cm|mm|km|mol|s|m|g|N|J|W|V|A|°)\b",
        "",
        cleaned,
    )
    if "=" not in cleaned:
        return None

    parts = [p.strip() for p in cleaned.split("=")]
    # Ignore leading variable assignment like 'v = 10 + 2 * 5' -> check remaining numeric parts
    numeric_parts = [p for p in parts if p and not re.search(r"[a-zA-Z]", p)]
    if len(numeric_parts) < 2:
        return None

    try:
        vals = [float(sympify(p).evalf()) for p in numeric_parts]
        for v in vals[1:]:
            if abs(vals[0] - v) > 1e-4:
                return False, f"Arithmetic mismatch: {numeric_parts[0]} ({vals[0]}) != {numeric_parts[-1]} ({v})"
        return True, f"Verified: {numeric_parts[0]} = {numeric_parts[-1]}"
    except Exception:
        return None


class AnnotationPlanValidator:
    """Validates structure, timing, duplicates, anti-subtitle rules, state, and math."""

    def __init__(self, audio_duration: float) -> None:
        self.audio_duration = max(0.5, audio_duration)

    def validate(
        self,
        plan: AnnotationPlan,
        image_analysis: Optional[ImageAnalysisResult] = None,
    ) -> Tuple[AnnotationPlan, List[str]]:
        """Validate and normalize an AnnotationPlan. Returns (cleaned_plan, warnings)."""
        warnings: List[str] = []
        state_mgr = AnnotationStateManager()
        seen_ids: set[str] = set()
        seen_draws: Dict[tuple[str, str], float] = {}
        cleaned: List[AnnotationInstruction] = []

        sorted_anns = sorted(plan.annotations, key=lambda a: a.start_time)

        for idx, inst in enumerate(sorted_anns, start=1):
            # 1. Ensure unique ID
            ann_id = inst.id.strip() if inst.id else f"ann_{idx:03d}"
            while ann_id in seen_ids:
                ann_id = f"{ann_id}_{idx}"
            seen_ids.add(ann_id)
            inst.id = ann_id

            # 2. Assign explicit lifecycle & clamp timestamps within audio duration
            inst.lifecycle = infer_lifecycle(inst)
            inst.start_time = max(0.0, min(inst.start_time, self.audio_duration - 0.1))
            if inst.end_time is not None:
                inst.end_time = min(self.audio_duration, max(inst.end_time, inst.start_time + 0.2))

            # 3. Normalize color and LaTeX math notation
            if inst.content and inst.action in ("draw", "update"):
                inst.content = normalize_latex_math(inst.content)
            if inst.color.lower().strip() not in PEN_COLORS:
                warnings.append(f"{ann_id}: unknown color '{inst.color}', defaulting to 'black'")
                inst.color = "black"
            else:
                inst.color = inst.color.lower().strip()

            # 4. Anti-subtitle filter: block long conversational prose with no math/values
            if inst.type == "text" and inst.action == "draw":
                words = inst.content.split()
                has_math = any(ch.isdigit() or ch in "=+-×÷/" for ch in inst.content)
                if len(words) > 10 and not has_math:
                    warnings.append(
                        f"{ann_id}: dropped subtitle-like prose ({len(words)} words): '{inst.content[:40]}...'"
                    )
                    continue

            # 5. Duplicate annotation detection (allow re-highlighting if >= 4s apart)
            if inst.action == "draw":
                dedup_key = (inst.type, inst.content.strip().lower())
                if dedup_key in seen_draws and (inst.start_time - seen_draws[dedup_key]) < 5.0:
                    warnings.append(f"{ann_id}: dropped duplicate draw '{inst.content}'")
                    continue
                seen_draws[dedup_key] = inst.start_time
            elif inst.action == "highlight":
                h_target = (inst.target or inst.content).strip().lower()
                h_key = ("highlight", h_target)
                if h_key in seen_draws and (inst.start_time - seen_draws[h_key]) < 4.0:
                    warnings.append(f"{ann_id}: dropped duplicate highlight '{inst.content}'")
                    continue
                seen_draws[h_key] = inst.start_time

            # 6. Bounding-box validation against image dimensions if explicit position is given
            if inst.position is not None and image_analysis is not None:
                px, py = inst.position
                max_x = max(0, image_analysis.width - 1)
                max_y = max(0, image_analysis.height - 1)
                if px < 0 or py < 0 or px > max_x or py > max_y:
                    warnings.append(f"{ann_id}: clamped out-of-bounds position {inst.position}")
                    inst.position = [max(0, min(px, max_x)), max(0, min(py, max_y))]

            # 7. Arithmetic consistency check
            if inst.content and inst.action in ("draw", "update"):
                arith = check_arithmetic_equality(inst.content)
                if arith is not None:
                    ok, msg = arith
                    if not ok:
                        warnings.append(f"{ann_id}: {msg}")
                        inst.uncertain = True

            # 8. State & correction handling
            if inst.action == "update":
                tid = inst.target_annotation_id or inst.target
                if not tid or tid not in state_mgr.get_visible_ids():
                    # Incorrect answer was never displayed -> directly show corrected answer
                    inst.action = "draw"
                    inst.target_annotation_id = None

            synthesized = state_mgr.apply(inst)
            if synthesized is not None:
                seen_ids.add(synthesized.id)
                cleaned.append(synthesized)

            cleaned.append(inst)

        return AnnotationPlan(annotations=cleaned, metadata=plan.metadata), warnings
