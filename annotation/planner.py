"""Maps validated annotation plans onto a 1920x1080 whiteboard layout and timeline."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from annotation.matcher import find_matching_mcq_option, match_highlight_target, normalize_spoken_numbers
from config import VIDEO_HEIGHT, VIDEO_WIDTH, get_annotation_lead_time
from reasoning_engine.validator import infer_lifecycle
from schemas import (
    AnnotationInstruction,
    AnnotationPlan,
    ImageAnalysisResult,
    TranscriptResult,
    WordTimestamp,
)

logger = logging.getLogger("automated_annotation.planner")


@dataclass
class CanvasPlacement:
    """Placement of the original question image on the 1920x1080 whiteboard."""

    img_x: int
    img_y: int
    img_w: int
    img_h: int
    scale_x: float
    scale_y: float
    work_x: int
    work_y: int
    work_w: int
    work_h: int


@dataclass
class ScheduledAnnotation:
    """A concrete annotation instruction with resolved 1920x1080 coordinates and draw timing."""

    instruction: AnnotationInstruction
    x: int
    y: int
    width: int
    height: int
    draw_start: float
    draw_end: float
    visible_until: Optional[float] = None
    target_box: Optional[Tuple[int, int, int, int]] = None
    font_scale: float = 1.35


class AnnotationPlanner:
    """Computes collision-free whiteboard layout and lead-time-adjusted schedule."""

    def __init__(
        self,
        canvas_width: int = VIDEO_WIDTH,
        canvas_height: int = VIDEO_HEIGHT,
        lead_time: Optional[float] = None,
    ) -> None:
        self.canvas_width = canvas_width
        self.canvas_height = canvas_height
        self.lead_time = get_annotation_lead_time() if lead_time is None else lead_time

    def compute_canvas_placement(self, image_analysis: ImageAnalysisResult) -> CanvasPlacement:
        """Place the question image in the upper board region, reserving spacious working area."""
        orig_w = image_analysis.width
        orig_h = image_analysis.height

        margin_x = 64
        margin_top = 28
        max_q_w = self.canvas_width - 2 * margin_x
        max_q_h = int(self.canvas_height * 0.34)

        scale = min(max_q_w / orig_w, max_q_h / orig_h)
        disp_w = max(1, int(round(orig_w * scale)))
        disp_h = max(1, int(round(orig_h * scale)))

        img_x = (self.canvas_width - disp_w) // 2
        img_y = margin_top

        work_x = 110
        work_y = img_y + disp_h + 52
        work_w = self.canvas_width - 2 * work_x
        work_h = self.canvas_height - work_y - 44

        return CanvasPlacement(
            img_x=img_x,
            img_y=img_y,
            img_w=disp_w,
            img_h=disp_h,
            scale_x=disp_w / orig_w,
            scale_y=disp_h / orig_h,
            work_x=work_x,
            work_y=work_y,
            work_w=work_w,
            work_h=work_h,
        )

    @staticmethod
    def _map_box_to_canvas(
        box: Tuple[int, int, int, int],
        placement: CanvasPlacement,
    ) -> Tuple[int, int, int, int]:
        bx, by, bw, bh = box
        x = placement.img_x + int(round(bx * placement.scale_x))
        y = placement.img_y + int(round(by * placement.scale_y))
        w = max(12, int(round(bw * placement.scale_x)))
        h = max(12, int(round(bh * placement.scale_y)))
        return x, y, w, h

    def _find_matching_ocr_box(
        self,
        inst: AnnotationInstruction,
        image_analysis: ImageAnalysisResult,
        placement: CanvasPlacement,
    ) -> Optional[Tuple[int, int, int, int]]:
        """Match an annotation target/content to its exact OCR sub-bounding-box."""
        matched = match_highlight_target(
            query_content=inst.content,
            query_target=inst.target,
            elements=image_analysis.elements,
        )
        if matched is None:
            return None
        return self._map_box_to_canvas(matched, placement)

    @staticmethod
    def _estimate_draw_duration(inst: AnnotationInstruction) -> float:
        """Compute natural writing duration based on annotation type, spaces, and length."""
        if inst.action == "highlight":
            return 0.45
        if inst.action == "cross_out":
            return 0.35
        if inst.action == "remove":
            return 0.1
        n_chars = max(1, len(inst.content))
        n_words = max(1, len(inst.content.split()))
        base = 0.38 if inst.type == "formula" else 0.28
        per_char = 0.068 if inst.type == "formula" else 0.055
        word_pauses = max(0, n_words - 1) * 0.08
        return min(3.6, max(0.65, base + n_chars * per_char + word_pauses))

    @staticmethod
    def _align_to_spoken_words(
        inst: AnnotationInstruction,
        words: List[WordTimestamp],
        fallback_start: float,
    ) -> Tuple[float, Optional[float]]:
        """Align annotation start and end to the exact spoken word timestamps.

        Never returns a start timestamp earlier than the matched spoken word's start.
        """
        if not words or inst.action in ("cross_out", "remove"):
            return fallback_start, None

        # Extract meaningful alphanumeric/numeric tokens from annotation content
        import re

        pre_norm = inst.content.lower().replace("²", " 2 ").replace("³", " 3 ")
        norm_content = normalize_spoken_numbers(pre_norm)
        content_tokens = re.findall(r"[a-z]+|\d+(?:\.\d+)?", norm_content)
        # Prefer numeric or variable tokens near fallback_start
        anchor_tokens = [t for t in content_tokens if t not in ("ans", "given", "option")]
        if not anchor_tokens:
            return fallback_start, None

        window_words = [
            w for w in words
            if (fallback_start - 1.0) <= w.start <= (fallback_start + 8.0)
        ]
        if not window_words:
            return fallback_start, None

        # Find the first word in the window matching the first significant content token
        # (prefer numeric tokens first if present, e.g. '12' in 'v = 12t - 3t²')
        first_num = next((t for t in anchor_tokens if t[0].isdigit()), None)
        search_targets = [anchor_tokens[0]]
        if first_num and first_num != anchor_tokens[0]:
            search_targets.append(first_num)

        matched_start: Optional[float] = None
        matched_idx: Optional[int] = None
        for target_tok in search_targets:
            for idx, w in enumerate(window_words):
                w_norm = normalize_spoken_numbers(w.word.lower())
                w_toks = re.findall(r"[a-z]+|\d+(?:\.\d+)?", w_norm)
                if target_tok in w_toks:
                    # Only accept if it's >= fallback_start - 0.15 or if fallback_start was filler ('is a')
                    if w.start >= fallback_start - 0.15:
                        matched_start = w.start
                        matched_idx = idx
                        break
            if matched_start is not None:
                break

        if matched_start is None or matched_idx is None:
            return fallback_start, None

        # Find end of spoken phrase by scanning forward for remaining content tokens
        last_end = window_words[matched_idx].end
        remaining = set(anchor_tokens)
        for w in window_words[matched_idx : min(len(window_words), matched_idx + 18)]:
            w_norm = normalize_spoken_numbers(w.word.lower())
            w_toks = set(re.findall(r"[a-z]+|\d+(?:\.\d+)?", w_norm))
            if "square" in w_toks or "squared" in w_toks:
                w_toks.add("2")
            if "cube" in w_toks or "cubed" in w_toks:
                w_toks.add("3")
            if w_toks & remaining:
                last_end = max(last_end, w.end)

        return matched_start, last_end

    def schedule(
        self,
        plan: AnnotationPlan,
        image_analysis: ImageAnalysisResult,
        audio_duration: float,
        transcript: Optional[TranscriptResult] = None,
    ) -> Tuple[CanvasPlacement, List[ScheduledAnnotation]]:
        """Build a collision-free, lead-time-adjusted schedule on the 1920x1080 canvas."""
        placement = self.compute_canvas_placement(image_analysis)
        scheduled: List[ScheduledAnnotation] = []
        placed_boxes: Dict[str, Tuple[int, int, int, int]] = {}

        # Structured two-column teaching layout:
        # Left column: Given values (green) & Formulas (blue)
        # Right column: Substitutions, Calculations, Corrections & Final Answer (black/red)
        left_x = placement.work_x
        left_y = placement.work_y
        left_max_w = int(placement.work_w * 0.44)

        right_x = placement.work_x + int(placement.work_w * 0.50)
        right_y = placement.work_y
        right_max_w = placement.work_w - int(placement.work_w * 0.50)

        last_draw_end = 0.0
        sorted_anns = sorted(plan.annotations, key=lambda a: a.start_time)

        words = transcript.transcription if transcript is not None else []

        for inst in sorted_anns:
            spoken_start = inst.spoken_start_time if inst.spoken_start_time is not None else inst.start_time
            aligned_start, aligned_end = self._align_to_spoken_words(inst, words, spoken_start)
            inst.spoken_start_time = aligned_start
            # Exact word-level anchor: never appear before the spoken word starts (no negative lead, no arbitrary fixed delay)
            draw_start = max(0.0, aligned_start)
            if inst.action in ("draw", "update") and draw_start < last_draw_end + 0.05:
                draw_start = min(max(0.0, audio_duration - 0.6), last_draw_end + 0.05)

            if aligned_end is not None and aligned_end > draw_start + 0.45 and inst.action in ("draw", "update"):
                # Reveal strokes progressively across the teacher's actual spoken phrase interval
                duration = min(5.5, max(0.55, aligned_end - draw_start))
            else:
                duration = self._estimate_draw_duration(inst)
            draw_end = min(audio_duration, draw_start + duration)
            if draw_end <= draw_start:
                draw_end = draw_start + 0.25

            if inst.action == "highlight":
                target_box = self._find_matching_ocr_box(inst, image_analysis, placement)
                if target_box is None and inst.position and inst.width and inst.height:
                    target_box = self._map_box_to_canvas(
                        (inst.position[0], inst.position[1], inst.width, inst.height),
                        placement,
                    )
                if target_box is None:
                    # Never highlight a wrong or random location when confidence is low
                    logger.info("Skipping uncertain highlight '%s' (no reliable OCR match).", inst.id)
                    continue

                min_vis_until = min(audio_duration, draw_start + 2.0)
                vis_until = inst.end_time if inst.end_time and inst.end_time > draw_end else draw_end + 2.4
                vis_until = min(audio_duration, max(vis_until, min_vis_until))
                scheduled.append(
                    ScheduledAnnotation(
                        instruction=inst,
                        x=target_box[0],
                        y=target_box[1],
                        width=target_box[2],
                        height=target_box[3],
                        draw_start=draw_start,
                        draw_end=draw_end,
                        visible_until=vis_until,
                        target_box=target_box,
                    )
                )
                placed_boxes[inst.id] = target_box
                continue

            if inst.action == "cross_out":
                tid = inst.target_annotation_id or inst.target
                tbox = placed_boxes.get(tid or "")
                if tbox is None:
                    logger.info("Skipping cross_out '%s': target '%s' not placed.", inst.id, tid)
                    continue
                scheduled.append(
                    ScheduledAnnotation(
                        instruction=inst,
                        x=tbox[0],
                        y=tbox[1],
                        width=tbox[2],
                        height=tbox[3],
                        draw_start=draw_start,
                        draw_end=draw_end,
                        target_box=tbox,
                    )
                )
                continue

            if inst.action == "remove":
                tid = inst.target_annotation_id or inst.target
                for prev in scheduled:
                    if prev.instruction.id == tid:
                        prev.visible_until = draw_start
                continue

            # Route to Left (Given / Formula) or Right (Calculation / Answer)
            is_left_col = inst.type in ("label", "formula") or inst.color in ("green", "blue")
            if inst.color == "red" or inst.type in ("calculation", "correction"):
                is_left_col = False

            if is_left_col:
                col_x = left_x
                col_max_w = left_max_w
                cur_y = left_y
            else:
                col_x = right_x
                col_max_w = right_max_w
                cur_y = right_y

            # Choose readable, balanced scale based on annotation role and length
            if inst.color == "red" or inst.type == "correction":
                font_scale = 1.55
            elif inst.type == "formula":
                font_scale = 1.48
            else:
                font_scale = 1.35

            # Shrink scale slightly only if content is very long for the column
            est_char_w = 27.0 * font_scale
            if len(inst.content) * est_char_w > col_max_w:
                font_scale = max(1.05, col_max_w / (max(len(inst.content), 1) * 28.0))

            est_w = min(col_max_w, max(180, int(len(inst.content) * 26 * font_scale) + 32))
            est_h = int(46 * font_scale) if inst.type != "diagram" else 140
            row_step = est_h + (36 if inst.type in ("formula", "correction") or inst.color == "red" else 28)

            # Prevent overflowing bottom of board
            if cur_y + est_h > placement.work_y + placement.work_h:
                if is_left_col and right_y + est_h <= placement.work_y + placement.work_h:
                    col_x = right_x
                    cur_y = right_y
                    right_y += row_step
                else:
                    cur_y = max(placement.work_y, placement.work_y + placement.work_h - est_h)
            else:
                if is_left_col:
                    left_y += row_step
                else:
                    right_y += row_step

            last_draw_end = draw_end
            box = (col_x, cur_y, est_w, est_h)
            placed_boxes[inst.id] = box
            lifecycle = infer_lifecycle(inst)
            # Permanent & correction annotations stay on the board until an explicit erase/remove
            vis_until = None if lifecycle in ("permanent", "correction") else inst.end_time
            scheduled.append(
                ScheduledAnnotation(
                    instruction=inst,
                    x=col_x,
                    y=cur_y,
                    width=est_w,
                    height=est_h,
                    draw_start=draw_start,
                    draw_end=draw_end,
                    visible_until=vis_until,
                    font_scale=font_scale,
                )
            )

        # Auto-highlight matching MCQ option if a final answer matches an option in the image
        # and no highlight was already scheduled for that option box.
        existing_hl_boxes = {
            s.target_box for s in scheduled if s.instruction.action == "highlight" and s.target_box is not None
        }
        final_candidates = [
            s for s in scheduled
            if s.instruction.action in ("draw", "update")
            and (s.instruction.color == "red" or s.instruction.type == "correction")
        ]
        if final_candidates:
            final_sched = final_candidates[-1]
            mcq_elem = find_matching_mcq_option(final_sched.instruction.content, image_analysis.elements)
            if mcq_elem is not None:
                opt_box = self._map_box_to_canvas(
                    (mcq_elem.bbox.x, mcq_elem.bbox.y, mcq_elem.bbox.width, mcq_elem.bbox.height),
                    placement,
                )
                if opt_box not in existing_hl_boxes:
                    hl_start = min(max(0.0, audio_duration - 0.5), final_sched.draw_start)
                    hl_end = min(audio_duration, hl_start + 0.45)
                    hl_vis = min(audio_duration, max(hl_end + 2.0, hl_start + 2.5))
                    hl_inst = AnnotationInstruction(
                        id=f"{final_sched.instruction.id}_mcq_hl",
                        type="highlight",
                        action="highlight",
                        lifecycle="temporary",
                        target=mcq_elem.text,
                        content=mcq_elem.text,
                        start_time=hl_start,
                        end_time=hl_vis,
                        color="yellow",
                        reason=f"Auto-highlight matching MCQ option '{mcq_elem.text}'",
                    )
                    scheduled.append(
                        ScheduledAnnotation(
                            instruction=hl_inst,
                            x=opt_box[0],
                            y=opt_box[1],
                            width=opt_box[2],
                            height=opt_box[3],
                            draw_start=hl_start,
                            draw_end=hl_end,
                            visible_until=hl_vis,
                            target_box=opt_box,
                        )
                    )

        logger.info("Scheduled %d annotations on 1920x1080 canvas", len(scheduled))
        return placement, scheduled
