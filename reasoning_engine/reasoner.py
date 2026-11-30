"""Stage 3: Google Gemini AI reasoning engine for selective whiteboard annotation."""

from __future__ import annotations

import json
import logging
import mimetypes
from pathlib import Path
from typing import List, Optional

from google import genai
from google.genai import types
from pydantic import BaseModel, Field

from config import (
    ANNOTATION_PLAN_OUTPUT_PATH,
    get_gemini_api_key,
    get_gemini_model,
    is_api_key_configured,
)
from schemas import (
    AnnotationAction,
    AnnotationInstruction,
    AnnotationLifecycle,
    AnnotationPlan,
    AnnotationType,
    ImageAnalysisResult,
    TranscriptResult,
)

logger = logging.getLogger("automated_annotation.reasoner")


class _GeminiAnnotationItem(BaseModel):
    id: str
    type: AnnotationType
    action: AnnotationAction
    lifecycle: Optional[AnnotationLifecycle] = None
    target: Optional[str] = None
    content: str = ""
    start_time: float
    end_time: Optional[float] = None
    color: str = "black"
    reason: str = ""
    depends_on: List[str] = Field(default_factory=list)
    target_annotation_id: Optional[str] = None
    uncertain: bool = False


class _GeminiAnnotationPlan(BaseModel):
    annotations: List[_GeminiAnnotationItem] = Field(default_factory=list)

_SYSTEM_PROMPT = """You are an expert educational whiteboard planner.
Your job is to convert a static question image + OCR layout + word-level teacher audio transcript into a selective, synchronized whiteboard annotation plan.

CRITICAL RULES:
1. SELECTIVE ANNOTATION, NOT SUBTITLES:
   - NEVER transcribe the teacher's full sentences onto the board.
   - ONLY annotate educationally meaningful items: given values, formulas, variable substitutions, step-by-step calculations, labels, diagrams, and final answers.
   - General theory or conversational filler must NOT be written on the board.
2. HIGHLIGHT EXISTING QUESTION VALUES & MCQ OPTIONS:
   - When the teacher refers to a value, formula, or equation already present in the question image, emit action="highlight", type="highlight", color="yellow", with `target` and `content` matching the OCR text/value, and set `end_time` ~2.5s after `start_time` so the temporary highlight disappears when no longer needed.
   - When the final answer matches an existing MCQ option in the image, emit action="highlight", type="highlight", color="yellow" targeting the complete option (label + answer text, e.g. `(B) 4`) instead of rewriting the option text.
   - Re-highlight if the teacher refers to that value again later.
3. FORMULA & CALCULATION PROGRESSION (DO NOT SKIP STEPS):
   - Emit EVERY distinct mathematical step the teacher speaks: given conditions (e.g. `t = 0`), formulas (`color="blue"`, `type="formula"`), intermediate differentiation/substitution steps (e.g. `v = 6(2t) - 3t²`, `color="black"`, `type="calculation"`), simplified expressions (`v = 12t - 3t²`), equation setups (`12t - 3t² = 0`), factored forms (`3t(4 - t) = 0`), each solved root (`t = 0 s`, `t - 4 = 0`, `t = 4 s`), and final answers (`color="red"`).
   - Write given values in `color="green"` (`type="label"`).
   - Write calculations in `color="black"` (`type="calculation"`).
   - Write final answers and corrections in `color="red"`.
4. SEPARATE QUESTION DATA FROM SPOKEN DATA:
   - Never silently replace a question value with a different spoken value. Preserve both contexts.
5. CORRECTION HANDLING:
   - If the teacher says "actually", "sorry", "I mean", or corrects a value that was ALREADY written earlier in your plan, use `action="update"`, `type="correction"`, `target_annotation_id="<earlier_id>"`, `color="red"`.
   - If the incorrect value was never written, directly emit the corrected annotation without inventing a cross-out.
6. TIMING, LIFECYCLE & SPOKEN NUMBERS:
   - Set `start_time` (and `spoken_start_time`) to the exact timestamp (in seconds) when the teacher begins speaking that concept/value.
   - Convert ALL spoken numerical values (e.g., "five" -> "5", "twenty" -> "20", "two point five" -> "2.5", "minus four" -> "-4") into digits with units on the board; never omit spoken values.
   - Set `lifecycle="permanent"` for formulas, given values, calculations, labels, diagrams, and final answers so they remain on the board; set `lifecycle="temporary"` ONLY for highlights.
   - ALWAYS write math in clean plain Unicode notation (e.g. `v = ds/dt`, `3t²`, `t = 4 s`, `v = u + at`), NEVER raw LaTeX commands like `\frac`, `\text`, or `^`.
7. UNCLEAR AUDIO:
   - Only infer when evidence from question + surrounding words is strong; set `uncertain=true` if uncertain.
"""


class ReasoningError(RuntimeError):
    """Raised when Gemini reasoning is not configured or fails."""


class AnnotationReasoner:
    """Generates a structured AnnotationPlan in a single Gemini API call."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
    ) -> None:
        self.api_key = api_key if api_key is not None else get_gemini_api_key()
        self.model = model or get_gemini_model()

    def generate_plan(
        self,
        image_analysis: ImageAnalysisResult,
        transcript: TranscriptResult,
        output_path: str | Path = ANNOTATION_PLAN_OUTPUT_PATH,
    ) -> AnnotationPlan:
        """Call Gemini once with image + OCR + word-level transcript to produce AnnotationPlan."""
        if not is_api_key_configured(self.api_key):
            raise ReasoningError(
                "GEMINI_API_KEY is missing or still set to placeholder in .env. "
                "Please add a valid Gemini API key to .env."
            )

        img_path = Path(image_analysis.image_path)
        img_bytes, mime_type = self._prepare_image_bytes(img_path)
        prompt_payload = self._build_user_prompt(image_analysis, transcript)

        logger.info(
            "Calling Gemini (%s) | image=%d bytes | prompt=%d chars | %d OCR elements | %d words",
            self.model,
            len(img_bytes),
            len(prompt_payload),
            len(image_analysis.elements),
            len(transcript.transcription),
        )

        try:
            import time

            t_api_start = time.perf_counter()

            client = genai.Client(
                api_key=self.api_key,
                http_options=types.HttpOptions(timeout=45000),
            )
            fallback_models = [self.model] + [
                m
                for m in ("gemini-3.5-flash", "gemini-3.5-flash-lite", "gemini-3.1-flash-lite", "gemini-3.8-flash")
                if m != self.model
            ]
            last_exc: Optional[Exception] = None
            response = None
            used_model = self.model
            for candidate_model in fallback_models:
                for attempt in range(2):
                    try:
                        if candidate_model != self.model:
                            logger.info("Trying fallback Gemini model: %s", candidate_model)
                        response = client.models.generate_content(
                            model=candidate_model,
                            contents=[
                                types.Part.from_bytes(data=img_bytes, mime_type=mime_type),
                                prompt_payload,
                            ],
                            config=types.GenerateContentConfig(
                                system_instruction=_SYSTEM_PROMPT,
                                temperature=0.2,
                                response_mime_type="application/json",
                                response_schema=_GeminiAnnotationPlan,
                            ),
                        )
                        used_model = candidate_model
                        break
                    except Exception as exc:
                        last_exc = exc
                        msg = str(exc).lower()
                        if any(k in msg for k in ("503", "504", "429", "404", "unavailable", "timed out", "timeout", "not_found")):
                            if attempt == 0 and "404" not in msg and "not_found" not in msg:
                                logger.warning("Gemini transient error on %s (%s); retrying in 2s...", candidate_model, str(exc)[:80])
                                time.sleep(2)
                                continue
                            logger.warning("Model %s unavailable (%s); switching to next fallback.", candidate_model, str(exc)[:80])
                            break
                        raise
                if response is not None:
                    break
            if response is None:
                raise last_exc or RuntimeError("Empty Gemini response")
            api_elapsed = time.perf_counter() - t_api_start
            raw_text = (response.text or "").strip()
            if raw_text.startswith("```"):
                raw_text = raw_text.strip("`")
                if raw_text.lower().startswith("json"):
                    raw_text = raw_text[4:].strip()
            gemini_plan = _GeminiAnnotationPlan(**json.loads(raw_text))
            plan = AnnotationPlan(
                annotations=[
                    AnnotationInstruction(**item.model_dump())
                    for item in gemini_plan.annotations
                ],
                metadata={"model": used_model, "api_seconds": round(api_elapsed, 3)},
            )
            logger.info("Gemini (%s) responded in %.2fs (%d chars)", used_model, api_elapsed, len(raw_text))
        except Exception as exc:
            raise ReasoningError(f"Gemini reasoning failed: {exc}") from exc

        for ann in plan.annotations:
            if ann.spoken_start_time is None:
                ann.spoken_start_time = ann.start_time

        out_path = Path(output_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(plan.model_dump_json(indent=2), encoding="utf-8")
        logger.info("Gemini generated %d raw annotations -> %s", len(plan.annotations), out_path)
        return plan

    @staticmethod
    def _prepare_image_bytes(img_path: Path, max_width: int = 1280) -> tuple[bytes, str]:
        """Downscale oversized images in memory to reduce upload/vision latency."""
        import io
        from PIL import Image

        raw_bytes = img_path.read_bytes()
        try:
            with Image.open(io.BytesIO(raw_bytes)) as im:
                if im.width <= max_width and len(raw_bytes) <= 250_000:
                    mime_type, _ = mimetypes.guess_type(str(img_path))
                    return raw_bytes, mime_type or "image/png"
                if im.width > max_width:
                    new_h = max(1, int(round(im.height * (max_width / im.width))))
                    im = im.resize((max_width, new_h), Image.Resampling.LANCZOS)
                if im.mode in ("RGBA", "P"):
                    im = im.convert("RGB")
                buf = io.BytesIO()
                im.save(buf, format="JPEG", quality=85, optimize=True)
                return buf.getvalue(), "image/jpeg"
        except Exception:
            mime_type, _ = mimetypes.guess_type(str(img_path))
            return raw_bytes, mime_type or "image/png"

    @staticmethod
    def _build_user_prompt(
        image_analysis: ImageAnalysisResult,
        transcript: TranscriptResult,
    ) -> str:
        ocr_elements = [
            {
                "id": e.id,
                "text": e.text,
                "type": e.element_type,
                "bbox": [e.bbox.x, e.bbox.y, e.bbox.width, e.bbox.height],
                **({"val": e.numeric_value} if e.numeric_value is not None else {}),
                **({"unit": e.unit} if e.unit else {}),
            }
            for e in image_analysis.elements
        ]
        diagrams = [
            {"id": d.id, "bbox": [d.bbox.x, d.bbox.y, d.bbox.width, d.bbox.height]}
            for d in image_analysis.diagrams
        ]
        # Compact [word, start, end] tuples avoid repeating JSON keys 275+ times
        words = [
            [w.punctuated_word or w.word, w.start, w.end]
            for w in transcript.transcription
        ]
        # Detect spoken number phrases (words or digits) with timestamps
        from annotation.matcher import extract_numbers

        spoken_nums = []
        t_words = transcript.transcription
        idx = 0
        while idx < len(t_words):
            # Check up to 3-word window for compound numbers like "twenty five" or "two point five"
            matched_span = None
            for span_len in (3, 2, 1):
                if idx + span_len > len(t_words):
                    continue
                phrase = " ".join((t_words[k].punctuated_word or t_words[k].word) for k in range(idx, idx + span_len))
                nums = extract_numbers(phrase)
                if nums and (span_len == 1 or len(nums) == 1):
                    matched_span = (phrase, nums[0], t_words[idx].start, span_len)
                    break
            if matched_span:
                spoken_nums.append([matched_span[0], matched_span[1], matched_span[2]])
                idx += matched_span[3]
            else:
                idx += 1

        return json.dumps(
            {
                "task": "Generate selective, synchronized whiteboard annotations.",
                "image_size": [image_analysis.width, image_analysis.height],
                "ocr_elements": ocr_elements,
                "diagrams": diagrams,
                "audio_duration": round(transcript.duration, 2),
                "word_format": "[word, start_sec, end_sec]",
                "words": words,
                "spoken_numbers": spoken_nums,
            },
            separators=(",", ":"),
        )
