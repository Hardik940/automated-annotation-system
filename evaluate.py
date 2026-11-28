"""Repeatable multi-subject evaluation framework for the Automated Annotation System.

Tests the existing 5-stage pipeline on multiple independent image + audio pairs
without hardcoding PW sample expectations. Clearly separates genuine educational
inputs ('real') from synthetic edge-case inputs ('synthetic').
"""

from __future__ import annotations

import argparse
import json
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

from PIL import Image

from annotation.planner import AnnotationPlanner
from config import OUTPUT_DIR, VIDEO_HEIGHT, VIDEO_WIDTH
from image_analyzer.image_parser import analyze_image, validate_inputs
from main import run_pipeline
from reasoning_engine.validator import AnnotationPlanValidator
from schemas import AnnotationPlan, TranscriptResult, WordTimestamp
from video_generator.renderer import VideoRenderer

Verdict = Literal["PASS", "FAIL", "NEEDS MANUAL REVIEW"]
SourceType = Literal["real", "synthetic"]


@dataclass
class EvaluationCase:
    """Definition of a single evaluation input pair."""

    case_id: str
    subject: str
    description: str
    image_path: str
    audio_path: str
    source_type: SourceType = "real"
    override_transcript: Optional[TranscriptResult] = None
    override_plan: Optional[AnnotationPlan] = None


@dataclass
class CaseCheckResults:
    no_crash_resolution_aspect: bool = False
    audio_duration_preserved: bool = False
    valid_annotation_timestamps: bool = False
    coordinates_within_bounds: bool = False
    no_invalid_or_duplicate_annotations: bool = False
    no_subtitle_dump: bool = False
    no_fabricated_values: bool = False
    valid_mp4_output: bool = False


@dataclass
class CaseEvaluationResult:
    case_id: str
    subject: str
    description: str
    source_type: SourceType
    image_path: str
    audio_path: str
    verdict: Verdict
    image_dimensions: Optional[List[int]] = None
    audio_duration: float = 0.0
    ocr_summary: Dict[str, Any] = field(default_factory=dict)
    transcription_summary: Dict[str, Any] = field(default_factory=dict)
    annotation_plan_summary: Dict[str, Any] = field(default_factory=dict)
    validation_warnings: List[str] = field(default_factory=list)
    scheduled_annotations: List[Dict[str, Any]] = field(default_factory=list)
    video_status: str = "not_run"
    video_properties: Dict[str, Any] = field(default_factory=dict)
    checks: Dict[str, bool] = field(default_factory=dict)
    review_reasons: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)
    elapsed_seconds: float = 0.0


def discover_real_cases(input_dir: Path = Path("input")) -> List[EvaluationCase]:
    """Discover genuine independent image+audio pairs present in input/."""
    cases: List[EvaluationCase] = []

    pw_img = input_dir / "pw_question.png"
    pw_aud = input_dir / "pw_teacher_audio.wav"
    if pw_img.exists() and pw_aud.exists():
        cases.append(
            EvaluationCase(
                case_id="real_pw_kinematics",
                subject="Physics (Kinematics)",
                description="PW Kinematics differentiation problem (baseline real sample)",
                image_path=str(pw_img),
                audio_path=str(pw_aud),
                source_type="real",
            )
        )

    # Independent user-uploaded pair 1 (23:13)
    u1_img = next(input_dir.glob("user_Screenshot*11.10.43*.png"), None)
    u1_aud = input_dir / "user_ytshortsol.mp3"
    if u1_img and u1_aud.exists():
        cases.append(
            EvaluationCase(
                case_id="real_user_case_1",
                subject="Independent User Sample 1",
                description="Independent user screenshot + MP3 narration (ytshortsol)",
                image_path=str(u1_img),
                audio_path=str(u1_aud),
                source_type="real",
            )
        )

    # Independent user-uploaded pair 2 (23:48)
    u2_img = next(input_dir.glob("user_Screenshot*10.08.49*.png"), None)
    u2_aud = input_dir / "user_7410-ca54-4774-ae74-230414f86f73.mp3"
    if u2_img and u2_aud.exists():
        cases.append(
            EvaluationCase(
                case_id="real_user_case_2",
                subject="Independent User Sample 2",
                description="Independent user screenshot + MP3 narration (7410-ca54)",
                image_path=str(u2_img),
                audio_path=str(u2_aud),
                source_type="real",
            )
        )

    return cases


def build_synthetic_edge_cases(work_dir: Path) -> List[EvaluationCase]:
    """Create clearly labelled synthetic edge-case inputs (never presented as real-world validation)."""
    import math
    import struct
    import wave

    synth_dir = work_dir / "_synthetic_inputs"
    synth_dir.mkdir(parents=True, exist_ok=True)

    def _make_wav(path: Path, seconds: float = 3.0) -> None:
        sr = 16000
        n = int(sr * seconds)
        with wave.open(str(path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            frames = bytearray()
            for i in range(n):
                val = int(1200 * math.sin(2 * math.pi * 440.0 * i / sr))
                frames.extend(struct.pack("<h", val))
            wf.writeframes(bytes(frames))

    cases: List[EvaluationCase] = []

    # 1. Synthetic blank image (empty OCR) + empty annotation plan
    blank_img = synth_dir / "synthetic_blank_portrait.png"
    Image.new("RGB", (720, 1280), color=(255, 255, 255)).save(blank_img)
    blank_aud = synth_dir / "synthetic_blank.wav"
    _make_wav(blank_aud, seconds=3.0)
    cases.append(
        EvaluationCase(
            case_id="synthetic_empty_ocr_empty_plan_portrait",
            subject="Synthetic Edge Case (Empty OCR & Empty Plan)",
            description="[SYNTHETIC] Portrait 720x1280 blank image with empty OCR and empty annotation plan",
            image_path=str(blank_img),
            audio_path=str(blank_aud),
            source_type="synthetic",
            override_transcript=TranscriptResult(
                audio_path=str(blank_aud),
                duration=3.0,
                full_transcript="Okay let us look at this problem.",
                transcription=[WordTimestamp(word="problem", start=1.5, end=2.2)],
            ),
            override_plan=AnnotationPlan(annotations=[]),
        )
    )

    # 2. Synthetic Chemistry reaction + wide aspect ratio (2400x600)
    chem_img = synth_dir / "synthetic_chemistry_wide.png"
    Image.new("RGB", (2400, 600), color=(248, 250, 252)).save(chem_img)
    chem_aud = synth_dir / "synthetic_chemistry.wav"
    _make_wav(chem_aud, seconds=6.0)
    from schemas import AnnotationInstruction

    cases.append(
        EvaluationCase(
            case_id="synthetic_chemistry_wide_aspect",
            subject="Synthetic Chemistry (2400x600)",
            description="[SYNTHETIC] Wide 2400x600 canvas with balanced chemical equation & subscripts",
            image_path=str(chem_img),
            audio_path=str(chem_aud),
            source_type="synthetic",
            override_transcript=TranscriptResult(
                audio_path=str(chem_aud),
                duration=6.0,
                full_transcript="Two H two plus O two gives two H two O releasing 100 J.",
                transcription=[
                    WordTimestamp(word="two", start=1.0, end=1.3),
                    WordTimestamp(word="h", start=1.3, end=1.5),
                    WordTimestamp(word="2", start=1.5, end=1.8),
                    WordTimestamp(word="o", start=4.0, end=4.4),
                    WordTimestamp(word="100", start=4.8, end=5.2),
                ],
            ),
            override_plan=AnnotationPlan(
                annotations=[
                    AnnotationInstruction(
                        id="chem_eq",
                        type="formula",
                        action="draw",
                        content="2H₂ + O₂ → 2H₂O",
                        start_time=1.0,
                        color="blue",
                    ),
                    AnnotationInstruction(
                        id="chem_energy",
                        type="calculation",
                        action="draw",
                        content="ΔH = -100 J",
                        start_time=4.8,
                        color="red",
                    ),
                ]
            ),
        )
    )

    return cases


def evaluate_case(case: EvaluationCase, out_root: Path) -> CaseEvaluationResult:
    """Run the existing pipeline on one EvaluationCase and perform all automated checks."""
    case_dir = out_root / case.case_id
    case_dir.mkdir(parents=True, exist_ok=True)
    out_video = case_dir / "output.mp4"
    out_transcript = case_dir / "transcript.json"
    out_plan = case_dir / "annotation_plan.json"

    res = CaseEvaluationResult(
        case_id=case.case_id,
        subject=case.subject,
        description=case.description,
        source_type=case.source_type,
        image_path=case.image_path,
        audio_path=case.audio_path,
        verdict="FAIL",
    )

    t0 = time.perf_counter()
    checks = CaseCheckResults()

    try:
        dims, audio_duration = validate_inputs(case.image_path, case.audio_path)
        res.image_dimensions = [dims[0], dims[1]]
        res.audio_duration = round(audio_duration, 3)

        image_analysis = analyze_image(case.image_path)
        res.ocr_summary = {
            "element_count": len(image_analysis.elements),
            "number_count": len(image_analysis.numbers),
            "formula_count": len(image_analysis.formulas),
            "diagram_count": len(image_analysis.diagrams),
            "full_text_preview": image_analysis.full_text[:300],
        }

        pipe_res = run_pipeline(
            image_path=case.image_path,
            audio_path=case.audio_path,
            output_video_path=out_video,
            transcript_path=out_transcript,
            plan_path=out_plan,
            override_transcript=case.override_transcript,
            override_plan=case.override_plan,
        )
        checks.no_crash_resolution_aspect = True

        transcript = TranscriptResult(**json.loads(out_transcript.read_text(encoding="utf-8")))
        plan = AnnotationPlan(**json.loads(out_plan.read_text(encoding="utf-8")))

        res.transcription_summary = {
            "word_count": len(transcript.transcription),
            "language": transcript.language,
            "model": transcript.model,
            "full_transcript_preview": transcript.full_transcript[:300],
        }
        res.annotation_plan_summary = {
            "count": len(plan.annotations),
            "types": sorted({a.type for a in plan.annotations}),
            "model": plan.metadata.get("model", "override"),
        }

        # Re-run validator & planner inspection cleanly (read-only) to gather warnings & coordinates
        _, val_warnings = AnnotationPlanValidator(audio_duration=audio_duration).validate(
            plan, image_analysis=image_analysis
        )
        res.validation_warnings = val_warnings

        _, scheduled = AnnotationPlanner().schedule(
            plan, image_analysis, audio_duration, transcript=transcript
        )
        res.scheduled_annotations = [
            {
                "id": s.instruction.id,
                "action": s.instruction.action,
                "type": s.instruction.type,
                "content": s.instruction.content,
                "bbox": [s.x, s.y, s.width, s.height],
                "draw_start": round(s.draw_start, 3),
                "draw_end": round(s.draw_end, 3),
                "visible_until": round(s.visible_until, 3) if s.visible_until is not None else None,
            }
            for s in scheduled
        ]

        # Video verification
        ver = VideoRenderer().verify_video(out_video, expected_duration=audio_duration)
        res.video_status = "success" if ver.valid else "failed"
        res.video_properties = {
            "valid": ver.valid,
            "video_codec": ver.video_codec,
            "audio_codec": ver.audio_codec,
            "width": ver.width,
            "height": ver.height,
            "fps": ver.fps,
            "duration": round(ver.duration, 3),
            "frame_readable": ver.frame_readable,
            "size_bytes": out_video.stat().st_size if out_video.exists() else 0,
        }
        checks.valid_mp4_output = ver.valid
        checks.audio_duration_preserved = abs(ver.duration - audio_duration) <= 1.0

        # Timestamp & coordinate checks
        checks.valid_annotation_timestamps = all(
            0.0 <= s.draw_start <= s.draw_end <= audio_duration + 0.5 for s in scheduled
        )
        checks.coordinates_within_bounds = all(
            0 <= s.x and 0 <= s.y and s.x + s.width <= VIDEO_WIDTH + 40 and s.y + s.height <= VIDEO_HEIGHT
            for s in scheduled
        )

        # Duplicate / invalid check
        seen_draws: Dict[tuple, float] = {}
        dup_found = False
        for a in plan.annotations:
            if a.action == "draw":
                k = (a.type, a.content.strip().lower())
                if k in seen_draws and (a.start_time - seen_draws[k]) < 5.0:
                    dup_found = True
                seen_draws[k] = a.start_time
        checks.no_invalid_or_duplicate_annotations = not dup_found

        # Anti-subtitle check: no single draw > 12 non-math words, and board text < full transcript
        prose_dump = any(
            a.type == "text"
            and a.action == "draw"
            and len(a.content.split()) > 12
            and not any(c.isdigit() or c in "=+-×÷/" for c in a.content)
            for a in plan.annotations
        )
        board_chars = sum(len(a.content) for a in plan.annotations if a.action == "draw")
        transcript_chars = max(1, len(transcript.full_transcript))
        checks.no_subtitle_dump = (not prose_dump) and (board_chars <= transcript_chars * 1.1 or board_chars < 200)

        # Fabricated/arithmetic mismatch check
        arith_failures = [w for w in val_warnings if "Arithmetic mismatch" in w]
        uncertain_items = [a.id for a in plan.annotations if a.uncertain]
        checks.no_fabricated_values = len(arith_failures) == 0

        if case.source_type == "real" and len(image_analysis.elements) == 0:
            res.review_reasons.append("Empty OCR on real image")
        if case.source_type == "real" and len(plan.annotations) == 0 and len(transcript.transcription) > 10:
            res.review_reasons.append("AI generated 0 annotations for non-empty real speech")
        if uncertain_items:
            res.review_reasons.append(f"Uncertain annotations flagged: {uncertain_items}")
        if arith_failures:
            res.review_reasons.append(f"Arithmetic warnings: {arith_failures}")

        res.checks = asdict(checks)
        all_passed = all(res.checks.values()) and pipe_res.verified
        if not all_passed:
            res.verdict = "FAIL"
        elif res.review_reasons:
            res.verdict = "NEEDS MANUAL REVIEW"
        else:
            res.verdict = "PASS"

    except Exception as exc:
        res.errors.append(str(exc))
        res.video_status = "failed"
        res.checks = asdict(checks)
        res.verdict = "FAIL"

    res.elapsed_seconds = round(time.perf_counter() - t0, 3)
    return res


def run_evaluation(
    cases: List[EvaluationCase],
    out_root: Path = OUTPUT_DIR / "eval",
) -> List[CaseEvaluationResult]:
    """Run all evaluation cases and write JSON + Markdown reports."""
    out_root.mkdir(parents=True, exist_ok=True)
    results = [evaluate_case(c, out_root) for c in cases]

    json_path = out_root / "evaluation_report.json"
    json_path.write_text(
        json.dumps([asdict(r) for r in results], indent=2),
        encoding="utf-8",
    )

    md_lines = [
        "# Automated Annotation System — Multi-Case Evaluation Report",
        "",
        "| Case ID | Source | Subject | Verdict | Annotations | Duration | Elapsed |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in results:
        ann_cnt = r.annotation_plan_summary.get("count", 0)
        md_lines.append(
            f"| `{r.case_id}` | {r.source_type} | {r.subject} | **{r.verdict}** | "
            f"{ann_cnt} | {r.audio_duration:.2f}s | {r.elapsed_seconds:.2f}s |"
        )
    md_lines.append("")
    for r in results:
        md_lines.append(f"## {r.case_id} ({r.verdict})")
        md_lines.append(f"- **Source:** `{r.source_type}` — {r.description}")
        md_lines.append(f"- **Inputs:** `{r.image_path}` + `{r.audio_path}`")
        md_lines.append(f"- **OCR:** {r.ocr_summary}")
        md_lines.append(f"- **Transcript:** {r.transcription_summary}")
        md_lines.append(f"- **Video:** {r.video_status} — {r.video_properties}")
        md_lines.append(f"- **Checks:** {r.checks}")
        if r.review_reasons:
            md_lines.append(f"- **Review reasons:** {r.review_reasons}")
        if r.errors:
            md_lines.append(f"- **Errors:** {r.errors}")
        md_lines.append("")

    (out_root / "evaluation_report.md").write_text("\n".join(md_lines), encoding="utf-8")
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description="Multi-case evaluation runner for AnnotateAI")
    parser.add_argument("--include-synthetic", action="store_true", help="Also run clearly labelled synthetic edge cases")
    parser.add_argument("--out-dir", type=str, default=str(OUTPUT_DIR / "eval"), help="Evaluation output directory")
    args = parser.parse_args()

    out_root = Path(args.out_dir)
    cases = discover_real_cases()
    if args.include_synthetic:
        cases.extend(build_synthetic_edge_cases(out_root))

    if not cases:
        print("No evaluation cases found in input/.")
        return 1

    results = run_evaluation(cases, out_root=out_root)
    print("\n=== EVALUATION SUMMARY ===")
    for r in results:
        print(
            f"[{r.verdict:19s}] {r.case_id} ({r.source_type}) | "
            f"anns={r.annotation_plan_summary.get('count', 0)} | "
            f"dur={r.audio_duration:.2f}s | elapsed={r.elapsed_seconds:.2f}s"
        )
        if r.review_reasons:
            print(f"   review: {r.review_reasons}")
        if r.errors:
            print(f"   errors: {r.errors}")
    print(f"\nReports saved to: {out_root / 'evaluation_report.md'}")
    return 0 if all(r.verdict != "FAIL" for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
