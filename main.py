"""CLI and programmatic orchestrator for the 5-stage Automated Annotation System."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Callable, Dict, Optional

from annotation.planner import AnnotationPlanner
from audio_processor.transcriber import AudioTranscriber, TranscriptionError
from config import (
    ANNOTATION_PLAN_OUTPUT_PATH,
    FINAL_VIDEO_OUTPUT_PATH,
    TRANSCRIPT_OUTPUT_PATH,
    configure_logging,
    get_deepgram_api_key,
    get_gemini_api_key,
    get_gemini_model,
    is_api_key_configured,
)
from demo_assets import ensure_demo_assets
from image_analyzer.image_parser import InputValidationError, analyze_image, validate_inputs
from reasoning_engine.reasoner import AnnotationReasoner, ReasoningError
from reasoning_engine.validator import AnnotationPlanValidator
from schemas import AnnotationPlan, PipelineResult, TranscriptResult
from video_generator.renderer import VideoRenderer

logger = configure_logging()


def check_api_connections() -> Dict[str, str]:
    """Verify Deepgram and Gemini API keys by making lightweight connection checks."""
    results: Dict[str, str] = {}

    dg_key = get_deepgram_api_key()
    if not is_api_key_configured(dg_key):
        results["deepgram"] = "NOT CONFIGURED (add DEEPGRAM_API_KEY to .env)"
    else:
        try:
            from deepgram import DeepgramClient

            client = DeepgramClient(api_key=dg_key)
            # Lightweight projects/models check without exposing key
            client.manage.v1.projects.list()
            results["deepgram"] = "OK"
        except Exception as exc:
            results["deepgram"] = f"ERROR: {exc}"

    gm_key = get_gemini_api_key()
    if not is_api_key_configured(gm_key):
        results["gemini"] = "NOT CONFIGURED (add GEMINI_API_KEY to .env)"
    else:
        try:
            from google import genai
            from google.genai import types

            client = genai.Client(
                api_key=gm_key,
                http_options=types.HttpOptions(timeout=20000),
            )
            resp = client.models.generate_content(
                model=get_gemini_model(),
                contents="Reply with OK",
            )
            results["gemini"] = f"OK ({(resp.text or '').strip()[:20]})"
        except Exception as exc:
            results["gemini"] = f"ERROR: {exc}"

    return results


def run_pipeline(
    image_path: str | Path,
    audio_path: str | Path,
    output_video_path: str | Path = FINAL_VIDEO_OUTPUT_PATH,
    transcript_path: str | Path = TRANSCRIPT_OUTPUT_PATH,
    plan_path: str | Path = ANNOTATION_PLAN_OUTPUT_PATH,
    progress_callback: Optional[Callable[[str, float], None]] = None,
    override_transcript: Optional[TranscriptResult] = None,
    override_plan: Optional[AnnotationPlan] = None,
) -> PipelineResult:
    """Execute all 5 pipeline stages and return timing + verification metrics."""
    stage_times: Dict[str, float] = {}
    t_total_start = time.perf_counter()

    def _notify(msg: str, frac: float) -> None:
        logger.info("[%.0f%%] %s", frac * 100, msg)
        if progress_callback:
            progress_callback(msg, frac)

    img_name = Path(image_path).name
    aud_name = Path(audio_path).name
    logger.info("Selected inputs -> image: %s | audio: %s", img_name, aud_name)

    # Stage 1: Input Validation & Image Analysis
    _notify(f"Stage 1: Validating inputs ({img_name}, {aud_name}) and analyzing image...", 0.05)
    t0 = time.perf_counter()
    _, audio_duration = validate_inputs(image_path, audio_path)
    image_analysis = analyze_image(image_path)
    stage_times["stage_1_image_analysis"] = round(time.perf_counter() - t0, 3)

    # Stage 2: Audio Understanding (Deepgram Nova-3)
    _notify("Stage 2: Transcribing teacher audio with word-level timestamps...", 0.25)
    t0 = time.perf_counter()
    if override_transcript is not None:
        transcript = override_transcript
        Path(transcript_path).write_text(transcript.model_dump_json(indent=2), encoding="utf-8")
    else:
        transcriber = AudioTranscriber()
        transcript = transcriber.transcribe(audio_path, output_path=transcript_path)
    stage_times["stage_2_audio_transcription"] = round(time.perf_counter() - t0, 3)

    # Stage 3: AI Reasoning (Gemini) + Python Validation
    _notify("Stage 3: Generating and validating selective annotation plan...", 0.45)
    t0 = time.perf_counter()
    if override_plan is not None:
        raw_plan = override_plan
    else:
        reasoner = AnnotationReasoner()
        raw_plan = reasoner.generate_plan(image_analysis, transcript, output_path=plan_path)

    validator = AnnotationPlanValidator(audio_duration=audio_duration)
    validated_plan, warnings = validator.validate(raw_plan, image_analysis=image_analysis)
    for w in warnings:
        logger.warning("Validation note: %s", w)
    Path(plan_path).write_text(validated_plan.model_dump_json(indent=2), encoding="utf-8")
    stage_times["stage_3_ai_reasoning_and_validation"] = round(time.perf_counter() - t0, 3)

    # Stage 4: Annotation Planning & Layout
    _notify("Stage 4: Computing whiteboard layout and 0.4s lead-time schedule...", 0.65)
    t0 = time.perf_counter()
    planner = AnnotationPlanner()
    placement, scheduled = planner.schedule(
        validated_plan,
        image_analysis,
        audio_duration,
        transcript=transcript,
    )
    stage_times["stage_4_annotation_planning"] = round(time.perf_counter() - t0, 3)

    # Stage 5: Synchronization, Video Rendering & Verification
    _notify("Stage 5: Rendering progressive handwriting & muxing 1080p MP4...", 0.78)
    t0 = time.perf_counter()
    renderer = VideoRenderer()
    video_out = renderer.render(
        question_image_path=image_path,
        audio_path=audio_path,
        placement=placement,
        scheduled_annotations=scheduled,
        audio_duration=audio_duration,
        output_path=output_video_path,
    )
    verification = renderer.verify_video(video_out, expected_duration=audio_duration)
    stage_times["stage_5_video_rendering"] = round(time.perf_counter() - t0, 3)

    if not verification.valid:
        raise RuntimeError(f"Video verification failed: {verification.details}")

    total_time = round(time.perf_counter() - t_total_start, 3)
    _notify(f"Done in {total_time:.2f}s ({verification.details})", 1.0)

    return PipelineResult(
        video_path=str(video_out),
        transcript_path=str(transcript_path),
        annotation_plan_path=str(plan_path),
        stage_times=stage_times,
        total_time=total_time,
        audio_duration=audio_duration,
        annotation_count=len(scheduled),
        verified=verification.valid,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Automated Teacher Annotation Video System")
    parser.add_argument("--image", type=str, help="Path to question image (PNG/JPG)")
    parser.add_argument("--audio", type=str, help="Path to teacher audio (WAV/MP3)")
    parser.add_argument("--demo", action="store_true", help="Run with generated demo kinematics inputs")
    parser.add_argument("--check-apis", action="store_true", help="Test Deepgram and Gemini API keys")
    args = parser.parse_args()

    if args.check_apis:
        status = check_api_connections()
        for k, v in status.items():
            print(f"{k}: {v}")
        return 0 if all(v.startswith("OK") for v in status.values()) else 1

    if args.demo:
        logger.info("Explicit --demo mode selected; generating demo kinematics inputs.")
        img_path, aud_path = ensure_demo_assets()
    elif args.image and args.audio:
        img_path, aud_path = Path(args.image), Path(args.audio)
    else:
        missing = []
        if not args.image:
            missing.append("--image")
        if not args.audio:
            missing.append("--audio")
        print(
            f"ERROR: Missing required input(s): {', '.join(missing)}. "
            "Provide both --image and --audio, or pass --demo explicitly.",
            file=sys.stderr,
        )
        parser.print_help()
        return 1

    try:
        res = run_pipeline(img_path, aud_path)
        print("\n=== PIPELINE COMPLETE ===")
        print(f"Video:      {res.video_path}")
        print(f"Transcript: {res.transcript_path}")
        print(f"Plan:       {res.annotation_plan_path}")
        print(f"Verified:   {res.verified}")
        print(f"Total time: {res.total_time:.2f}s (audio: {res.audio_duration:.2f}s)")
        for stage, secs in res.stage_times.items():
            print(f"  - {stage}: {secs:.3f}s")
        return 0
    except (InputValidationError, TranscriptionError, ReasoningError, Exception) as exc:
        logger.error("Pipeline error: %s", exc)
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
