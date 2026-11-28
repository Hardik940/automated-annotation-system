"""Comprehensive unit and integration tests for the 5-stage Automated Annotation System."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from PIL import Image

from annotation.planner import AnnotationPlanner
from annotation.state_manager import AnnotationStateManager
from demo_assets import ensure_demo_assets
from image_analyzer.image_parser import InputValidationError, analyze_image, validate_audio, validate_image
from main import run_pipeline
from reasoning_engine.validator import AnnotationPlanValidator, check_arithmetic_equality
from schemas import (
    AnnotationInstruction,
    AnnotationPlan,
    BoundingBox,
    ImageAnalysisResult,
    OCRTextElement,
    TranscriptResult,
    WordTimestamp,
)
from video_generator.renderer import VideoRenderer


def test_image_and_audio_validation(tmp_path: Path) -> None:
    bad_img = tmp_path / "bad.txt"
    bad_img.write_text("not an image")
    with pytest.raises(InputValidationError):
        validate_image(bad_img)

    tiny_img = tmp_path / "tiny.png"
    Image.new("RGB", (20, 20), color=(255, 255, 255)).save(tiny_img)
    with pytest.raises(InputValidationError):
        validate_image(tiny_img)

    missing_aud = tmp_path / "missing.wav"
    with pytest.raises(InputValidationError):
        validate_audio(missing_aud)


def test_ocr_output_structure() -> None:
    demo_img, _ = ensure_demo_assets()
    analysis = analyze_image(demo_img, use_cache=False)
    assert isinstance(analysis, ImageAnalysisResult)
    assert analysis.width == 1400 and analysis.height == 420
    assert len(analysis.elements) > 0
    assert "initial velocity" in analysis.full_text.lower()
    assert any(n.numeric_value == 10.0 for n in analysis.numbers)
    assert any(n.numeric_value == 2.0 for n in analysis.numbers)
    assert any(n.numeric_value == 5.0 for n in analysis.numbers)


def test_timestamp_validation() -> None:
    w = WordTimestamp(word="velocity", start=2.5, end=2.1)
    assert w.end == 2.5  # clamped to >= start


def test_annotation_json_and_bbox_validation() -> None:
    plan = AnnotationPlan(
        annotations=[
            AnnotationInstruction(
                id="ann_1",
                type="text",
                action="draw",
                content="u = 10 m/s",
                start_time=1.0,
                position=[-10, 20],
                color="invalid_color",
            )
        ]
    )
    img_res = ImageAnalysisResult(image_path="x.png", width=800, height=400, full_text="test")
    validator = AnnotationPlanValidator(audio_duration=20.0)
    cleaned, warnings = validator.validate(plan, image_analysis=img_res)
    assert cleaned.annotations[0].position == [0, 20]
    assert cleaned.annotations[0].color == "black"
    assert len(warnings) >= 2


def test_duplicate_annotation_and_anti_subtitle_detection() -> None:
    plan = AnnotationPlan(
        annotations=[
            AnnotationInstruction(
                id="a1",
                type="formula",
                action="draw",
                content="v = u + at",
                start_time=2.0,
                color="blue",
            ),
            AnnotationInstruction(
                id="a2",
                type="formula",
                action="draw",
                content="v = u + at",
                start_time=3.5,
                color="blue",
            ),
            AnnotationInstruction(
                id="a3",
                type="text",
                action="draw",
                content="We know that acceleration is the change in velocity with respect to time in physics",
                start_time=4.0,
                color="black",
            ),
        ]
    )
    validator = AnnotationPlanValidator(audio_duration=20.0)
    cleaned, warnings = validator.validate(plan)
    ids = [a.id for a in cleaned.annotations]
    assert ids == ["a1"]
    assert len(warnings) == 2


def test_basic_arithmetic_validation() -> None:
    ok, _ = check_arithmetic_equality("10 + 2 * 5 = 20") or (False, "")
    assert ok is True

    bad_res = check_arithmetic_equality("10 + 2 * 5 = 25")
    assert bad_res is not None
    assert bad_res[0] is False


def test_annotation_state_and_correction_handling() -> None:
    mgr = AnnotationStateManager()
    a1 = AnnotationInstruction(
        id="ans_wrong",
        type="calculation",
        action="draw",
        content="v = 25 m/s",
        start_time=8.0,
        color="black",
    )
    assert mgr.apply(a1) is None
    assert "ans_wrong" in mgr.get_visible_ids()

    # Teacher corrects an already-displayed answer -> auto-synthesizes cross-out
    a2 = AnnotationInstruction(
        id="ans_fixed",
        type="correction",
        action="update",
        target_annotation_id="ans_wrong",
        content="v = 20 m/s",
        start_time=10.0,
        color="red",
    )
    cross = mgr.apply(a2)
    assert cross is not None
    assert cross.action == "cross_out"
    assert "ans_wrong" in mgr.get_crossed_out_ids()
    assert "ans_fixed" in mgr.get_visible_ids()

    # Updating an annotation that was NEVER displayed -> validator converts to direct draw
    plan = AnnotationPlan(
        annotations=[
            AnnotationInstruction(
                id="never_shown_fix",
                type="correction",
                action="update",
                target_annotation_id="nonexistent_id",
                content="v = 20 m/s",
                start_time=10.0,
                color="red",
            )
        ]
    )
    cleaned, _ = AnnotationPlanValidator(audio_duration=20.0).validate(plan)
    assert len(cleaned.annotations) == 1
    assert cleaned.annotations[0].action == "draw"


def test_highlight_removal_and_lead_time_scheduling() -> None:
    demo_img, _ = ensure_demo_assets()
    analysis = analyze_image(demo_img)
    plan = AnnotationPlan(
        annotations=[
            AnnotationInstruction(
                id="h1",
                type="highlight",
                action="highlight",
                target="initial_velocity",
                content="10 metres per second",
                start_time=2.0,
                end_time=4.5,
                color="yellow",
            ),
            AnnotationInstruction(
                id="f1",
                type="formula",
                action="draw",
                content="v = u + at",
                start_time=5.0,
                color="blue",
            ),
        ]
    )
    planner = AnnotationPlanner(lead_time=0.0)
    _, scheduled = planner.schedule(plan, analysis, audio_duration=15.0)
    assert len(scheduled) == 2
    assert scheduled[0].draw_start >= 2.0
    assert scheduled[0].visible_until == pytest.approx(4.5, abs=0.01)
    assert scheduled[1].draw_start >= 5.0


def test_end_to_end_local_video_export_and_verification(tmp_path: Path) -> None:
    """Runs Stages 1, 3(Validator), 4, and 5 end-to-end with demo assets and verifies MP4."""
    demo_img, demo_aud = ensure_demo_assets()
    duration = validate_audio(demo_aud)

    mock_transcript = TranscriptResult(
        audio_path=str(demo_aud),
        duration=duration,
        language="en",
        model="demo-local",
        full_transcript="A car is moving with an initial velocity of 10 metres per second...",
        transcription=[
            WordTimestamp(word="initial", start=1.5, end=1.9),
            WordTimestamp(word="velocity", start=1.9, end=2.4),
            WordTimestamp(word="10", start=2.5, end=2.9),
        ],
    )
    demo_plan = AnnotationPlan(
        annotations=[
            AnnotationInstruction(
                id="ann_001",
                type="highlight",
                action="highlight",
                target="initial_velocity",
                content="10 metres per second",
                start_time=2.2,
                end_time=5.0,
                color="yellow",
            ),
            AnnotationInstruction(
                id="ann_002",
                type="highlight",
                action="highlight",
                target="acceleration",
                content="2 metres per second squared",
                start_time=5.2,
                end_time=8.0,
                color="yellow",
            ),
            AnnotationInstruction(
                id="ann_003",
                type="formula",
                action="draw",
                content="v = u + at",
                start_time=9.0,
                color="blue",
            ),
            AnnotationInstruction(
                id="ann_004",
                type="label",
                action="draw",
                content="u = 10 m/s",
                start_time=11.0,
                color="green",
            ),
            AnnotationInstruction(
                id="ann_005",
                type="label",
                action="draw",
                content="a = 2 m/s²",
                start_time=12.5,
                color="green",
            ),
            AnnotationInstruction(
                id="ann_006",
                type="label",
                action="draw",
                content="t = 5 s",
                start_time=14.0,
                color="green",
            ),
            AnnotationInstruction(
                id="ann_007",
                type="calculation",
                action="draw",
                content="v = 10 + 2 * 5",
                start_time=15.5,
                color="black",
            ),
            AnnotationInstruction(
                id="ann_008",
                type="calculation",
                action="draw",
                content="v = 20 m/s",
                start_time=17.5,
                color="red",
            ),
        ]
    )

    out_mp4 = tmp_path / "test_output.mp4"
    out_tr = tmp_path / "transcript.json"
    out_pl = tmp_path / "plan.json"

    res = run_pipeline(
        image_path=demo_img,
        audio_path=demo_aud,
        output_video_path=out_mp4,
        transcript_path=out_tr,
        plan_path=out_pl,
        override_transcript=mock_transcript,
        override_plan=demo_plan,
    )
    assert res.verified is True
    assert out_mp4.exists() and out_mp4.stat().st_size > 10_000
    ver = VideoRenderer().verify_video(out_mp4, expected_duration=duration)
    assert ver.valid is True
    assert ver.width == 1920 and ver.height == 1080
    assert ver.video_codec == "h264"
    assert ver.audio_codec == "aac"


def test_highlight_matcher_prevents_numeric_mismatch_and_full_line() -> None:
    """Verify exact phrase-to-OCR matching and strict numeric disambiguation."""
    from annotation.matcher import match_highlight_target

    elements = [
        OCRTextElement(
            id="ocr_001",
            text="Q1. A car is moving with an initial velocity of 10 metres per second.",
            bbox=BoundingBox(x=44, y=95, width=1040, height=40),
            element_type="text",
        ),
        OCRTextElement(
            id="ocr_002",
            text="10 metres per second",
            bbox=BoundingBox(x=755, y=95, width=320, height=40),
            element_type="number",
            numeric_value=10.0,
            unit="metres per second",
        ),
        OCRTextElement(
            id="ocr_003",
            text="It accelerates uniformly at 2 metres per second squared.",
            bbox=BoundingBox(x=44, y=177, width=820, height=40),
            element_type="text",
        ),
        OCRTextElement(
            id="ocr_004",
            text="2 metres per second squared",
            bbox=BoundingBox(x=455, y=177, width=405, height=40),
            element_type="number",
            numeric_value=2.0,
            unit="metres per second squared",
        ),
    ]

    # 1. "10 metres per second" must match ocr_002 (y=95), NOT ocr_004 (y=177) and NOT full line width (1040)
    box_10 = match_highlight_target("10 metres per second", "initial_velocity", elements)
    assert box_10 is not None
    assert box_10[1] == 95
    assert box_10[2] < 400

    # 2. "2 metres per second squared" must match ocr_004 (y=177), NOT ocr_002 (y=95)
    box_2 = match_highlight_target("2 metres per second squared", "acceleration", elements)
    assert box_2 is not None
    assert box_2[1] == 177
    assert box_2[2] < 450

    # 3. Spoken STT variant "2 meters per 2nd squared" still matches 2 m/s^2, not 10
    box_2_stt = match_highlight_target("2 meters per 2nd squared", "acceleration", elements)
    assert box_2_stt is not None
    assert box_2_stt[1] == 177

    # 4. Non-existent number "99 metres per second" must NOT match 10 or 2
    assert match_highlight_target("99 metres per second", None, elements) is None

    # 5. OCR concatenated number+unit ("Find thevelocity after5seconds.") matches "5 seconds" tightly
    concat_elems = [
        OCRTextElement(
            id="ocr_007",
            text="Find thevelocity after5seconds.",
            bbox=BoundingBox(x=45, y=258, width=495, height=34),
            element_type="text",
        ),
    ]
    box_5 = match_highlight_target("5 seconds", "time", concat_elems)
    assert box_5 is not None
    assert box_5[1] == 258
    assert box_5[2] < 220

    # 6. Ambiguous repeated value at two distinct locations -> skipped (returns None)
    repeated = [
        OCRTextElement(
            id="r1",
            text="10 m/s",
            bbox=BoundingBox(x=100, y=100, width=100, height=35),
            element_type="number",
            numeric_value=10.0,
        ),
        OCRTextElement(
            id="r2",
            text="10 m/s",
            bbox=BoundingBox(x=500, y=300, width=100, height=35),
            element_type="number",
            numeric_value=10.0,
        ),
    ]
    assert match_highlight_target("10 m/s", None, repeated) is None


def test_handwriting_digits_do_not_overlap() -> None:
    """Verify '10' and '20' render as clearly separated digits without horizontal overlap."""
    from annotation.handwriting import HandwritingRenderer
    from annotation.planner import ScheduledAnnotation

    renderer = HandwritingRenderer()
    for text in ("10", "20"):
        sched = ScheduledAnnotation(
            instruction=AnnotationInstruction(
                id=f"test_{text}",
                type="label",
                action="draw",
                content=text,
                start_time=1.0,
                color="black",
            ),
            x=100,
            y=200,
            width=200,
            height=60,
            draw_start=0.6,
            draw_end=1.4,
            font_scale=1.35,
        )
        strokes, _ = renderer._build_text_strokes(sched)
        assert len(strokes) >= 2
        first_max_x = max(pt[0] for pt in strokes[0])
        second_min_x = min(pt[0] for pt in strokes[1])
        assert second_min_x > first_max_x, f"Digits in '{text}' overlapped: {first_max_x} >= {second_min_x}"


def test_cli_requires_explicit_inputs_without_demo(monkeypatch: pytest.MonkeyPatch) -> None:
    """Ensure main.py fails clearly when --image/--audio are missing and --demo is not set."""
    import sys
    import main as main_mod

    monkeypatch.setattr(sys, "argv", ["main.py"])
    assert main_mod.main() == 1


def test_spoken_number_recognition_and_ocr_matching() -> None:
    """1 & 2. Spoken numbers and different OCR/transcript formats match accurately."""
    from annotation.matcher import extract_numbers, match_highlight_target, normalize_spoken_numbers

    assert extract_numbers("five") == [5.0]
    assert extract_numbers("twenty") == [20.0]
    assert extract_numbers("twenty five") == [25.0]
    assert extract_numbers("two point five") == [2.5]
    assert extract_numbers("minus four") == [-4.0]
    assert normalize_spoken_numbers("ten meters per second") == "10 meters per second"

    ocr_elems = [
        OCRTextElement(
            id="ocr_1",
            text="Initial velocity u = 10 m/s",
            bbox=BoundingBox(x=40, y=60, width=420, height=36),
            element_type="text",
        ),
        OCRTextElement(
            id="ocr_2",
            text="Time t = 5 s",
            bbox=BoundingBox(x=40, y=120, width=220, height=36),
            element_type="text",
        ),
    ]
    box_10 = match_highlight_target("ten meters per second", "10 m/s", ocr_elems)
    assert box_10 is not None and box_10[1] == 60

    box_5 = match_highlight_target("five seconds", "5 s", ocr_elems)
    assert box_5 is not None and box_5[1] == 120


def test_permanent_vs_temporary_lifecycle_and_erase_and_correction() -> None:
    """3, 4, 5, 6, 7, 8. Explicit lifecycle rules: permanent accumulates, temporary expires, erase/correction are scoped."""
    img_res = ImageAnalysisResult(
        image_path="x.png",
        width=1400,
        height=420,
        full_text="u = 10 m/s",
        elements=[
            OCRTextElement(
                id="ocr_u",
                text="10 m/s",
                bbox=BoundingBox(x=100, y=100, width=120, height=36),
                element_type="number",
                numeric_value=10.0,
            )
        ],
    )
    plan = AnnotationPlan(
        annotations=[
            AnnotationInstruction(
                id="hl_1",
                type="highlight",
                action="highlight",
                target="10 m/s",
                content="10 m/s",
                start_time=2.0,
                end_time=4.5,
                color="yellow",
            ),
            AnnotationInstruction(
                id="val_1",
                type="label",
                action="draw",
                content="u = 10 m/s",
                start_time=2.5,
                end_time=4.0,  # speech end_time must NOT make permanent label disappear!
                color="green",
            ),
            AnnotationInstruction(
                id="form_1",
                type="formula",
                action="draw",
                content="v = u + at",
                start_time=6.0,
                end_time=8.0,  # speech end_time must NOT make formula disappear!
                color="blue",
            ),
            AnnotationInstruction(
                id="temp_note",
                type="text",
                action="draw",
                content="check units",
                start_time=9.0,
                color="black",
            ),
            AnnotationInstruction(
                id="erase_note",
                type="removal",
                action="remove",
                lifecycle="erase",
                target_annotation_id="temp_note",
                start_time=12.0,
            ),
            AnnotationInstruction(
                id="ans_wrong",
                type="calculation",
                action="draw",
                content="v = 25 m/s",
                start_time=13.0,
                end_time=14.0,
                color="black",
            ),
            AnnotationInstruction(
                id="ans_corr",
                type="correction",
                action="update",
                target_annotation_id="ans_wrong",
                content="v = 20 m/s",
                start_time=15.0,
                color="red",
            ),
        ]
    )
    validated, _ = AnnotationPlanValidator(audio_duration=25.0).validate(plan, image_analysis=img_res)
    by_id = {a.id: a for a in validated.annotations}
    assert by_id["hl_1"].lifecycle == "temporary"
    assert by_id["val_1"].lifecycle == "permanent"
    assert by_id["form_1"].lifecycle == "permanent"
    assert by_id["erase_note"].lifecycle == "erase"
    assert by_id["ans_corr"].lifecycle == "correction"

    _, scheduled = AnnotationPlanner(lead_time=0.4).schedule(validated, img_res, audio_duration=25.0)
    sched_map = {s.instruction.id: s for s in scheduled}

    # Temporary highlight expires at 4.5s
    assert sched_map["hl_1"].visible_until == pytest.approx(4.5, abs=0.01)
    # Permanent value & formula NEVER expire (visible_until is None) even after highlight disappears
    assert sched_map["val_1"].visible_until is None
    assert sched_map["form_1"].visible_until is None
    # Explicit erase removes ONLY temp_note at >= 12.0s (never before spoken)
    assert sched_map["temp_note"].visible_until == pytest.approx(12.0, abs=0.01)
    # Correction keeps both ans_wrong (crossed out) and ans_corr visible permanently
    assert "ans_corr_cross" in sched_map
    assert sched_map["ans_corr"].visible_until is None


def test_formula_highlight_spans_full_equation_not_single_digit() -> None:
    """Verify 's = 6t² - t³' highlights the full equation in OCR, not just '6', and never before spoken."""
    from annotation.matcher import match_highlight_target

    elems = [
        OCRTextElement(
            id="ocr_002",
            text="(at t= 0) is given by s= 6t2- t3.",
            bbox=BoundingBox(x=33, y=173, width=759, height=81),
            element_type="formula",
        ),
        OCRTextElement(
            id="ocr_004",
            text="6",
            bbox=BoundingBox(x=606, y=173, width=27, height=81),
            element_type="number",
            numeric_value=6.0,
        ),
    ]
    box = match_highlight_target("s = 6t² - t³", "s = 6t2- t3", elems)
    assert box is not None
    # Must cover 's= 6t2- t3' (~200+ px wide), NOT just '6' (27 px)
    assert box[2] > 150


def test_word_level_alignment_anchors_to_spoken_math_token() -> None:
    """Verify formula writing starts at the exact spoken math token (e.g. 'twelve' at 55.145s), never before."""
    img_res = ImageAnalysisResult(image_path="x.png", width=1400, height=420, full_text="test")
    tr = TranscriptResult(
        audio_path="a.wav",
        duration=70.0,
        transcription=[
            WordTimestamp(word="that", start=53.225, end=53.385),
            WordTimestamp(word="is", start=53.385, end=53.545),
            WordTimestamp(word="a", start=53.545, end=54.105),
            WordTimestamp(word="twelve", start=55.145, end=55.465),
            WordTimestamp(word="t", start=55.465, end=56.745),
            WordTimestamp(word="minus", start=56.745, end=57.105),
            WordTimestamp(word="three", start=57.105, end=57.405),
            WordTimestamp(word="t", start=57.405, end=57.805),
            WordTimestamp(word="square", start=57.805, end=58.54),
        ],
    )
    plan = AnnotationPlan(
        annotations=[
            AnnotationInstruction(
                id="ann_formula",
                type="formula",
                action="draw",
                content="v = 12t - 3t²",
                start_time=53.385,  # filler word before actual formula
                color="blue",
            )
        ]
    )
    _, sched = AnnotationPlanner().schedule(plan, img_res, audio_duration=70.0, transcript=tr)
    assert len(sched) == 1
    assert sched[0].draw_start == pytest.approx(55.145, abs=0.001)
    assert sched[0].draw_end >= 58.0
