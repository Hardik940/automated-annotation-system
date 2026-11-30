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

    # Even when target also uses Unicode superscripts (²/³), it must still match ASCII OCR '6t2- t3'
    box_unicode = match_highlight_target("s = 6t² - t³", "s = 6t² - t³", elems)
    assert box_unicode is not None and box_unicode[2] > 150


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


# ---------------------------------------------------------------------------
# P1 regression tests: token-counter fix in _align_to_spoken_words
# ---------------------------------------------------------------------------


def test_align_does_not_extend_draw_end_on_unrelated_later_speech() -> None:
    """draw_end must stop at the last formula token, not drift onto a later word
    that happens to share a token with the formula.

    Formula: 'u + at' — tokens include 'u', 'a', 't'.
    After the formula, the teacher says '... and t equals 4 seconds'.
    The second occurrence of 't' is unrelated; draw_end must NOT extend to it.
    """
    from annotation.planner import AnnotationPlanner

    img_res = ImageAnalysisResult(image_path="x.png", width=1400, height=420, full_text="test")
    tr = TranscriptResult(
        audio_path="a.wav",
        duration=50.0,
        transcription=[
            # Formula spoken words (10–13 s)
            WordTimestamp(word="u", start=10.0, end=10.3),
            WordTimestamp(word="plus", start=10.3, end=10.6),
            WordTimestamp(word="a", start=10.6, end=10.9),
            WordTimestamp(word="t", start=10.9, end=11.3),
            # ---- formula ends here ----
            # Unrelated: "and t equals 4 seconds" (14–16 s)
            WordTimestamp(word="and", start=14.0, end=14.3),
            WordTimestamp(word="t", start=14.3, end=14.6),   # same token 't' — must NOT be matched
            WordTimestamp(word="equals", start=14.6, end=14.9),
            WordTimestamp(word="4", start=14.9, end=15.2),
        ],
    )
    plan = AnnotationPlan(
        annotations=[
            AnnotationInstruction(
                id="form_u_at",
                type="formula",
                action="draw",
                content="u + at",
                start_time=10.0,
                color="blue",
            )
        ]
    )
    _, sched = AnnotationPlanner().schedule(plan, img_res, audio_duration=50.0, transcript=tr)
    assert len(sched) == 1
    s = sched[0]
    # draw_start must anchor on 'u' at 10.0
    assert s.draw_start == pytest.approx(10.0, abs=0.05)
    # draw_end must be <= the end of the last formula word 't' (11.3), NOT 15.2
    assert s.draw_end <= 11.3 + 0.01, (
        f"draw_end {s.draw_end:.3f} extended past formula end 11.3 onto unrelated speech"
    )


def test_align_handles_repeated_tokens_in_formula() -> None:
    """Repeated tokens ('t' appears twice in '12t - 3t²') must each be consumed
    separately.  The Counter must be decremented once per word match, so the
    second 't' word extends last_end, but a third occurrence does NOT.
    """
    from annotation.planner import AnnotationPlanner

    img_res = ImageAnalysisResult(image_path="x.png", width=1400, height=420, full_text="test")
    tr = TranscriptResult(
        audio_path="a.wav",
        duration=70.0,
        transcription=[
            # Formula: "twelve t minus three t square" (55–58.5 s)
            WordTimestamp(word="twelve", start=55.145, end=55.465),
            WordTimestamp(word="t", start=55.465, end=56.745),       # first 't' consumed
            WordTimestamp(word="minus", start=56.745, end=57.105),
            WordTimestamp(word="three", start=57.105, end=57.405),
            WordTimestamp(word="t", start=57.405, end=57.805),       # second 't' consumed
            WordTimestamp(word="square", start=57.805, end=58.54),   # expands to '2'
            # Unrelated: "so t equals four" (60–62 s)
            WordTimestamp(word="so", start=60.0, end=60.3),
            WordTimestamp(word="t", start=60.3, end=60.6),           # third 't' — must NOT match
            WordTimestamp(word="equals", start=60.6, end=60.9),
            WordTimestamp(word="four", start=60.9, end=61.2),
        ],
    )
    plan = AnnotationPlan(
        annotations=[
            AnnotationInstruction(
                id="form_12t_3t2",
                type="formula",
                action="draw",
                content="v = 12t - 3t²",
                start_time=53.385,
                color="blue",
            )
        ]
    )
    _, sched = AnnotationPlanner().schedule(plan, img_res, audio_duration=70.0, transcript=tr)
    assert len(sched) == 1
    s = sched[0]
    # Must anchor on '12' (spoken as 'twelve') at 55.145
    assert s.draw_start == pytest.approx(55.145, abs=0.001)
    # draw_end must reach at least 'square' (58.54) …
    assert s.draw_end >= 58.0
    # … but must NOT extend to the third unrelated 't' at 60.6
    assert s.draw_end <= 58.6, (
        f"draw_end {s.draw_end:.3f} extended past formula end 58.54 onto unrelated 't' at 60.6"
    )


def test_align_square_spoken_word_extends_draw_end() -> None:
    """'square' / 'squared' must still expand to '2' and correctly extend draw_end
    when '2' (or '²') is part of the formula token set.
    """
    from annotation.planner import AnnotationPlanner

    img_res = ImageAnalysisResult(image_path="x.png", width=1400, height=420, full_text="test")
    tr = TranscriptResult(
        audio_path="a.wav",
        duration=30.0,
        transcription=[
            WordTimestamp(word="three", start=5.0, end=5.4),     # '3'
            WordTimestamp(word="t", start=5.4, end=5.8),         # 't'
            WordTimestamp(word="squared", start=5.8, end=6.3),   # expands to '2'
        ],
    )
    plan = AnnotationPlan(
        annotations=[
            AnnotationInstruction(
                id="form_3t2",
                type="formula",
                action="draw",
                content="3t²",
                start_time=5.0,
                color="black",
            )
        ]
    )
    _, sched = AnnotationPlanner().schedule(plan, img_res, audio_duration=30.0, transcript=tr)
    assert len(sched) == 1
    s = sched[0]
    # draw_end must include the 'squared' word at 6.3
    assert s.draw_end >= 6.3, (
        f"draw_end {s.draw_end:.3f} did not reach 'squared' word end 6.3"
    )


def test_align_early_exit_stops_at_last_formula_token() -> None:
    """Early-exit optimisation: once all tokens are consumed the loop breaks and
    any subsequent words — even if they match — cannot extend draw_end.
    Formula 'a = 5' has tokens [a, 5]; after both are consumed the loop exits.
    """
    from annotation.planner import AnnotationPlanner

    img_res = ImageAnalysisResult(image_path="x.png", width=1400, height=420, full_text="test")
    tr = TranscriptResult(
        audio_path="a.wav",
        duration=40.0,
        transcription=[
            WordTimestamp(word="a", start=3.0, end=3.3),     # consumes 'a'
            WordTimestamp(word="equals", start=3.3, end=3.6),
            WordTimestamp(word="5", start=3.6, end=3.9),     # consumes '5' → counter empty → early exit
            # These must be ignored:
            WordTimestamp(word="a", start=10.0, end=10.3),   # 'a' again — must NOT match
            WordTimestamp(word="5", start=10.3, end=10.6),   # '5' again — must NOT match
        ],
    )
    plan = AnnotationPlan(
        annotations=[
            AnnotationInstruction(
                id="form_a5",
                type="label",
                action="draw",
                content="a = 5",
                start_time=3.0,
                color="green",
            )
        ]
    )
    _, sched = AnnotationPlanner().schedule(plan, img_res, audio_duration=40.0, transcript=tr)
    assert len(sched) == 1
    s = sched[0]
    assert s.draw_start == pytest.approx(3.0, abs=0.05)
    # draw_end must be near 3.9 (end of '5'), NOT 10.6
    assert s.draw_end <= 4.5, (
        f"draw_end {s.draw_end:.3f} extended past formula end 3.9 (expected early exit)"
    )


def test_duplicate_highlight_deduplication() -> None:
    """Duplicate highlights for the same target within 4s must be dropped; >4s apart kept."""
    plan = AnnotationPlan(
        annotations=[
            AnnotationInstruction(
                id="h1", type="highlight", action="highlight", target="10 m/s", content="10 m/s", start_time=2.0, color="yellow"
            ),
            AnnotationInstruction(
                id="h2", type="highlight", action="highlight", target="10 m/s", content="10 m/s", start_time=4.5, color="yellow"
            ),
            AnnotationInstruction(
                id="h3", type="highlight", action="highlight", target="10 m/s", content="10 m/s", start_time=7.0, color="yellow"
            ),
        ]
    )
    cleaned, warnings = AnnotationPlanValidator(audio_duration=20.0).validate(plan)
    assert [a.id for a in cleaned.annotations] == ["h1", "h3"]
    assert any("duplicate highlight" in w for w in warnings)


def test_ocr_classify_text_avoids_watermark_false_labels() -> None:
    """Short uppercase watermarks/tags ('PW', 'NEET', 'Q1.') must not be classified as 'label'."""
    from image_analyzer.ocr import OCREngine

    assert OCREngine._classify_text("PW") == "text"
    assert OCREngine._classify_text("NEET") == "text"
    assert OCREngine._classify_text("Q1.") == "text"
    assert OCREngine._classify_text("A") == "label"
    assert OCREngine._classify_text("P1") == "label"
    assert OCREngine._classify_text("v = u + at") == "formula"
    assert OCREngine._classify_text("10 m/s") == "number"


def test_arithmetic_equality_with_attached_units() -> None:
    """Unit-attached numbers like '20m/s' and '12J' must still be validated properly."""
    ok, _ = check_arithmetic_equality("10 + 10 = 20m/s") or (False, "")
    assert ok is True

    bad = check_arithmetic_equality("5 + 5 = 12J")
    assert bad is not None and bad[0] is False

    # Algebraic variable assignment with unit must return None (not crash or false-fail)
    assert check_arithmetic_equality("v = 20m/s") is None


def test_empty_annotation_plan_renders_valid_video(tmp_path: Path) -> None:
    """An empty annotation plan must still produce a valid, verified MP4."""
    demo_img, demo_aud = ensure_demo_assets()
    duration = validate_audio(demo_aud)
    mock_transcript = TranscriptResult(
        audio_path=str(demo_aud),
        duration=duration,
        full_transcript="...",
        transcription=[WordTimestamp(word="hello", start=0.5, end=1.0)],
    )
    out_mp4 = tmp_path / "empty_plan.mp4"
    res = run_pipeline(
        image_path=demo_img,
        audio_path=demo_aud,
        output_video_path=out_mp4,
        transcript_path=tmp_path / "tr.json",
        plan_path=tmp_path / "pl.json",
        override_transcript=mock_transcript,
        override_plan=AnnotationPlan(annotations=[]),
    )
    assert res.verified is True
    assert res.annotation_count == 0
    assert out_mp4.exists() and out_mp4.stat().st_size > 10_000


def test_handwriting_supports_chemistry_physics_math_glyphs() -> None:
    """Verify 'J', subscripts ('₂'), Greek ('θ', 'π', 'Δ'), and '→' have real strokes (not 5-pt fallback boxes)."""
    from annotation.handwriting import _GLYPH_STROKES, HandwritingRenderer
    from annotation.planner import ScheduledAnnotation

    for ch in ("J", "₂", "θ", "π", "Δ", "→", "%", "°"):
        assert ch in _GLYPH_STROKES, f"Missing glyph for '{ch}'"

    renderer = HandwritingRenderer()
    sched = ScheduledAnnotation(
        instruction=AnnotationInstruction(
            id="chem_1", type="formula", action="draw", content="2H₂ + O₂ → 2H₂O (100 J)", start_time=1.0, color="blue"
        ),
        x=100, y=400, width=400, height=60, draw_start=1.0, draw_end=3.0, font_scale=1.35,
    )
    strokes, _ = renderer._build_text_strokes(sched)
    assert len(strokes) >= 10


def test_planner_prevents_spatial_overlap_when_columns_fill() -> None:
    """When many annotations are scheduled, bounding boxes must not all collapse onto the same bottom y."""
    img_res = ImageAnalysisResult(image_path="x.png", width=1400, height=420, full_text="test")
    anns = [
        AnnotationInstruction(
            id=f"c_{i}",
            type="calculation",
            action="draw",
            content=f"step {i} = {i * 2}",
            start_time=float(i * 2 + 1),
            color="black",
        )
        for i in range(12)
    ]
    _, sched = AnnotationPlanner().schedule(AnnotationPlan(annotations=anns), img_res, audio_duration=40.0)
    assert len(sched) == 12
    # Should use both columns or distinct y coordinates rather than stacking all overflow at identical (x, y)
    coords = [(s.x, s.y) for s in sched]
    assert len(set(coords)) >= 10


def test_invalid_timestamps_and_out_of_bounds_position_clamped() -> None:
    """Timestamps exceeding audio_duration and out-of-bounds positions are clamped safely."""
    plan = AnnotationPlan(
        annotations=[
            AnnotationInstruction(
                id="oob",
                type="text",
                action="draw",
                content="x = 5",
                start_time=99.0,
                end_time=120.0,
                position=[5000, 3000],
                color="black",
            )
        ]
    )
    img_res = ImageAnalysisResult(image_path="x.png", width=800, height=400, full_text="test")
    cleaned, warnings = AnnotationPlanValidator(audio_duration=10.0).validate(plan, image_analysis=img_res)
    inst = cleaned.annotations[0]
    assert 0.0 <= inst.start_time <= 9.9
    assert inst.end_time == pytest.approx(10.0, abs=0.01)
    assert inst.position == [799, 399]
    assert any("clamped" in w for w in warnings)


def test_api_failure_and_video_verification_failures(tmp_path: Path) -> None:
    """Missing/invalid API keys raise explicit errors; corrupt/missing MP4 fails verify_video."""
    from audio_processor.transcriber import AudioTranscriber, TranscriptionError
    from reasoning_engine.reasoner import AnnotationReasoner, ReasoningError

    _, demo_aud = ensure_demo_assets()
    with pytest.raises(TranscriptionError):
        AudioTranscriber(api_key="invalid").transcribe(demo_aud, output_path=tmp_path / "t.json")

    img_res = ImageAnalysisResult(image_path="x.png", width=800, height=400, full_text="test")
    tr = TranscriptResult(audio_path=str(demo_aud), duration=5.0, transcription=[WordTimestamp(word="x", start=0.5, end=0.9)])
    with pytest.raises(ReasoningError):
        AnnotationReasoner(api_key="invalid").generate_plan(img_res, tr, output_path=tmp_path / "p.json")

    bad_mp4 = tmp_path / "corrupt.mp4"
    bad_mp4.write_bytes(b"not a valid mp4")
    ver = VideoRenderer().verify_video(bad_mp4, expected_duration=5.0)
    assert ver.valid is False


def test_align_differential_ds_by_dt_and_divided_by() -> None:
    """ann_02 regression: 'v = ds/dt' must align to spoken 'd s by d t' without fallback."""
    from annotation.matcher import normalize_math_phrase

    assert " / " in f" {normalize_math_phrase('d s divided by d t')} "

    img_res = ImageAnalysisResult(image_path="x.png", width=1400, height=420, full_text="test")
    tr = TranscriptResult(
        audio_path="a.wav",
        duration=50.0,
        transcription=[
            WordTimestamp(word="that", start=33.41, end=33.65),
            WordTimestamp(word="is", start=33.65, end=33.81),
            WordTimestamp(word="d", start=33.81, end=34.13),
            WordTimestamp(word="s", start=34.13, end=34.29),
            WordTimestamp(word="by", start=34.29, end=34.53),
            WordTimestamp(word="d", start=34.53, end=34.69),
            WordTimestamp(word="t", start=34.69, end=35.33),
            WordTimestamp(word="so", start=35.49, end=35.65),
            WordTimestamp(word="t", start=39.41, end=39.65),  # later unrelated 't'
        ],
    )
    plan = AnnotationPlan(
        annotations=[
            AnnotationInstruction(
                id="ann_02", type="formula", action="draw", content="v = ds/dt", start_time=33.81, color="blue"
            )
        ]
    )
    _, sched = AnnotationPlanner().schedule(plan, img_res, audio_duration=50.0, transcript=tr)
    assert len(sched) == 1
    assert sched[0].draw_start == pytest.approx(33.81, abs=0.001)
    assert 35.30 <= sched[0].draw_end <= 36.0


def test_align_carryover_equation_rhs_zero_does_not_bleed_into_next_step() -> None:
    """ann_05 regression: '12t - 3t² = 0' when teacher says 'put it equal to 0' must anchor on '0'
    and must NOT extend into later 'taking 3 common and t common'.
    """
    img_res = ImageAnalysisResult(image_path="x.png", width=1400, height=420, full_text="test")
    tr = TranscriptResult(
        audio_path="a.wav",
        duration=80.0,
        transcription=[
            WordTimestamp(word="put", start=59.82, end=60.06),
            WordTimestamp(word="it", start=60.06, end=60.38),
            WordTimestamp(word="equal", start=60.38, end=60.70),
            WordTimestamp(word="to", start=60.70, end=60.86),
            WordTimestamp(word="0", start=60.86, end=61.34),
            WordTimestamp(word="after", start=63.98, end=64.46),
            WordTimestamp(word="taking", start=64.46, end=64.78),
            WordTimestamp(word="3", start=64.78, end=65.10),
            WordTimestamp(word="t", start=65.74, end=65.98),
        ],
    )
    plan = AnnotationPlan(
        annotations=[
            AnnotationInstruction(
                id="ann_05", type="calculation", action="draw", content="12t - 3t² = 0", start_time=60.38, color="black"
            )
        ]
    )
    _, sched = AnnotationPlanner().schedule(plan, img_res, audio_duration=80.0, transcript=tr)
    assert len(sched) == 1
    assert sched[0].draw_start == pytest.approx(60.86, abs=0.001)
    assert sched[0].draw_end < 63.0


def test_align_logs_warning_on_safe_fallback(caplog: pytest.LogCaptureFixture) -> None:
    """When no reliable match exists in the window, _align_to_spoken_words logs a warning and falls back."""
    import logging

    img_res = ImageAnalysisResult(image_path="x.png", width=1400, height=420, full_text="test")
    tr = TranscriptResult(
        audio_path="a.wav",
        duration=20.0,
        transcription=[WordTimestamp(word="hello", start=5.0, end=5.5)],
    )
    plan = AnnotationPlan(
        annotations=[
            AnnotationInstruction(
                id="unmatched", type="formula", action="draw", content="E = mc²", start_time=5.0, color="blue"
            )
        ]
    )
    with caplog.at_level(logging.WARNING, logger="automated_annotation.planner"):
        _, sched = AnnotationPlanner().schedule(plan, img_res, audio_duration=20.0, transcript=tr)
    assert len(sched) == 1
    assert sched[0].draw_start == pytest.approx(5.0, abs=0.01)
    assert any("Alignment fallback for 'unmatched'" in rec.message for rec in caplog.records)


def test_evaluation_framework_synthetic_edge_cases_and_report(tmp_path: Path) -> None:
    """Verify evaluate.py runs synthetic edge cases (portrait empty-OCR/plan & wide chemistry)
    and produces PASS verdicts plus JSON/Markdown reports."""
    from evaluate import build_synthetic_edge_cases, run_evaluation

    cases = build_synthetic_edge_cases(tmp_path)
    assert len(cases) == 2
    assert all(c.source_type == "synthetic" for c in cases)

    results = run_evaluation(cases, out_root=tmp_path / "eval_out")
    assert len(results) == 2
    for r in results:
        assert r.verdict == "PASS", f"{r.case_id} failed: errors={r.errors}, checks={r.checks}"
        assert r.checks["valid_mp4_output"] is True
        assert r.checks["audio_duration_preserved"] is True
        assert r.checks["no_subtitle_dump"] is True
    assert (tmp_path / "eval_out" / "evaluation_report.json").exists()
    assert (tmp_path / "eval_out" / "evaluation_report.md").exists()


def test_long_annotation_wraps_without_clipping_or_truncation() -> None:
    """Long English, math, and mixed annotations must wrap within 1920px without losing content."""
    from annotation.handwriting import measure_handwriting_text

    img_res = ImageAnalysisResult(image_path="x.png", width=1400, height=420, full_text="test")
    long_mixed = "Since a, b are integers, (a - 3b) / 2b is rational."
    long_english = "Therefore the total displacement over the interval equals twenty meters."
    long_math = "v = 6(2t) - 3t² + 4t - 2(t + 1) + 5(t - 3) = 12t - 3t²"

    plan = AnnotationPlan(
        annotations=[
            AnnotationInstruction(id="m1", type="text", action="draw", content=long_mixed, start_time=2.0, color="black"),
            AnnotationInstruction(id="e1", type="text", action="draw", content=long_english, start_time=8.0, color="black"),
            AnnotationInstruction(id="f1", type="calculation", action="draw", content=long_math, start_time=14.0, color="black"),
        ]
    )
    _, sched = AnnotationPlanner().schedule(plan, img_res, audio_duration=30.0)
    assert len(sched) == 3
    for s, orig in zip(sched, [long_mixed, long_english, long_math]):
        # Content preserved (only spaces replaced by newlines)
        assert s.instruction.content.replace("\n", " ") == orig
        assert "\n" in s.instruction.content
        rw, _ = measure_handwriting_text(s.instruction.content, s.font_scale)
        assert s.x + rw <= 1920, f"Annotation '{s.instruction.id}' overflows 1920px: {s.x} + {rw}"


def test_context_aware_calculation_column_routing() -> None:
    """Initial givens/formulas use left column; solving steps stay in right column even if type='label'."""
    img_res = ImageAnalysisResult(image_path="x.png", width=1400, height=420, full_text="test")
    plan = AnnotationPlan(
        annotations=[
            AnnotationInstruction(id="g1", type="label", action="draw", content="s = 6t² - t³", start_time=5.0, color="green"),
            AnnotationInstruction(id="f1", type="formula", action="draw", content="v = ds/dt", start_time=10.0, color="blue"),
            AnnotationInstruction(id="c1", type="calculation", action="draw", content="3t(4 - t) = 0", start_time=20.0, color="black"),
            AnnotationInstruction(id="r1", type="label", action="draw", content="t = 0", start_time=25.0, color="black"),
            AnnotationInstruction(id="r2", type="label", action="draw", content="t - 4 = 0", start_time=30.0, color="black"),
            AnnotationInstruction(id="a1", type="calculation", action="draw", content="t = 4 s", start_time=35.0, color="red"),
        ]
    )
    _, sched = AnnotationPlanner().schedule(plan, img_res, audio_duration=45.0)
    by_id = {s.instruction.id: s for s in sched}
    assert by_id["g1"].x < 500
    assert by_id["f1"].x < 500
    # Solving steps r1 and r2 must remain in right column alongside c1 and a1
    assert by_id["c1"].x >= 900
    assert by_id["r1"].x >= 900
    assert by_id["r2"].x >= 900
    assert by_id["a1"].x >= 900


def test_concise_proof_explanations_retained_while_subtitles_blocked() -> None:
    """Important proof explanations (<=10 words) are retained; verbose conversational subtitles (>10 words) are dropped."""
    plan = AnnotationPlan(
        annotations=[
            AnnotationInstruction(id="p1", type="text", action="draw", content="Assume 3 + 2√5 is rational", start_time=2.0, color="black"),
            AnnotationInstruction(id="p2", type="text", action="draw", content="Contradiction: √5 is irrational", start_time=6.0, color="red"),
            AnnotationInstruction(
                id="sub",
                type="text",
                action="draw",
                content="Hello everyone today we are going to solve this very interesting problem together",
                start_time=10.0,
                color="black",
            ),
        ]
    )
    cleaned, _ = AnnotationPlanValidator(audio_duration=20.0).validate(plan)
    assert [a.id for a in cleaned.annotations] == ["p1", "p2"]


def test_minimum_highlight_visibility_two_seconds() -> None:
    """Highlights must remain visible for at least 2.0s when audio_duration permits, and never exceed audio_duration."""
    img_res = ImageAnalysisResult(
        image_path="x.png",
        width=1400,
        height=420,
        full_text="(B) 4",
        elements=[
            OCRTextElement(id="o1", text="(B) 4", bbox=BoundingBox(x=100, y=100, width=80, height=30), element_type="text")
        ],
    )
    plan = AnnotationPlan(
        annotations=[
            AnnotationInstruction(id="h_short", type="highlight", action="highlight", target="(B) 4", content="(B) 4", start_time=10.0, end_time=11.1, color="yellow"),
            AnnotationInstruction(id="h_end", type="highlight", action="highlight", target="(B) 4", content="(B) 4", start_time=19.0, end_time=19.5, color="yellow"),
        ]
    )
    _, sched = AnnotationPlanner().schedule(plan, img_res, audio_duration=20.0)
    assert len(sched) == 2
    # h_short extended to at least draw_start + 2.0
    assert sched[0].visible_until - sched[0].draw_start >= 2.0 - 0.01
    # h_end clamped to audio_duration (20.0)
    assert sched[1].visible_until == pytest.approx(20.0, abs=0.01)


def test_highlight_matches_compact_handwritten_ocr_and_unique_numeric_fallback() -> None:
    """Highlights must match whitespace-compressed handwritten OCR ('3+2√5=') and noisy OCR
    via unique numeric fallback, while still rejecting unrelated/missing targets."""
    from annotation.matcher import match_highlight_target

    elems = [
        OCRTextElement(
            id="ocr_009",
            text="3+2√5=",
            bbox=BoundingBox(x=121, y=171, width=171, height=28),
            element_type="formula",
        ),
        OCRTextElement(
            id="ocr_noisy",
            text="garbled_99_xyz",
            bbox=BoundingBox(x=300, y=220, width=140, height=30),
            element_type="text",
        ),
    ]
    # Compact match on '3+2√5='
    box = match_highlight_target("3 + 2√5", "3 + 2√5", elems)
    assert box is not None and box[1] == 171

    # Unique numeric fallback on noisy OCR
    box_noisy = match_highlight_target("99 m/s", None, elems)
    assert box_noisy == (300, 220, 140, 30)

    # Non-existent number still returns None (never highlights unrelated region)
    assert match_highlight_target("42 kg", None, elems) is None


def test_handwriting_supports_therefore_since_infinity_glyphs() -> None:
    """'∴', '∵', and '∞' must have dedicated strokes, not 5-point fallback boxes."""
    from annotation.handwriting import _GLYPH_STROKES, HandwritingRenderer
    from annotation.planner import ScheduledAnnotation

    for ch in ("∴", "∵", "∞"):
        assert ch in _GLYPH_STROKES

    sched = ScheduledAnnotation(
        instruction=AnnotationInstruction(
            id="sym_1", type="text", action="draw", content="∴ x → ∞", start_time=1.0, color="red"
        ),
        x=100, y=400, width=300, height=60, draw_start=1.0, draw_end=2.5, font_scale=1.35,
    )
    strokes, _ = HandwritingRenderer()._build_text_strokes(sched)
    assert len(strokes) >= 6


def test_wrapping_keeps_math_expressions_together_and_scales_to_1_10_first() -> None:
    """'3 + 2√5' and 'a / b' must not split across lines, and lines that fit at font_scale>=1.10 stay single-line."""
    img_res = ImageAnalysisResult(image_path="x.png", width=1400, height=420, full_text="test")
    plan = AnnotationPlan(
        annotations=[
            AnnotationInstruction(
                id="p_conc", type="calculation", action="draw", content="∴ 3 + 2√5 is irrational", start_time=2.0, color="red"
            ),
            AnnotationInstruction(
                id="p_assume", type="label", action="draw", content="Let us assume that 3 + 2√5 is rational.", start_time=8.0, color="green"
            ),
        ]
    )
    _, sched = AnnotationPlanner().schedule(plan, img_res, audio_duration=20.0)
    by_id = {s.instruction.id: s for s in sched}
    # '∴ 3 + 2√5 is irrational' fits on 1 line when scaled gently (>= 1.10)
    assert "\n" not in by_id["p_conc"].instruction.content
    assert by_id["p_conc"].font_scale >= 1.10
    # Even if 'Let us assume that 3 + 2√5 is rational.' wraps, '3 + 2√5' stays together
    for line in by_id["p_assume"].instruction.content.split("\n"):
        assert not line.strip().endswith("+")
        assert not line.strip().startswith("+")


def test_mpeg_audio_upload_validation_and_pipeline(tmp_path: Path) -> None:
    """Verify .mpeg is accepted by Streamlit uploader, validated, prepared for Deepgram, and muxed to MP4."""
    import subprocess
    import streamlit.elements.widgets.file_uploader as fu
    from audio_processor.transcriber import AudioTranscriber
    from config import SUPPORTED_AUDIO_EXTENSIONS, get_ffmpeg_binary

    assert ".mpeg" in SUPPORTED_AUDIO_EXTENSIONS
    norm = fu.normalize_upload_file_type(["audio/*", "mp3", "wav", "m4a", "ogg", "flac", "aac", "mpeg"])
    assert ".mpeg" in norm and "audio/*" in norm

    demo_img, demo_aud = ensure_demo_assets()
    ffmpeg = get_ffmpeg_binary()

    # 1. True MPEG-PS (.mpeg container with mp2 codec) -> transcoded to WAV for Deepgram, original kept for video
    mpeg_ps = tmp_path / "sample_ps.mpeg"
    subprocess.run(
        [ffmpeg, "-y", "-i", str(demo_aud), "-f", "mpeg", "-c:a", "mp2", str(mpeg_ps)],
        check=True, capture_output=True,
    )
    dur = validate_audio(mpeg_ps)
    assert dur > 1.0
    raw_bytes, mime = AudioTranscriber._prepare_audio_for_deepgram(mpeg_ps)
    assert mime == "audio/wav"
    assert raw_bytes[:4] == b"RIFF"

    # 2. MP3-encoded .mpeg -> passed directly as audio/mpeg without re-encoding
    mpeg_mp3 = tmp_path / "sample_mp3.mpeg"
    subprocess.run(
        [ffmpeg, "-y", "-i", str(demo_aud), "-f", "mp3", "-c:a", "libmp3lame", str(mpeg_mp3)],
        check=True, capture_output=True,
    )
    _, mime2 = AudioTranscriber._prepare_audio_for_deepgram(mpeg_mp3)
    assert mime2 == "audio/mpeg"

    # 3. End-to-end pipeline muxes original .mpeg audio into verified MP4
    out_mp4 = tmp_path / "mpeg_out.mp4"
    res = run_pipeline(
        image_path=demo_img,
        audio_path=mpeg_ps,
        output_video_path=out_mp4,
        transcript_path=tmp_path / "tr.json",
        plan_path=tmp_path / "pl.json",
        override_transcript=TranscriptResult(
            audio_path=str(mpeg_ps), duration=dur, full_transcript="test", transcription=[WordTimestamp(word="test", start=0.5, end=1.0)]
        ),
        override_plan=AnnotationPlan(annotations=[]),
    )
    assert res.verified is True
    assert out_mp4.exists() and out_mp4.stat().st_size > 10_000


def test_handwriting_renders_sqrt_symbol_and_extended_overbar() -> None:
    """sqrt(25), sqrt(x), and sqrt(a^2 + b^2) must render √ + extended overbar, not literal 'sqrt'."""
    from annotation.handwriting import HandwritingRenderer, _normalize_math_text
    from annotation.planner import ScheduledAnnotation

    assert _normalize_math_text("sqrt(25)") == "√25"
    assert _normalize_math_text("sqrt(x)") == "√x"
    assert _normalize_math_text("sqrt(a^2 + b^2)") == "√(a² + b²)"

    renderer = HandwritingRenderer()
    for idx, expr in enumerate(("sqrt(25)", "sqrt(x)", "sqrt(a^2 + b^2)")):
        sched = ScheduledAnnotation(
            instruction=AnnotationInstruction(
                id=f"sqrt_{idx}", type="formula", action="draw", content=expr, start_time=1.0, color="blue"
            ),
            x=80,
            y=120,
            width=400,
            height=70,
            draw_start=1.0,
            draw_end=3.0,
            font_scale=1.35,
        )
        strokes, bbox = renderer._build_text_strokes(sched)
        # Stroke 0 is '√', Stroke 1 is the extended vinculum bar spanning well past '√'
        assert len(strokes) >= 3
        radical_max_x = max(pt[0] for pt in strokes[0])
        bar_max_x = max(pt[0] for pt in strokes[1])
        assert bar_max_x > radical_max_x + 25, f"Overbar did not extend over '{expr}'"
        assert bbox[2] >= bar_max_x


def test_highlight_existing_equation_and_complete_mcq_option() -> None:
    """Case 1: Existing Unicode equation matches OCR; Case 2: MCQ option highlights full label+text (3 or 5 options)."""
    from annotation.matcher import find_matching_mcq_option, match_highlight_target

    elems = [
        OCRTextElement(
            id="ocr_eq",
            text="(at t= 0) is given by s= 6t2- t3.",
            bbox=BoundingBox(x=33, y=173, width=759, height=81),
            element_type="formula",
        ),
        OCRTextElement(id="opt_a", text="(A) 2", bbox=BoundingBox(x=30, y=470, width=126, height=70), element_type="label"),
        OCRTextElement(id="opt_b", text="(B) 4", bbox=BoundingBox(x=30, y=555, width=126, height=74), element_type="label"),
        OCRTextElement(id="opt_c", text="(C) 6", bbox=BoundingBox(x=30, y=640, width=126, height=70), element_type="label"),
    ]

    # Case 1: Unicode equation 's = 6t² - t³' matches OCR 's= 6t2- t3.'
    eq_box = match_highlight_target("s = 6t² - t³", "s = 6t² - t³", elems)
    assert eq_box is not None and eq_box[2] > 150

    # Case 2: Complete MCQ option box (126px wide, includes '(B)' + '4') even when queried by '4' or 'Option B'
    assert match_highlight_target("Option B", "4", elems) == (30, 555, 126, 74)
    assert match_highlight_target("4", None, elems) == (30, 555, 126, 74)
    assert find_matching_mcq_option("t = 4 s", elems).id == "opt_b"

    # Planner auto-highlights complete MCQ option when final answer 't = 4 s' is scheduled without an explicit highlight
    img_res = ImageAnalysisResult(image_path="x.png", width=1400, height=900, full_text="...", elements=elems)
    plan = AnnotationPlan(
        annotations=[
            AnnotationInstruction(id="final_ans", type="calculation", action="draw", content="t = 4 s", start_time=10.0, color="red")
        ]
    )
    _, sched = AnnotationPlanner().schedule(plan, img_res, audio_duration=20.0)
    hls = [s for s in sched if s.instruction.action == "highlight"]
    assert len(hls) == 1
    assert hls[0].instruction.content == "(B) 4"
    assert hls[0].visible_until - hls[0].draw_start >= 2.0 - 0.01
