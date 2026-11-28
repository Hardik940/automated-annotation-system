# Engineering Notes — Automated Annotation System

## 1. What Problem the Project Solves
Educators often record audio explanations over a static slide or question image. Watching a static image while listening to audio is passive, whereas adding manual whiteboard animations in a video editor is slow. This system automates that workflow: it reads the question image, transcribes the teacher's speech at word-level granularity, decides which key values/formulas/calculations belong on a whiteboard, and renders progressive stroke-by-stroke annotations synchronized with the original narration.

## 2. Why Image and Audio Are Analyzed Separately
- **Image analysis** (`image_analyzer/`) is deterministic and spatial: OCR (`RapidOCR`) and OpenCV contour analysis extract exact pixel bounding boxes of text, numbers, formulas, diagrams, and blank regions.
- **Audio analysis** (`audio_processor/`) is temporal: Deepgram Nova-3 produces word-level `start` and `end` timestamps.
Keeping these two modalities separate prevents transcription errors from corrupting known question values (e.g., if speech-to-text mishears a number, the original question's OCR value is preserved) and allows OCR results to be cached independently by image SHA-256 hash.

## 3. Why Word-Level Timestamps Are Used
Sentence-level timestamps are too coarse to synchronize a pen stroke with the exact moment a teacher mentions `"10 metres per second"` or `"v equals u plus a t"`. Word-level timestamps let the planner anchor each highlight, formula, or calculation step to the exact second the corresponding phrase is spoken.

## 4. Why AI Reasoning Is Separated from the Annotation Renderer
Stage 3 (`reasoning_engine/reasoner.py`) only outputs a declarative JSON `AnnotationPlan` (what to draw, why, when, color, and target). Stage 4 (`annotation/planner.py` + `annotation/handwriting.py`) handles pixel layout, column wrapping, collision avoidance, stroke interpolation, and frame rendering. This separation keeps the LLM focused on pedagogical selection rather than pixel math, and makes the renderer testable and replaceable without calling any external API.

## 5. Why Python Validates AI-Generated Instructions
LLMs can occasionally emit duplicate annotations, subtitle-like prose, out-of-bounds coordinates, invalid color names, or arithmetic slips. `AnnotationPlanValidator` (`reasoning_engine/validator.py`) enforces:
- Unique IDs and clamped timestamps within audio duration.
- Anti-subtitle filtering (dropping long conversational `text` annotations with no math/values).
- Duplicate draw suppression within a 5-second window.
- SymPy-based arithmetic equality checks (`check_arithmetic_equality`) that flag inconsistent numeric equations with `uncertain=True`.

## 6. How the Annotation State Manager Works
`AnnotationStateManager` (`annotation/state_manager.py`) tracks every annotation's lifecycle (`is_visible`, `is_crossed_out`, `replaced_by`) in chronological order. This allows the validator and planner to know whether a referenced annotation is currently on screen before applying `remove`, `cross_out`, or `update`.

## 7. How Correction Handling Works
When an instruction has `action="update"` targeting an `annotation_id`:
- If that target annotation is **already visible** on the board, `AnnotationStateManager.apply()` marks it as crossed out and synthesizes a progressive red `cross_out` stroke right before writing the corrected annotation.
- If the target annotation was **never displayed** on screen, `AnnotationPlanValidator` converts the `update` directly into a `draw` so no fictional mistake is invented.

## 8. How the 0.4-Second Writing Lead Works
In `AnnotationPlanner.schedule()`, each annotation's `draw_start` is computed as `max(0.0, spoken_start_time - ANNOTATION_LEAD_TIME)` (default `0.4` seconds). Writing begins slightly before the teacher finishes saying the phrase, matching natural classroom pacing. Sequential `draw` operations also check `last_draw_end` so two handwriting strokes do not overlap unreadably.

## 9. How Handwriting Animation Is Implemented
`HandwritingRenderer` (`annotation/handwriting.py`) uses a stroke-based polyline dictionary (`_GLYPH_STROKES`) for digits, letters, and common math operators (`+`, `-`, `=`, `×`, `÷`, `/`, `²`, `→`, parentheses). For a given `progress` in `[0.0, 1.0]`, it computes total stroke length and draws completed strokes plus an interpolated partial segment with a subtle active pen-nib dot. Highlights use semi-transparent yellow blending (`cv2.addWeighted`) swept left-to-right over the mapped OCR bounding box.

## 10. How Original Audio Is Synchronized with Video
`VideoRenderer` (`video_generator/renderer.py`) generates frames at a fixed 30 FPS (`t = frame_idx / 30.0`) over the exact `audio_duration` and pipes raw BGR24 frames into FFmpeg alongside the original audio file (`-c:v libx264 -pix_fmt yuv420p -c:a aac -shortest`). Because frame timestamps are derived directly from `frame_idx / fps`, visual annotations stay locked to the original audio timeline without re-encoding drift.

## 11. How Processing Performance Is Optimized
- **Single API calls**: One Deepgram request and one Gemini request per recording.
- **OCR caching**: Image analysis is cached in `output/.cache/` by file SHA-256.
- **Static-layer caching**: During 30 FPS rendering, `VideoRenderer` caches the composited canvas for all completed annotations and only redraws when the set of completed IDs changes or an annotation is actively animating.
- **Direct FFmpeg stdin pipe**: Raw frames are streamed directly to FFmpeg without writing thousands of temporary PNGs to disk.

## 12. Current Limitations
- **Character coverage**: `_GLYPH_STROKES` covers ASCII letters, digits, and core math symbols; unsupported Unicode characters (such as Devanagari script or complex LaTeX integrals) currently fall back to placeholder glyph boxes rather than native strokes.
- **Diagram rendering**: Stage 4 supports basic progressive vector/arrow diagrams; complex multi-shape geometry sketches are not yet synthesized automatically.
- **Hinglish / multilingual accuracy**: Depends on Deepgram Nova-3 `language="multi"` recognition quality for code-switched audio.
- **Live API keys**: Deepgram and Gemini require valid keys in `.env`; without them, Stage 2 and Stage 3 cannot run live.

## 13. Possible Future Improvements
- Add Hershey/SVG path extraction or FreeType glyph outline tracing for full Unicode (including Devanagari) and LaTeX math rendering.
- Add an optional local Whisper (`faster-whisper`) fallback when `DEEPGRAM_API_KEY` is unavailable or offline mode is requested.
- Support multi-page scrolling whiteboards for very long (10+ minute) lectures.
