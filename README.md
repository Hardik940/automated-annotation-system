# Automated Annotation System

An AI-powered 5-stage pipeline that converts a static educational question image and a teacher's audio explanation into a synchronized, progressively handwritten 1080p MP4 whiteboard video.

## Architecture (5 Stages)

1. **Stage 1 — Input Analysis (`image_analyzer/`)**: Validates image/audio inputs, runs RapidOCR with sub-token bounding-box refinement, detects non-text diagram regions, and caches image analysis.
2. **Stage 2 — Audio Understanding (`audio_processor/`)**: Uses Deepgram Nova-3 (`deepgram-sdk`) for pre-recorded speech-to-text with word-level timestamps (`output/transcript.json`).
3. **Stage 3 — AI Reasoning & Validation (`reasoning_engine/`)**: Uses Google Gemini Flash (`google-genai`) in a single structured JSON call to generate selective whiteboard annotations (no subtitles), then validates bounds, duplicates, anti-subtitle rules, state, and SymPy arithmetic consistency.
4. **Stage 4 — Annotation Engine (`annotation/`)**: Manages live board state (`AnnotationStateManager`), schedules collision-free 1920×1080 coordinates with `ANNOTATION_LEAD_TIME=0.4`s (`AnnotationPlanner`), and renders stroke-by-stroke classroom handwriting + smooth highlights (`HandwritingRenderer`).
5. **Stage 5 — Video Rendering (`video_generator/`)**: Pipes 30 FPS BGR24 frames directly to FFmpeg (`libx264` + `aac`) with static-layer frame caching and verifies the output MP4 (`output/final_annotated_video.mp4`).

## Setup

1. Activate the Python 3.12 virtual environment:
   ```bash
   source .venv/bin/activate
   ```
2. Add your two API keys to `.env`:
   ```env
   DEEPGRAM_API_KEY=your_actual_deepgram_key
   GEMINI_API_KEY=your_actual_gemini_key
   DEEPGRAM_MODEL=nova-3
   GEMINI_MODEL=gemini-3.6-flash
   TRANSCRIPTION_LANGUAGE=multi
   ANNOTATION_LEAD_TIME=0.4
   ```
3. Verify API connectivity:
   ```bash
   .venv/bin/python main.py --check-apis
   ```

## Running the Application

- **Streamlit Web UI**:
  ```bash
  .venv/bin/streamlit run app.py
  ```
- **CLI (with your own files)**:
  ```bash
  .venv/bin/python main.py --image path/to/question.png --audio path/to/teacher.mp3
  ```
- **CLI (with generated kinematics demo inputs)**:
  ```bash
  .venv/bin/python main.py --demo
  ```

## Running Tests

```bash
.venv/bin/pytest -v
```
