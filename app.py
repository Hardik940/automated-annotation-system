"""Streamlit web interface for the Automated Annotation System."""

from __future__ import annotations

import json
from pathlib import Path

import streamlit as st

from config import (
    ANNOTATION_PLAN_OUTPUT_PATH,
    FINAL_VIDEO_OUTPUT_PATH,
    INPUT_DIR,
    TRANSCRIPT_OUTPUT_PATH,
    get_deepgram_api_key,
    get_gemini_api_key,
    is_api_key_configured,
)
from demo_assets import ensure_demo_assets
from main import run_pipeline

st.set_page_config(page_title="Automated Annotation System", layout="wide")
st.title("Automated Teacher Annotation & Video Generator")
st.caption("Converts a static question image + teacher audio into a synchronized whiteboard video.")

with st.sidebar:
    st.subheader("API Configuration Status")
    dg_ok = is_api_key_configured(get_deepgram_api_key())
    gm_ok = is_api_key_configured(get_gemini_api_key())
    st.write(f"Deepgram API: {'Configured' if dg_ok else 'Missing (.env)'}")
    st.write(f"Gemini API: {'Configured' if gm_ok else 'Missing (.env)'}")
    if not (dg_ok and gm_ok):
        st.warning("Add DEEPGRAM_API_KEY and GEMINI_API_KEY to your .env file to run live transcription & AI reasoning.")

use_demo = st.checkbox("Use generated kinematics demo inputs (explicit demo mode)", value=False)

col1, col2 = st.columns(2)
image_path: Path | None = None
audio_path: Path | None = None

if use_demo:
    demo_img, demo_aud = ensure_demo_assets()
    image_path, audio_path = demo_img, demo_aud
    with col1:
        st.image(str(demo_img), caption=f"Demo Image: {demo_img.name}", use_container_width=True)
    with col2:
        st.audio(str(demo_aud))
        st.info(f"Demo Audio: {demo_aud.name}")
else:
    with col1:
        img_file = st.file_uploader("Upload Question Image (PNG, JPG, JPEG)", type=["png", "jpg", "jpeg"])
        if img_file is not None:
            image_path = INPUT_DIR / f"user_{img_file.name}"
            image_path.write_bytes(img_file.getvalue())
            st.image(str(image_path), caption=f"Selected Image: {img_file.name}", use_container_width=True)
        else:
            st.info("Please upload a question image (PNG, JPG, or JPEG).")
    with col2:
        aud_file = st.file_uploader(
            "Upload Teacher Audio (MP3, WAV, M4A, OGG)",
            type=["mp3", "wav", "m4a", "ogg", "flac", "aac"],
        )
        if aud_file is not None:
            audio_path = INPUT_DIR / f"user_{aud_file.name}"
            audio_path.write_bytes(aud_file.getvalue())
            st.audio(str(audio_path))
            st.caption(f"Selected Audio: {aud_file.name}")
        else:
            st.info("Please upload a teacher narration audio file.")

if image_path is not None and audio_path is not None:
    st.success(f"Ready to process — Image: `{image_path.name}` | Audio: `{audio_path.name}`")
elif not use_demo:
    st.warning("Both a question image and a teacher audio file are required before processing.")

if st.button("Generate Annotated Video", type="primary", disabled=(image_path is None or audio_path is None)):
    if image_path is None or audio_path is None:
        st.error("Missing required inputs: please supply both a question image and teacher audio.")
    else:
        progress_bar = st.progress(0.0)
        status_text = st.empty()

        def _on_progress(msg: str, frac: float) -> None:
            progress_bar.progress(min(1.0, max(0.0, frac)))
            status_text.info(msg)

        try:
            result = run_pipeline(
                image_path=image_path,
                audio_path=audio_path,
                progress_callback=_on_progress,
            )
            st.session_state["last_run"] = {
                "image_name": image_path.name,
                "audio_name": audio_path.name,
                "video_path": result.video_path,
                "transcript_path": result.transcript_path,
                "plan_path": result.annotation_plan_path,
            }
            st.success(
                f"Video generated for `{image_path.name}` + `{audio_path.name}` "
                f"in {result.total_time:.2f}s ({result.annotation_count} annotations)."
            )
            st.json(result.stage_times)
        except Exception as exc:
            st.error(f"Pipeline failed: {exc}")

st.divider()
tab_video, tab_transcript, tab_plan = st.tabs(["Final Video", "Transcript", "Annotation Plan"])

last_run = st.session_state.get("last_run")

with tab_video:
    if last_run and Path(last_run["video_path"]).exists():
        st.caption(f"Output for: `{last_run['image_name']}` + `{last_run['audio_name']}`")
        video_bytes = Path(last_run["video_path"]).read_bytes()
        st.video(video_bytes)
        st.download_button(
            label="Download final_annotated_video.mp4",
            data=video_bytes,
            file_name="final_annotated_video.mp4",
            mime="video/mp4",
        )
    else:
        st.info("Upload your question image and audio above, then click 'Generate Annotated Video'.")

with tab_transcript:
    if last_run and Path(last_run["transcript_path"]).exists():
        st.json(json.loads(Path(last_run["transcript_path"]).read_text(encoding="utf-8")))
    else:
        st.info("No transcript for the current session yet.")

with tab_plan:
    if last_run and Path(last_run["plan_path"]).exists():
        st.json(json.loads(Path(last_run["plan_path"]).read_text(encoding="utf-8")))
    else:
        st.info("No annotation plan for the current session yet.")
