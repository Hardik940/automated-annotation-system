"""AnnotateAI — Streamlit web interface for the Automated Annotation System."""

from __future__ import annotations

import json
from pathlib import Path

import streamlit as st

from config import (
    INPUT_DIR,
    get_deepgram_api_key,
    get_gemini_api_key,
    is_api_key_configured,
)
from main import run_pipeline

st.set_page_config(
    page_title="AnnotateAI — Whiteboard Video Studio",
    layout="wide",
    initial_sidebar_state="expanded",
)

_CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
}

/* Main Neutral Canvas */
.stApp {
    background-color: #ECEEF2;
    color: #0F172A;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1220px;
}

/* Selective Dark Anchor Sidebar */
section[data-testid="stSidebar"] {
    background-color: #182032;
    border-right: 1px solid #253047;
}

section[data-testid="stSidebar"] * {
    color: #E2E8F0;
}

section[data-testid="stSidebar"] .sidebar-brand {
    font-size: 1.35rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    color: #F8FAFC;
    margin-bottom: 0.2rem;
}

section[data-testid="stSidebar"] .sidebar-sub {
    font-size: 0.82rem;
    color: #94A3B8;
    margin-bottom: 1.5rem;
    line-height: 1.45;
}

section[data-testid="stSidebar"] .sidebar-section {
    font-size: 0.72rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: #94A3B8;
    margin-top: 1.25rem;
    margin-bottom: 0.6rem;
}

section[data-testid="stSidebar"] .status-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 0.55rem 0.75rem;
    background-color: #202A40;
    border: 1px solid #2C3854;
    border-radius: 8px;
    margin-bottom: 0.45rem;
    font-size: 0.85rem;
}

.dot-ok {
    color: #4ADE80;
    font-weight: 600;
    font-size: 0.8rem;
}

.dot-miss {
    color: #FBBF24;
    font-weight: 600;
    font-size: 0.8rem;
}

section[data-testid="stSidebar"] .stage-list {
    list-style: none;
    padding: 0;
    margin: 0;
    font-size: 0.82rem;
    color: #CBD5E1;
}

section[data-testid="stSidebar"] .stage-list li {
    padding: 0.32rem 0;
    border-bottom: 1px solid #222D45;
}

section[data-testid="stSidebar"] .stage-list li:last-child {
    border-bottom: none;
}

/* Header Strip */
.header-strip {
    display: flex;
    justify-content: space-between;
    align-items: flex-end;
    padding-bottom: 1.1rem;
    margin-bottom: 1.4rem;
    border-bottom: 1px solid #D8DCE3;
}

.header-title {
    font-size: 1.75rem;
    font-weight: 700;
    letter-spacing: -0.025em;
    color: #0F172A;
    margin: 0;
}

.header-subtitle {
    font-size: 0.94rem;
    color: #475569;
    margin-top: 0.25rem;
}

.mode-pill {
    font-size: 0.78rem;
    font-weight: 600;
    padding: 0.35rem 0.8rem;
    border-radius: 999px;
    background-color: #E2E6F3;
    color: #3747A3;
    border: 1px solid #C7D0EB;
    white-space: nowrap;
}

/* Elevated Surface Cards */
div[data-testid="stVerticalBlockBorderWrapper"] {
    background-color: #F7F8FA;
    border: 1px solid #D8DCE3 !important;
    border-radius: 12px !important;
    box-shadow: 0 2px 8px rgba(15, 23, 42, 0.05);
    padding: 0.35rem 0.5rem;
}

.card-label {
    font-size: 0.76rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: #64748B;
    margin-bottom: 0.15rem;
}

.card-heading {
    font-size: 1.05rem;
    font-weight: 600;
    color: #0F172A;
    margin-bottom: 0.75rem;
}

.file-meta {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.8rem;
    color: #334155;
    background-color: #E4E7ED;
    padding: 0.35rem 0.6rem;
    border-radius: 6px;
    margin-top: 0.45rem;
    display: inline-block;
}

/* File Uploader Recessed Surface */
section[data-testid="stFileUploaderDropzone"] {
    background-color: #E4E7ED;
    border: 1px dashed #B8C0CE;
    border-radius: 10px;
}

/* Primary Action Button */
div.stButton > button[kind="primary"] {
    background-color: #4355B9;
    border: 1px solid #3747A3;
    color: #FFFFFF;
    font-weight: 600;
    border-radius: 9px;
    padding: 0.6rem 1.35rem;
    transition: background-color 0.15s ease, box-shadow 0.15s ease;
}

div.stButton > button[kind="primary"]:hover:not(:disabled) {
    background-color: #3747A3;
    box-shadow: 0 3px 10px rgba(67, 85, 185, 0.25);
}

div.stButton > button[kind="primary"]:disabled {
    background-color: #CBD5E1;
    border-color: #CBD5E1;
    color: #64748B;
}

/* Tabs */
button[data-baseweb="tab"] {
    font-weight: 600;
    font-size: 0.9rem;
    color: #475569;
}

button[data-baseweb="tab"][aria-selected="true"] {
    color: #4355B9 !important;
}

.readiness-bar {
    font-size: 0.88rem;
    color: #334155;
    padding: 0.6rem 0.85rem;
    border-radius: 8px;
    background-color: #E4E7ED;
    border-left: 3px solid #4355B9;
}

.readiness-warn {
    font-size: 0.88rem;
    color: #92400E;
    padding: 0.6rem 0.85rem;
    border-radius: 8px;
    background-color: #FEF3C7;
    border-left: 3px solid #B45309;
}

.timing-strip {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.78rem;
    color: #475569;
    background-color: #ECEEF2;
    padding: 0.55rem 0.8rem;
    border-radius: 8px;
    border: 1px solid #D8DCE3;
    margin-top: 0.65rem;
}
</style>
"""
st.markdown(_CUSTOM_CSS, unsafe_allow_html=True)

dg_ok = is_api_key_configured(get_deepgram_api_key())
gm_ok = is_api_key_configured(get_gemini_api_key())

with st.sidebar:
    st.markdown('<div class="sidebar-brand">AnnotateAI</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sidebar-sub">Synchronized educational whiteboard video generation from question images and teacher narration.</div>',
        unsafe_allow_html=True,
    )

    st.markdown('<div class="sidebar-section">Provider Status</div>', unsafe_allow_html=True)
    st.markdown(
        f"""
        <div class="status-row">
            <span>Deepgram STT</span>
            <span class="{'dot-ok' if dg_ok else 'dot-miss'}">{'Connected' if dg_ok else 'Missing Key'}</span>
        </div>
        <div class="status-row">
            <span>Gemini Reasoning</span>
            <span class="{'dot-ok' if gm_ok else 'dot-miss'}">{'Connected' if gm_ok else 'Missing Key'}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if not (dg_ok and gm_ok):
        st.warning("Add `DEEPGRAM_API_KEY` and `GEMINI_API_KEY` to `.env` to run live processing.")

    st.markdown('<div class="sidebar-section">Pipeline Architecture</div>', unsafe_allow_html=True)
    st.markdown(
        """
        <ul class="stage-list">
            <li>1. OCR &amp; Layout Analysis</li>
            <li>2. Word-Level Speech Timing</li>
            <li>3. Selective AI Reasoning</li>
            <li>4. Handwriting &amp; Sync Planner</li>
            <li>5. 1080p H.264/AAC Render</li>
        </ul>
        """,
        unsafe_allow_html=True,
    )

st.markdown(
    """
    <div class="header-strip">
        <div>
            <div class="header-title">AnnotateAI Studio</div>
            <div class="header-subtitle">Upload a question image and teacher narration to generate a synchronized 1080p whiteboard video.</div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

col1, col2 = st.columns(2, gap="large")
image_path: Path | None = None
audio_path: Path | None = None

with col1:
    with st.container(border=True):
        st.markdown('<div class="card-label">Step 1</div><div class="card-heading">Question Image</div>', unsafe_allow_html=True)
        img_file = st.file_uploader(
            "Upload Question Image (PNG, JPG, JPEG)",
            type=["png", "jpg", "jpeg"],
            label_visibility="collapsed",
        )
        if img_file is not None:
            image_path = INPUT_DIR / f"user_{img_file.name}"
            image_path.write_bytes(img_file.getvalue())
            st.image(str(image_path), use_container_width=True)
            st.markdown(f'<div class="file-meta">{img_file.name}</div>', unsafe_allow_html=True)
        else:
            st.caption("Supported formats: PNG, JPG, JPEG.")

with col2:
    with st.container(border=True):
        st.markdown('<div class="card-label">Step 2</div><div class="card-heading">Teacher Narration</div>', unsafe_allow_html=True)
        aud_file = st.file_uploader(
            "Upload Teacher Audio (MP3, WAV, M4A, OGG, MPEG)",
            type=["audio/*", "mp3", "wav", "m4a", "ogg", "flac", "aac", "mpeg"],
            label_visibility="collapsed",
        )
        if aud_file is not None:
            audio_path = INPUT_DIR / f"user_{aud_file.name}"
            audio_path.write_bytes(aud_file.getvalue())
            st.audio(str(audio_path))
            st.markdown(f'<div class="file-meta">{aud_file.name}</div>', unsafe_allow_html=True)
        else:
            st.caption("Supported formats: MP3, WAV, M4A, OGG, FLAC, AAC, MPEG.")

st.write("")
action_left, action_right = st.columns([3, 1], vertical_alignment="center")
with action_left:
    if image_path is not None and audio_path is not None:
        st.markdown(
            f'<div class="readiness-bar">Ready to process: <strong>{image_path.name}</strong> + <strong>{audio_path.name}</strong></div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<div class="readiness-warn">Select both a question image and a teacher audio file to enable generation.</div>',
            unsafe_allow_html=True,
        )

with action_right:
    run_clicked = st.button(
        "Generate Annotated Video",
        type="primary",
        use_container_width=True,
        disabled=(image_path is None or audio_path is None),
    )

if run_clicked:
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
                "total_time": result.total_time,
                "annotation_count": result.annotation_count,
                "stage_times": result.stage_times,
            }
            st.success(
                f"Completed in {result.total_time:.2f}s ({result.annotation_count} synchronized annotations)."
            )
        except Exception as exc:
            st.error(f"Pipeline failed: {exc}")

st.write("")
with st.container(border=True):
    tab_video, tab_transcript, tab_plan = st.tabs(["Final Video", "Transcript", "Annotation Plan"])
    last_run = st.session_state.get("last_run")

    with tab_video:
        if last_run and Path(last_run["video_path"]).exists():
            st.caption(f"Output generated for `{last_run['image_name']}` + `{last_run['audio_name']}`")
            video_bytes = Path(last_run["video_path"]).read_bytes()
            st.video(video_bytes)
            dl_col, time_col = st.columns([1, 2], vertical_alignment="center")
            with dl_col:
                st.download_button(
                    label="Download MP4",
                    data=video_bytes,
                    file_name="final_annotated_video.mp4",
                    mime="video/mp4",
                    use_container_width=True,
                )
            with time_col:
                times = last_run.get("stage_times") or {}
                if times:
                    summary = " | ".join(f"{k.replace('stage_', 'S')}: {v:.2f}s" for k, v in times.items())
                    st.markdown(f'<div class="timing-strip">{summary}</div>', unsafe_allow_html=True)
        else:
            st.caption("Upload a question image and teacher audio above, then click **Generate Annotated Video**.")

    with tab_transcript:
        if last_run and Path(last_run["transcript_path"]).exists():
            tr_data = json.loads(Path(last_run["transcript_path"]).read_text(encoding="utf-8"))
            st.write(tr_data.get("full_transcript", ""))
            with st.expander("Word-Level Timestamps JSON"):
                st.json(tr_data)
        else:
            st.caption("No transcript generated for the current session yet.")

    with tab_plan:
        if last_run and Path(last_run["plan_path"]).exists():
            pl_data = json.loads(Path(last_run["plan_path"]).read_text(encoding="utf-8"))
            anns = pl_data.get("annotations", [])
            if anns:
                rows = [
                    {
                        "ID": a.get("id"),
                        "Type": a.get("type"),
                        "Lifecycle": a.get("lifecycle"),
                        "Content": a.get("content"),
                        "Start (s)": a.get("start_time"),
                        "Color": a.get("color"),
                    }
                    for a in anns
                ]
                st.dataframe(rows, use_container_width=True, hide_index=True)
            with st.expander("Raw Annotation Plan JSON"):
                st.json(pl_data)
        else:
            st.caption("No annotation plan generated for the current session yet.")
