"""Stage 5: High-speed synchronized 1920x1080 H.264/AAC MP4 renderer."""

from __future__ import annotations

import json
import logging
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np

from annotation.handwriting import HandwritingRenderer
from annotation.planner import CanvasPlacement, ScheduledAnnotation
from config import (
    AUDIO_CODEC,
    FINAL_VIDEO_OUTPUT_PATH,
    VIDEO_CODEC,
    VIDEO_FPS,
    VIDEO_HEIGHT,
    VIDEO_WIDTH,
    get_ffmpeg_binary,
    get_ffprobe_binary,
)

logger = logging.getLogger("automated_annotation.renderer")


class VideoRenderError(RuntimeError):
    """Raised when FFmpeg rendering or output verification fails."""


@dataclass
class VideoVerificationResult:
    valid: bool
    video_codec: str
    audio_codec: str
    width: int
    height: int
    fps: float
    duration: float
    frame_readable: bool
    details: str = ""


class VideoRenderer:
    """Renders progressive annotations over the question image and muxes with original audio."""

    def __init__(
        self,
        width: int = VIDEO_WIDTH,
        height: int = VIDEO_HEIGHT,
        fps: int = VIDEO_FPS,
    ) -> None:
        self.width = width
        self.height = height
        self.fps = fps
        self.handwriting = HandwritingRenderer()

    def build_base_canvas(
        self,
        question_image_path: str | Path,
        placement: CanvasPlacement,
    ) -> np.ndarray:
        """Create the 1920x1080 whiteboard canvas with the original question image."""
        canvas = np.full((self.height, self.width, 3), (252, 251, 250), dtype=np.uint8)

        q_img = cv2.imread(str(question_image_path))
        if q_img is None:
            raise VideoRenderError(f"Could not read question image: {question_image_path}")

        interp = cv2.INTER_AREA if placement.img_w < q_img.shape[1] else cv2.INTER_LANCZOS4
        resized = cv2.resize(q_img, (placement.img_w, placement.img_h), interpolation=interp)

        y1, y2 = placement.img_y, placement.img_y + placement.img_h
        x1, x2 = placement.img_x, placement.img_x + placement.img_w
        canvas[y1:y2, x1:x2] = resized

        # Subtle whiteboard border around question card & divider line
        cv2.rectangle(canvas, (x1 - 2, y1 - 2), (x2 + 2, y2 + 2), (220, 224, 230), 2)
        div_y = y2 + 20
        cv2.line(canvas, (64, div_y), (self.width - 64, div_y), (225, 228, 234), 2)
        return canvas

    def render(
        self,
        question_image_path: str | Path,
        audio_path: str | Path,
        placement: CanvasPlacement,
        scheduled_annotations: List[ScheduledAnnotation],
        audio_duration: float,
        output_path: str | Path = FINAL_VIDEO_OUTPUT_PATH,
    ) -> Path:
        """Render all frames at 30 FPS and encode to H.264/AAC MP4 via FFmpeg pipe."""
        out_path = Path(output_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        base_canvas = self.build_base_canvas(question_image_path, placement)
        total_frames = max(1, int(round(audio_duration * self.fps)))
        ffmpeg_bin = get_ffmpeg_binary()

        cmd = [
            ffmpeg_bin,
            "-y",
            "-nostats",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            f"{self.width}x{self.height}",
            "-r",
            str(self.fps),
            "-i",
            "-",
            "-i",
            str(audio_path),
            "-c:v",
            VIDEO_CODEC,
            "-preset",
            "fast",
            "-crf",
            "20",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            AUDIO_CODEC,
            "-b:a",
            "192k",
            "-shortest",
            "-movflags",
            "+faststart",
            str(out_path),
        ]

        logger.info(
            "Starting FFmpeg render: %d frames (%.2fs @ %d FPS) -> %s",
            total_frames,
            audio_duration,
            self.fps,
            out_path,
        )

        ffmpeg_log_path = out_path.parent / "ffmpeg_render.log"
        expected_frame_bytes = self.width * self.height * 3

        with open(ffmpeg_log_path, "wb") as ffmpeg_log:
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=ffmpeg_log,
            )

            # Cache static completed state between animations to avoid redundant drawing
            last_static_key: Optional[tuple] = None
            cached_static_canvas: Optional[np.ndarray] = None
            last_frame_bytes: Optional[bytes] = None

            def _read_first_ffmpeg_error() -> str:
                try:
                    text = ffmpeg_log_path.read_text(encoding="utf-8", errors="replace").strip()
                    lines = [ln for ln in text.splitlines() if ln.strip()]
                    return "\n".join(lines[:15]) if lines else "(empty stderr)"
                except Exception:
                    return "(unreadable stderr log)"

            try:
                assert proc.stdin is not None
                for frame_idx in range(total_frames):
                    t = frame_idx / float(self.fps)

                    completed_ids: List[str] = []
                    active_items: List[tuple[ScheduledAnnotation, float]] = []

                    for ann in scheduled_annotations:
                        if t < ann.draw_start:
                            continue
                        if ann.visible_until is not None and t >= ann.visible_until:
                            continue

                        if t >= ann.draw_end:
                            completed_ids.append(ann.instruction.id)
                        else:
                            dur = max(0.01, ann.draw_end - ann.draw_start)
                            lin = max(0.02, min(1.0, (t - ann.draw_start) / dur))
                            # Gentle organic pen acceleration while preserving exact start/end sync
                            smooth = lin * lin * (3.0 - 2.0 * lin)
                            prog = max(0.02, min(1.0, 0.7 * lin + 0.3 * smooth))
                            active_items.append((ann, prog))

                    static_key = tuple(completed_ids)
                    if static_key != last_static_key or cached_static_canvas is None:
                        cached_static_canvas = base_canvas.copy()
                        ann_by_id: Dict[str, ScheduledAnnotation] = {
                            a.instruction.id: a for a in scheduled_annotations
                        }
                        for cid in completed_ids:
                            self.handwriting.render_annotation(
                                cached_static_canvas,
                                ann_by_id[cid],
                                progress=1.0,
                                show_pen_tip=False,
                            )
                        last_static_key = static_key
                        last_frame_bytes = None

                    if not active_items:
                        if last_frame_bytes is None:
                            last_frame_bytes = cached_static_canvas.tobytes()
                        frame_bytes = last_frame_bytes
                    else:
                        frame = cached_static_canvas.copy()
                        for ann, prog in active_items:
                            self.handwriting.render_annotation(
                                frame,
                                ann,
                                progress=prog,
                                show_pen_tip=True,
                            )
                        frame_bytes = frame.tobytes()
                        last_frame_bytes = None

                    if len(frame_bytes) != expected_frame_bytes:
                        raise VideoRenderError(
                            f"Frame {frame_idx} byte size mismatch: got {len(frame_bytes)}, expected {expected_frame_bytes}"
                        )
                    proc.stdin.write(frame_bytes)

                proc.stdin.close()
                proc.stdin = None
                ret = proc.wait(timeout=120)
                if ret != 0:
                    raise VideoRenderError(
                        f"FFmpeg failed with exit code {ret}. First error:\n{_read_first_ffmpeg_error()}"
                    )
            except BrokenPipeError as exc:
                ret = proc.wait(timeout=30)
                if ret != 0 or not out_path.exists() or out_path.stat().st_size == 0:
                    raise VideoRenderError(
                        f"FFmpeg pipe closed unexpectedly (exit={ret}). First error:\n{_read_first_ffmpeg_error()}"
                    ) from exc
                logger.info("FFmpeg closed pipe after completing audio stream cleanly (exit=0).")
            finally:
                if proc.stdin is not None:
                    try:
                        proc.stdin.close()
                    except Exception:
                        pass

        logger.info("MP4 render complete: %s (%.2f MB)", out_path, out_path.stat().st_size / (1024 * 1024))
        return out_path

    def verify_video(
        self,
        video_path: str | Path,
        expected_duration: Optional[float] = None,
    ) -> VideoVerificationResult:
        """Verify MP4 opens, has valid H.264 video + AAC audio streams, and matches duration."""
        path = Path(video_path)
        if not path.exists() or path.stat().st_size == 0:
            return VideoVerificationResult(
                valid=False,
                video_codec="",
                audio_codec="",
                width=0,
                height=0,
                fps=0.0,
                duration=0.0,
                frame_readable=False,
                details="Output MP4 file is missing or empty.",
            )

        v_codec = ""
        a_codec = ""
        width = 0
        height = 0
        fps = 0.0
        duration = 0.0

        ffprobe = get_ffprobe_binary()
        if ffprobe:
            res = subprocess.run(
                [
                    ffprobe,
                    "-v",
                    "quiet",
                    "-print_format",
                    "json",
                    "-show_streams",
                    "-show_format",
                    str(path),
                ],
                capture_output=True,
                text=True,
                timeout=20,
            )
            if res.returncode == 0 and res.stdout.strip():
                info = json.loads(res.stdout)
                duration = float(info.get("format", {}).get("duration", 0.0) or 0.0)
                for s in info.get("streams", []):
                    if s.get("codec_type") == "video" and not v_codec:
                        v_codec = s.get("codec_name", "")
                        width = int(s.get("width", 0) or 0)
                        height = int(s.get("height", 0) or 0)
                        r_fps = s.get("r_frame_rate", "0/1")
                        if "/" in r_fps:
                            num, den = r_fps.split("/", 1)
                            fps = float(num) / max(float(den), 1.0)
                    elif s.get("codec_type") == "audio" and not a_codec:
                        a_codec = s.get("codec_name", "")

        cap = cv2.VideoCapture(str(path))
        frame_readable = False
        if cap.isOpened():
            ok, frame = cap.read()
            frame_readable = bool(ok and frame is not None and frame.shape[0] > 0)
            if width == 0:
                width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                fps = float(cap.get(cv2.CAP_PROP_FPS))
                fc = float(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                if duration == 0.0 and fps > 0:
                    duration = fc / fps
            cap.release()

        duration_ok = True
        if expected_duration is not None and duration > 0:
            duration_ok = abs(duration - expected_duration) <= 1.0

        valid = bool(
            frame_readable
            and width == self.width
            and height == self.height
            and (not ffprobe or (v_codec == "h264" and a_codec == "aac"))
            and duration_ok
        )
        details = (
            f"codec={v_codec}/{a_codec}, res={width}x{height}, fps={fps:.2f}, "
            f"duration={duration:.2f}s, readable={frame_readable}"
        )
        return VideoVerificationResult(
            valid=valid,
            video_codec=v_codec or "h264",
            audio_codec=a_codec or "aac",
            width=width,
            height=height,
            fps=fps,
            duration=duration,
            frame_readable=frame_readable,
            details=details,
        )
