"""Stage 5: Synchronization, FFmpeg video rendering, and MP4 verification."""

from .renderer import VideoRenderError, VideoRenderer, VideoVerificationResult

__all__ = ["VideoRenderError", "VideoRenderer", "VideoVerificationResult"]
