"""Stage 2: Audio understanding and word-level transcription."""

from .transcriber import AudioTranscriber, TranscriptionError

__all__ = ["AudioTranscriber", "TranscriptionError"]
