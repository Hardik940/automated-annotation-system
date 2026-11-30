"""Stage 2: Deepgram Nova-3 pre-recorded speech-to-text with word-level timestamps."""

from __future__ import annotations

import json
import logging
import socket
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from deepgram import DeepgramClient

from config import (
    TRANSCRIPT_OUTPUT_PATH,
    get_deepgram_api_key,
    get_deepgram_model,
    get_ffmpeg_binary,
    get_ffprobe_binary,
    get_transcription_language,
    is_api_key_configured,
)
from image_analyzer.image_parser import validate_audio
from schemas import TranscriptResult, WordTimestamp

logger = logging.getLogger("automated_annotation.transcriber")

_DEEPGRAM_HOST = "api.deepgram.com"


_AUDIO_MIME_TYPES: Dict[str, str] = {
    ".mp3": "audio/mpeg",
    ".mpeg": "audio/mpeg",
    ".wav": "audio/wav",
    ".m4a": "audio/mp4",
    ".aac": "audio/aac",
    ".ogg": "audio/ogg",
    ".flac": "audio/flac",
    ".webm": "audio/webm",
}


class TranscriptionError(RuntimeError):
    """Raised when Deepgram transcription is not configured or fails."""


class AudioTranscriber:
    """Transcribes teacher audio using Deepgram Nova-3 with word-level timestamps."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        language: Optional[str] = None,
    ) -> None:
        self.api_key = api_key if api_key is not None else get_deepgram_api_key()
        self.model = model or get_deepgram_model()
        self.language = language or get_transcription_language()

    @staticmethod
    def _is_mp3_elementary_stream(path: Path) -> bool:
        """Check whether an .mpeg file is already a plain MP3 stream that Deepgram accepts directly."""
        ffprobe = get_ffprobe_binary()
        if not ffprobe:
            return False
        try:
            res = subprocess.run(
                [
                    ffprobe,
                    "-v",
                    "quiet",
                    "-print_format",
                    "json",
                    "-show_format",
                    "-show_streams",
                    str(path),
                ],
                capture_output=True,
                text=True,
                timeout=15,
            )
            if res.returncode != 0 or not res.stdout.strip():
                return False
            info = json.loads(res.stdout)
            fmt = str(info.get("format", {}).get("format_name", "")).lower()
            audio_codecs = [
                str(s.get("codec_name", "")).lower()
                for s in info.get("streams", [])
                if s.get("codec_type") == "audio"
            ]
            return "mp3" in fmt.split(",") and audio_codecs == ["mp3"]
        except Exception:
            return False

    @classmethod
    def _prepare_audio_for_deepgram(cls, path: Path) -> Tuple[bytes, str]:
        """Return (audio_bytes, content_type) compatible with Deepgram without mutating original file."""
        ext = path.suffix.lower()
        if ext == ".mpeg" and not cls._is_mp3_elementary_stream(path):
            ffmpeg = get_ffmpeg_binary()
            with tempfile.TemporaryDirectory() as tmpdir:
                wav_path = Path(tmpdir) / "converted.wav"
                res = subprocess.run(
                    [
                        ffmpeg,
                        "-y",
                        "-i",
                        str(path),
                        "-vn",
                        "-acodec",
                        "pcm_s16le",
                        "-ar",
                        "16000",
                        "-ac",
                        "1",
                        str(wav_path),
                    ],
                    capture_output=True,
                    text=True,
                    timeout=60,
                )
                if res.returncode != 0 or not wav_path.exists() or wav_path.stat().st_size == 0:
                    raise TranscriptionError(
                        f"FFmpeg failed to transcode .mpeg audio for transcription: {res.stderr[:300]}"
                    )
                logger.info("Transcoded .mpeg container/codec to temporary WAV for Deepgram (%s)", path.name)
                return wav_path.read_bytes(), "audio/wav"

        mime_type = _AUDIO_MIME_TYPES.get(ext, "application/octet-stream")
        return path.read_bytes(), mime_type

    def transcribe(
        self,
        audio_path: str | Path,
        output_path: str | Path = TRANSCRIPT_OUTPUT_PATH,
    ) -> TranscriptResult:
        """Transcribe pre-recorded audio and save word-level timestamps to JSON."""
        path = Path(audio_path)
        duration = validate_audio(path)

        if not is_api_key_configured(self.api_key):
            raise TranscriptionError(
                "DEEPGRAM_API_KEY is missing or still set to placeholder in .env. "
                "Please add a valid Deepgram API key to .env."
            )

        logger.info(
            "Calling Deepgram (%s, language=%s) for %.2fs audio: %s",
            self.model,
            self.language,
            duration,
            path.name,
        )

        try:
            client = DeepgramClient(api_key=self.api_key)
            audio_bytes, content_type = self._prepare_audio_for_deepgram(path)

            kwargs: Dict[str, Any] = {
                "request": audio_bytes,
                "model": self.model,
                "smart_format": True,
                "punctuate": True,
                "numerals": True,
                "request_options": {"additional_headers": {"Content-Type": content_type}},
            }
            if self.language and self.language.lower() != "auto":
                kwargs["language"] = self.language
            else:
                kwargs["detect_language"] = True

            response = client.listen.v1.media.transcribe_file(**kwargs)
        except Exception as exc:
            raise self._classify_transcription_error(exc) from exc

        raw_dict = (
            response.model_dump()
            if hasattr(response, "model_dump")
            else (response if isinstance(response, dict) else {})
        )

        words, full_text = self._extract_words(raw_dict)
        if not words:
            raise TranscriptionError(
                "Deepgram returned no word-level timestamps. Check audio clarity and format."
            )

        result = TranscriptResult(
            audio_path=str(path),
            duration=duration,
            language=self.language,
            model=self.model,
            full_transcript=full_text,
            transcription=words,
            raw_response=raw_dict,
        )

        out_path = Path(output_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(result.model_dump_json(indent=2), encoding="utf-8")
        logger.info("Saved %d word timestamps to %s", len(words), out_path)
        return result

    @staticmethod
    def _extract_words(raw: Dict[str, Any]) -> tuple[List[WordTimestamp], str]:
        results = raw.get("results") or {}
        channels = results.get("channels") or []
        if not channels:
            return [], ""
        alternatives = channels[0].get("alternatives") or []
        if not alternatives:
            return [], ""

        alt = alternatives[0]
        full_text = str(alt.get("transcript") or "").strip()
        raw_words = alt.get("words") or []

        words: List[WordTimestamp] = []
        for w in raw_words:
            token = str(w.get("punctuated_word") or w.get("word") or "").strip()
            if not token:
                continue
            start = float(w.get("start", 0.0))
            end = max(start, float(w.get("end", start)))
            conf = float(w.get("confidence", 1.0))
            words.append(
                WordTimestamp(
                    word=str(w.get("word") or token),
                    start=round(start, 3),
                    end=round(end, 3),
                    confidence=min(max(conf, 0.0), 1.0),
                    punctuated_word=token,
                )
            )
        return words, full_text

    @staticmethod
    def _classify_transcription_error(exc: Exception) -> TranscriptionError:
        """Categorize Deepgram failures safely without logging secrets."""
        chain: List[BaseException] = []
        cur: Optional[BaseException] = exc
        while cur is not None and len(chain) < 10:
            chain.append(cur)
            cur = cur.__cause__ or cur.__context__

        status = getattr(exc, "status_code", None) or getattr(getattr(exc, "response", None), "status_code", None)
        msg_lower = " | ".join(str(e).lower() for e in chain)
        exc_names = {type(e).__name__.lower() for e in chain}

        if (
            any(isinstance(e, socket.gaierror) for e in chain)
            or "nodename nor servname" in msg_lower
            or "name or service not known" in msg_lower
            or "temporary failure in name resolution" in msg_lower
        ):
            logger.error(
                "Deepgram DNS resolution failed (host=%s, exc=%s)",
                _DEEPGRAM_HOST,
                type(exc).__name__,
            )
            return TranscriptionError(
                f"Deepgram DNS resolution failed for {_DEEPGRAM_HOST}: {exc}. "
                "Check local network/DNS access."
            )

        if status in (401, 403) or "unauthorized" in msg_lower or "invalid credentials" in msg_lower:
            logger.error(
                "Deepgram authentication failed (host=%s, status=%s, exc=%s)",
                _DEEPGRAM_HOST,
                status,
                type(exc).__name__,
            )
            return TranscriptionError(
                f"Deepgram authentication failed (HTTP {status or '401/403'}): verify DEEPGRAM_API_KEY."
            )

        if (
            any(isinstance(e, (TimeoutError, ConnectionError, OSError)) for e in chain)
            or any(n in exc_names for n in ("connecterror", "timeoutexception", "connecttimeout", "readtimeout"))
        ):
            logger.error(
                "Deepgram network/connection error (host=%s, exc=%s)",
                _DEEPGRAM_HOST,
                type(exc).__name__,
            )
            return TranscriptionError(
                f"Deepgram connection error for {_DEEPGRAM_HOST}: {exc}"
            )

        logger.error(
            "Deepgram API error (host=%s, status=%s, exc=%s)",
            _DEEPGRAM_HOST,
            status,
            type(exc).__name__,
        )
        return TranscriptionError(f"Deepgram transcription failed: {exc}")

    @staticmethod
    def load_transcript(json_path: str | Path = TRANSCRIPT_OUTPUT_PATH) -> TranscriptResult:
        """Load an existing transcript JSON file."""
        data = json.loads(Path(json_path).read_text(encoding="utf-8"))
        return TranscriptResult(**data)
