"""Stage 2: Deepgram Nova-3 pre-recorded speech-to-text with word-level timestamps."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

from deepgram import DeepgramClient

from config import (
    TRANSCRIPT_OUTPUT_PATH,
    get_deepgram_api_key,
    get_deepgram_model,
    get_transcription_language,
    is_api_key_configured,
)
from image_analyzer.image_parser import validate_audio
from schemas import TranscriptResult, WordTimestamp

logger = logging.getLogger("automated_annotation.transcriber")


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
            audio_bytes = path.read_bytes()

            kwargs: Dict[str, Any] = {
                "request": audio_bytes,
                "model": self.model,
                "smart_format": True,
                "punctuate": True,
                "numerals": True,
            }
            if self.language and self.language.lower() != "auto":
                kwargs["language"] = self.language
            else:
                kwargs["detect_language"] = True

            response = client.listen.v1.media.transcribe_file(**kwargs)
        except Exception as exc:
            raise TranscriptionError(f"Deepgram transcription failed: {exc}") from exc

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
    def load_transcript(json_path: str | Path = TRANSCRIPT_OUTPUT_PATH) -> TranscriptResult:
        """Load an existing transcript JSON file."""
        data = json.loads(Path(json_path).read_text(encoding="utf-8"))
        return TranscriptResult(**data)
