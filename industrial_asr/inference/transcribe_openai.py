"""OpenAI Whisper baseline transcription."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from industrial_asr.inference.postprocess import load_term_map, normalize_text


class OpenAIWhisperTranscriber:
    """Transcribe audio with OpenAI Whisper and normalize industrial terms."""

    def __init__(
        self,
        model_name: str,
        device: str,
        language: str,
        initial_prompt: str,
        terms_path: str | Path,
    ) -> None:
        import whisper

        self.model = whisper.load_model(model_name, device=device)
        self.language = language
        self.initial_prompt = initial_prompt
        self.term_map = load_term_map(terms_path)

    def transcribe(self, audio_path: str | Path) -> dict[str, Any]:
        start = time.perf_counter()
        result = self.model.transcribe(
            str(audio_path),
            language=self.language,
            initial_prompt=self.initial_prompt,
        )
        process_seconds = time.perf_counter() - start

        raw_prediction = result["text"].strip()
        prediction = normalize_text(raw_prediction, self.term_map)
        return {
            "audio": str(audio_path),
            "raw_prediction": raw_prediction,
            "prediction": prediction,
            "process_seconds": process_seconds,
        }
