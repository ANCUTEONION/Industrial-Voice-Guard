"""Abstract ASR backend interface and result dataclass."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Protocol, runtime_checkable


@dataclass
class ASRResult:
    """Standardized ASR output across backends."""

    text: str
    has_punctuation: bool
    language: Optional[str] = None
    logprob_mean: float = 0.0
    inference_ms: float = 0.0
    backend_name: str = ""
    extras: dict = field(default_factory=dict)


@runtime_checkable
class ASRBackend(Protocol):
    """Common interface every ASR backend must implement."""

    name: str

    def transcribe(self, audio_path: str) -> ASRResult:
        """Transcribe a single audio file to ASRResult."""
        ...

    def transcribe_batch(self, audio_paths: List[str]) -> List[ASRResult]:
        """Transcribe a list of audio files; default loops over transcribe."""
        ...