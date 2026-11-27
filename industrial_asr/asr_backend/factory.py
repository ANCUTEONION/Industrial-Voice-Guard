"""Factory: build an ASR backend from a config dict."""

from __future__ import annotations

from typing import Any, Dict

from industrial_asr.asr_backend.base import ASRBackend
from industrial_asr.asr_backend.paraformer_backend import ParaformerBackend
from industrial_asr.asr_backend.sensevoice_backend import SenseVoiceBackend
from industrial_asr.asr_backend.whisper_backend import WhisperBackend


def create_backend(config: Dict[str, Any]) -> ASRBackend:
    """Build an ASRBackend instance from a config dict.

    Required keys:
      - asr_backend: "whisper" | "sensevoice" | "paraformer"
      - <backend>: dict of backend-specific options
    """
    name = config.get("asr_backend")
    if not name:
        raise ValueError("Config missing 'asr_backend' key")

    if name == "whisper":
        section = config.get("whisper")
        if not section:
            raise ValueError("Missing config section: 'whisper'")
        return WhisperBackend(**section)

    if name == "sensevoice":
        section = config.get("sensevoice")
        if not section:
            raise ValueError("Missing config section: 'sensevoice'")
        return SenseVoiceBackend(**section)

    if name == "paraformer":
        section = config.get("paraformer")
        if not section:
            raise ValueError("Missing config section: 'paraformer'")
        return ParaformerBackend(**section)

    raise ValueError(f"Unknown ASR backend: {name!r}")