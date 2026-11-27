"""Pluggable ASR backends for the four-stage pipeline.

Backend implementations are imported lazily.  Importing this package must not
load Torch, CTranslate2 and FunASR at the same time; doing so wastes startup
time and can make native build/dependency scanners crash.
"""

from __future__ import annotations

import importlib

from industrial_asr.asr_backend.base import ASRBackend, ASRResult


_LAZY_EXPORTS = {
    "create_backend": ("industrial_asr.asr_backend.factory", "create_backend"),
    "WhisperBackend": ("industrial_asr.asr_backend.whisper_backend", "WhisperBackend"),
    "SenseVoiceBackend": ("industrial_asr.asr_backend.sensevoice_backend", "SenseVoiceBackend"),
    "OnnxSenseVoiceBackend": ("industrial_asr.asr_backend.onnx_backend", "OnnxSenseVoiceBackend"),
    "ParaformerBackend": ("industrial_asr.asr_backend.paraformer_backend", "ParaformerBackend"),
}


def __getattr__(name: str):
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError("module %r has no attribute %r" % (__name__, name))
    module_name, attribute_name = target
    value = getattr(importlib.import_module(module_name), attribute_name)
    globals()[name] = value
    return value

__all__ = [
    "ASRBackend",
    "ASRResult",
    "WhisperBackend",
    "SenseVoiceBackend",
    "OnnxSenseVoiceBackend",
    "ParaformerBackend",
    "create_backend",
]
