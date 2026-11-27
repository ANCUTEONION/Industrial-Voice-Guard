# Copyright 2026 Industrial-Voice-Guard Contributors
# Licensed under the Apache License, Version 2.0 (the "License");

"""Pytest collection hooks for optional heavy ML/GUI dependencies and local weights.

Tests that require optional extras (`torch`, `peft`, `transformers`, `PySide6`,
`scipy`, `gradio`, `pyttsx3`, `funasr`, `onnxruntime`) or local downloaded model
checkpoints are skipped cleanly when running in a lightweight core environment.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Dict, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]

OPTIONAL_TEST_DEPS: Dict[str, Tuple[str, ...]] = {
    "test_audio_convert.py": ("scipy",),
    "test_augment_manifest.py": ("scipy",),
    "test_cache_funasr_dataset.py": ("scipy",),
    "test_cache_whisper_dataset.py": ("transformers", "torch"),
    "test_evaluate_human_samples.py": ("torch",),
    "test_export_lora_adapter.py": ("peft", "torch"),
    "test_full_pipeline_evaluation.py": ("torch", "transformers"),
    "test_funasr_single_gpu_training.py": ("torch", "funasr"),
    "test_listen_speak.py": ("pyttsx3",),
    "test_local_realtime_transcribe.py": ("torch", "transformers"),
    "test_merge_lora.py": ("torch", "peft"),
    "test_onnx_backend.py": ("onnxruntime",),
    "test_onnx_frontend.py": ("torch",),
    "test_qt_ptt_no_speech.py": ("PySide6",),
    "test_qt_window_and_devices.py": ("PySide6",),
    "test_remote_transcribe.py": ("torch", "transformers"),
    "test_train_lora.py": ("torch", "transformers", "peft"),
    "test_transcribe_lora.py": ("torch", "transformers", "peft"),
    "test_transcribe_lora_batch.py": ("torch", "transformers", "peft"),
    "test_transcription_quality.py": ("torch", "transformers"),
    "test_web_ui.py": ("gradio",),
}

LOCAL_ARTIFACT_TESTS: Dict[str, str] = {
    "test_export_lora_adapter.py": "outputs/models/whisper-medium-industrial-lora-stage2",
    "test_llm_runtime_e2e.py": "models/llm",
}


def _has_module(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def pytest_ignore_collect(collection_path: Path, config) -> bool:  # noqa: ARG001
    fname = collection_path.name
    required = OPTIONAL_TEST_DEPS.get(fname)
    if required and any(not _has_module(pkg) for pkg in required):
        return True
    artifact = LOCAL_ARTIFACT_TESTS.get(fname)
    if artifact and not (REPO_ROOT / artifact).exists():
        return True
    return False
