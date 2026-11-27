"""Qwen GGUF setup for the consolidated full pipeline profile."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock
import builtins
import importlib
import sys

import yaml


def test_default_pipeline_config_enables_full_chain_with_project_qwen_path():
    config_path = Path("configs/four_stage_pipeline.yaml")
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))

    assert config["asr_backend"] == "sensevoice"
    assert config["enable_punctuation"] is True
    assert config["enable_llm"] is True
    assert config["punctuation"]["model"] == "ct-punc"
    assert config["llm"]["model_path"] == "models/qwen2.5-1.5b-instruct-q4_k_m.gguf"
    assert config["term_dict_path"] == "configs/industrial_terms.yaml"
    assert config["sensevoice"]["model"] == "outputs/models/funasr/sensevoice-industrial-finetune"
    assert config["sensevoice"]["checkpoint"] == "model.pt.best"
    assert config["paraformer"]["model"] == "outputs/models/funasr/paraformer-industrial-lora"
    assert config["paraformer"]["checkpoint"] == "model.pt.best"
    assert config["whisper"]["model_path"] == "models/openai/whisper-medium"
    assert config["whisper"]["adapter_path"] == "outputs/models/whisper-medium-funasr-lora"


def test_retired_sensevoice_full_profile_is_not_kept():
    assert not list(Path("configs").glob("*sensevoice_full*.yaml"))


def test_default_full_pipeline_config_points_to_trained_project_weights():
    config_path = Path("configs/four_stage_pipeline.yaml")
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))

    assert config["sensevoice"]["model"] == "outputs/models/funasr/sensevoice-industrial-finetune"
    assert config["sensevoice"]["checkpoint"] == "model.pt.best"
    assert config["paraformer"]["model"] == "outputs/models/funasr/paraformer-industrial-lora"
    assert config["paraformer"]["checkpoint"] == "model.pt.best"
    assert config["whisper"]["model_path"] == "models/openai/whisper-medium"
    assert config["whisper"]["adapter_path"] == "outputs/models/whisper-medium-funasr-lora"


def test_qwen_setup_preflight_reports_missing_model_and_dependency(monkeypatch, tmp_path):
    from scripts.prepare_qwen_llm import preflight_qwen_llm

    monkeypatch.setattr(
        "scripts.prepare_qwen_llm._is_llama_cpp_available",
        lambda: False,
    )

    status = preflight_qwen_llm(tmp_path / "missing.gguf")

    assert status.ok is False
    assert "llama-cpp-python is not installed" in status.messages
    assert "model file is missing" in status.messages


def test_qwen_download_uses_official_repo_and_target_filename(monkeypatch, tmp_path):
    from scripts import prepare_qwen_llm

    calls = {}

    def fake_hf_hub_download(**kwargs):
        calls.update(kwargs)
        source = tmp_path / kwargs["filename"]
        source.write_bytes(b"GGUF")
        return str(source)

    monkeypatch.setattr(prepare_qwen_llm, "hf_hub_download", fake_hf_hub_download)

    target = tmp_path / "models" / "qwen.gguf"
    output = prepare_qwen_llm.download_qwen_gguf(target)

    assert output == target
    assert target.read_bytes() == b"GGUF"
    assert calls["repo_id"] == "Qwen/Qwen2.5-1.5B-Instruct-GGUF"
    assert calls["filename"] == "qwen2.5-1.5b-instruct-q4_k_m.gguf"


def test_qwen_download_refuses_to_overwrite_existing_custom_target(monkeypatch, tmp_path):
    from scripts import prepare_qwen_llm

    target = tmp_path / "custom-name.gguf"
    target.write_bytes(b"existing")

    def fail_if_called(**kwargs):
        raise AssertionError("download should not start before overwrite check")

    monkeypatch.setattr(prepare_qwen_llm, "hf_hub_download", fail_if_called)

    with __import__("pytest").raises(FileExistsError, match="already exists"):
        prepare_qwen_llm.download_qwen_gguf(target, force_download=False)

    assert target.read_bytes() == b"existing"


def test_qwen_download_refuses_existing_same_basename_outside_default_path(monkeypatch, tmp_path):
    from scripts import prepare_qwen_llm

    target = tmp_path / prepare_qwen_llm.QWEN_Q4_K_M_FILENAME
    target.write_bytes(b"existing")

    def fail_if_called(**kwargs):
        raise AssertionError("download should not start before overwrite check")

    monkeypatch.setattr(prepare_qwen_llm, "hf_hub_download", fail_if_called)

    with __import__("pytest").raises(FileExistsError, match="already exists"):
        prepare_qwen_llm.download_qwen_gguf(target, force_download=False)

    assert target.read_bytes() == b"existing"


def test_build_pipeline_reports_llm_unavailable_when_preflight_fails(monkeypatch, capsys):
    import scripts.transcribe_four_stage as transcribe_four_stage

    backend = MagicMock()
    backend.name = "sensevoice"
    monkeypatch.setattr(transcribe_four_stage, "create_backend", lambda config: backend)
    monkeypatch.setattr(
        transcribe_four_stage,
        "preflight_qwen_llm",
        lambda path: SimpleNamespace(ok=False, messages=["model file is missing"]),
    )

    pipeline = transcribe_four_stage.build_pipeline(
        {
            "asr_backend": "sensevoice",
            "enable_punctuation": False,
            "enable_llm": True,
            "llm": {"model_path": "models/missing.gguf"},
        }
    )

    assert pipeline.llm_corrector is None
    assert "llm_unavailable" in capsys.readouterr().err


def test_transcribe_four_stage_import_does_not_require_huggingface_hub(monkeypatch):
    sys.modules.pop("scripts.prepare_qwen_llm", None)
    sys.modules.pop("scripts.transcribe_four_stage", None)
    real_import = builtins.__import__

    def guarded_import(name, *args, **kwargs):
        if name == "huggingface_hub":
            raise ModuleNotFoundError("huggingface_hub missing")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded_import)

    module = importlib.import_module("scripts.transcribe_four_stage")

    assert hasattr(module, "build_pipeline")


def test_build_pipeline_wires_llm_corrector_when_preflight_passes(monkeypatch):
    import scripts.transcribe_four_stage as transcribe_four_stage

    backend = MagicMock()
    backend.name = "sensevoice"
    runtime = MagicMock(name="runtime")
    corrector = MagicMock(name="corrector")

    monkeypatch.setattr(transcribe_four_stage, "create_backend", lambda config: backend)
    monkeypatch.setattr(
        transcribe_four_stage,
        "preflight_qwen_llm",
        lambda path: SimpleNamespace(ok=True, messages=[]),
    )
    monkeypatch.setattr(transcribe_four_stage, "LLMRuntime", lambda **kwargs: runtime)
    monkeypatch.setattr(
        transcribe_four_stage,
        "LLMCorrector",
        lambda runtime, term_dict: corrector,
    )
    monkeypatch.setattr(
        transcribe_four_stage,
        "load_term_dict",
        lambda path: {"ACOPOStrak": ["ArcPosTrack"]},
    )

    pipeline = transcribe_four_stage.build_pipeline(
        {
            "asr_backend": "sensevoice",
            "enable_punctuation": False,
            "enable_llm": True,
            "llm": {"model_path": "models/qwen.gguf", "max_tokens": 64},
            "term_dict_path": "configs/industrial_terms.yaml",
        }
    )

    assert pipeline.llm_corrector is corrector
