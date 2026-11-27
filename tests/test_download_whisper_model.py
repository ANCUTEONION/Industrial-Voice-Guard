import sys
import types
from pathlib import Path

from scripts import download_whisper_model


def test_default_output_dir_uses_project_models_tree():
    assert download_whisper_model.default_output_dir("openai/whisper-medium") == (
        download_whisper_model.REPO_ROOT / "models/openai/whisper-medium"
    )


def test_download_model_passes_snapshot_download_arguments(tmp_path, monkeypatch):
    calls = {}

    def fake_snapshot_download(**kwargs):
        calls.update(kwargs)

    fake_hub = types.ModuleType("huggingface_hub")
    fake_hub.snapshot_download = fake_snapshot_download
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hub)

    destination = download_whisper_model.download_model(
        model_id="openai/whisper-small",
        output_dir=tmp_path / "whisper-small",
        endpoint="https://hf-mirror.com",
        revision="main",
    )

    assert destination == tmp_path / "whisper-small"
    assert destination.is_dir()
    assert calls == {
        "repo_id": "openai/whisper-small",
        "revision": "main",
        "local_dir": destination,
        "local_dir_use_symlinks": False,
        "resume_download": True,
    }


def test_download_model_resolves_relative_output_dir(monkeypatch):
    calls = {}

    def fake_snapshot_download(**kwargs):
        calls.update(kwargs)

    fake_hub = types.ModuleType("huggingface_hub")
    fake_hub.snapshot_download = fake_snapshot_download
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hub)

    destination = download_whisper_model.download_model(
        model_id="openai/whisper-tiny",
        output_dir="models/openai/whisper-tiny",
    )

    assert destination == download_whisper_model.REPO_ROOT / "models/openai/whisper-tiny"
    assert calls["local_dir"] == destination
