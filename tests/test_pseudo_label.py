import json
import importlib.util
import subprocess
import sys
from pathlib import Path

from industrial_asr.data.manifest import read_manifest


def test_generate_pseudo_labels_writes_manifest_and_metadata(tmp_path, monkeypatch):
    from industrial_asr.training import pseudo_label

    audio_path = tmp_path / "sample.wav"
    audio_path.write_bytes(b"fake audio")
    input_manifest = tmp_path / "unlabeled.jsonl"
    input_manifest.write_text(
        json.dumps(
            {
                "audio": str(audio_path),
                "speaker": "operator-1",
                "domain": "factory",
                "noise_level": "clean",
                "source": "field-unlabeled",
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    output_manifest = tmp_path / "pseudo.jsonl"
    calls = {}

    class FakeTranscriber:
        def __init__(self, model_name, device, language, initial_prompt, terms_path):
            calls["init"] = {
                "model_name": model_name,
                "device": device,
                "language": language,
                "initial_prompt": initial_prompt,
                "terms_path": terms_path,
            }

        def transcribe(self, audio):
            calls["audio"] = audio
            return {
                "audio": str(audio),
                "raw_prediction": "  原始 预测  ",
                "prediction": "规范预测",
            }

    monkeypatch.setattr(pseudo_label, "OpenAIWhisperTranscriber", FakeTranscriber)

    pseudo_label.generate_pseudo_labels(
        input_manifest=input_manifest,
        output_manifest=output_manifest,
        model_name="large-v3",
        device="cpu",
        language="zh",
        initial_prompt="工业术语",
        terms_path=tmp_path / "terms.json",
    )

    assert calls["init"] == {
        "model_name": "large-v3",
        "device": "cpu",
        "language": "zh",
        "initial_prompt": "工业术语",
        "terms_path": tmp_path / "terms.json",
    }
    assert calls["audio"] == str(audio_path)

    rows = read_manifest(output_manifest)
    assert len(rows) == 1
    assert rows[0].audio == str(audio_path)
    assert rows[0].text == "规范预测"
    assert rows[0].speaker == "operator-1"
    assert rows[0].domain == "factory"
    assert rows[0].noise_level == "clean"
    assert rows[0].source == "field-unlabeled_pseudo_large-v3"

    metadata = json.loads(
        output_manifest.with_suffix(".metadata.json").read_text(encoding="utf-8")
    )
    assert metadata == [
        {
            "audio": str(audio_path),
            "raw_prediction": "  原始 预测  ",
        }
    ]


def test_run_pseudo_labeling_help_loads():
    result = subprocess.run(
        [sys.executable, "scripts/run_pseudo_labeling.py", "--help"],
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0
    assert "--input-manifest" in result.stdout
    assert "--output-manifest" in result.stdout
    assert "--model-name" in result.stdout


def test_run_pseudo_labeling_default_initial_prompt_matches_task_spec():
    spec = importlib.util.spec_from_file_location(
        "run_pseudo_labeling",
        Path("scripts/run_pseudo_labeling.py"),
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    assert (
        module.DEFAULT_INITIAL_PROMPT
        == "你现在识别的语音包含工业设备、制药设备、运动控制和贝加莱相关专业术语。识别结束后请使用简体中文输出。"
    )
