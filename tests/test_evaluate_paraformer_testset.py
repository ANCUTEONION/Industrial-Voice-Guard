import json
from pathlib import Path
from unittest.mock import MagicMock

from industrial_asr.asr_backend.base import ASRResult


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n",
        encoding="utf-8",
    )


def test_build_backend_config_for_paraformer_checkpoint():
    from scripts.evaluate_paraformer_testset import build_backend_config

    config = build_backend_config(
        model="outputs/models/funasr/paraformer-industrial-lora",
        checkpoint="model.pt.best",
        device="cuda:0",
        batch_size=1,
        ncpu=2,
    )

    assert config == {
        "asr_backend": "paraformer",
        "paraformer": {
            "model": "outputs/models/funasr/paraformer-industrial-lora",
            "checkpoint": "model.pt.best",
            "device": "cuda:0",
            "batch_size": 1,
            "ncpu": 2,
        },
    }


def test_load_manifest_records_prefers_reference_text_and_supports_limit(tmp_path):
    from scripts.evaluate_paraformer_testset import load_manifest_records

    manifest = tmp_path / "paraformer_test.jsonl"
    _write_jsonl(
        manifest,
        [
            {
                "audio": "a.wav",
                "reference_text": "正确文本",
                "target": "训练目标",
                "source_dataset": "industrial_tts",
                "domain": "industrial",
            },
            {"source": "b.wav", "target": "第二条"},
        ],
    )

    records = load_manifest_records(manifest, limit=1)

    assert len(records) == 1
    assert records[0].audio == "a.wav"
    assert records[0].reference == "正确文本"
    assert records[0].metadata["source"] == "industrial_tts"


def test_run_evaluation_writes_predictions_metrics_and_summary(tmp_path, monkeypatch):
    import scripts.evaluate_paraformer_testset as mod

    manifest = tmp_path / "paraformer_test.jsonl"
    _write_jsonl(
        manifest,
        [
            {
                "audio": str(tmp_path / "a.wav"),
                "reference_text": "范围。",
                "speaker": "s1",
                "domain": "industrial",
                "source_dataset": "industrial_real",
            }
        ],
    )

    fake_backend = MagicMock()
    fake_backend.name = "paraformer-large"
    fake_backend.transcribe.return_value = ASRResult(
        text="范围。",
        has_punctuation=True,
        language="zh",
        inference_ms=250.0,
        backend_name="paraformer-large",
    )

    monkeypatch.setattr(mod, "create_backend", lambda _config: fake_backend)
    monkeypatch.setattr(mod, "probe_audio_seconds", lambda _audio: 2.0)

    outputs = mod.run_evaluation(
        manifest=manifest,
        output_dir=tmp_path / "out",
        model="outputs/models/funasr/paraformer-industrial-lora",
        checkpoint="model.pt.best",
        device="cpu",
        model_name="paraformer-industrial-lora-best",
        keywords_path=tmp_path / "missing_keywords.json",
    )

    predictions = [
        json.loads(line)
        for line in outputs["predictions"].read_text(encoding="utf-8").splitlines()
    ]
    summary = json.loads(outputs["summary"].read_text(encoding="utf-8"))

    assert predictions[0]["prediction"] == "范围。"
    assert predictions[0]["checkpoint"] == "model.pt.best"
    assert predictions[0]["backend"] == "paraformer-large"
    assert predictions[0]["process_seconds"] == 0.25
    assert summary["overall"]["mean_cer"] == 0.0
    assert outputs["metrics"].exists()
