import json
from pathlib import Path
from unittest.mock import MagicMock

from industrial_asr.asr_backend.base import ASRResult


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n",
        encoding="utf-8",
    )


def test_build_backend_config_for_whisper_lora_adapter():
    from scripts.evaluate_whisper_testset import build_backend_config

    config = build_backend_config(
        base_model="models/openai/whisper-medium",
        adapter="outputs/models/whisper-medium-funasr-lora",
        device="cuda",
        compute_type="float16",
        beam_size=5,
        vad_filter=True,
        initial_prompt="供料靴 铜质密封条",
        terms_path="data/terms/industrial_terms.jsonl",
        language="Chinese",
        task="transcribe",
    )

    assert config == {
        "asr_backend": "whisper",
        "whisper": {
            "model_path": "models/openai/whisper-medium",
            "adapter_path": "outputs/models/whisper-medium-funasr-lora",
            "device": "cuda",
            "compute_type": "float16",
            "beam_size": 5,
            "vad_filter": True,
            "initial_prompt": "供料靴 铜质密封条",
            "terms_path": "data/terms/industrial_terms.jsonl",
            "language": "Chinese",
            "task": "transcribe",
        },
    }


def test_load_manifest_records_uses_same_labeled_testset_schema(tmp_path):
    from scripts.evaluate_whisper_testset import load_manifest_records

    manifest = tmp_path / "whisper_test.jsonl"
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


def test_run_evaluation_writes_whisper_predictions_metrics_and_summary(
    tmp_path,
    monkeypatch,
):
    import scripts.evaluate_whisper_testset as mod

    manifest = tmp_path / "whisper_test.jsonl"
    _write_jsonl(
        manifest,
        [
            {
                "audio": str(tmp_path / "a.wav"),
                "reference_text": "铜质密封条。",
                "speaker": "s1",
                "domain": "industrial",
                "source_dataset": "industrial_real",
                "subset": "test",
            }
        ],
    )

    fake_backend = MagicMock()
    fake_backend.name = "whisper-medium-lora"
    fake_backend.transcribe.return_value = ASRResult(
        text="铜质密封条。",
        has_punctuation=True,
        language="zh",
        inference_ms=320.0,
        backend_name="whisper-medium-lora",
    )

    monkeypatch.setattr(mod, "create_backend", lambda _config: fake_backend)
    monkeypatch.setattr(mod, "probe_audio_seconds", lambda _audio: 4.0)

    outputs = mod.run_evaluation(
        manifest=manifest,
        output_dir=tmp_path / "out",
        base_model="models/openai/whisper-medium",
        adapter="outputs/models/whisper-medium-funasr-lora",
        device="cpu",
        model_name="whisper-medium-funasr-lora",
        keywords_path=tmp_path / "missing_keywords.json",
    )

    predictions = [
        json.loads(line)
        for line in outputs["predictions"].read_text(encoding="utf-8").splitlines()
    ]
    summary = json.loads(outputs["summary"].read_text(encoding="utf-8"))

    assert predictions[0]["prediction"] == "铜质密封条。"
    assert predictions[0]["adapter"] == "outputs/models/whisper-medium-funasr-lora"
    assert predictions[0]["backend"] == "whisper-medium-lora"
    assert predictions[0]["process_seconds"] == 0.32
    assert summary["overall"]["mean_cer"] == 0.0
    assert outputs["metrics"].exists()
