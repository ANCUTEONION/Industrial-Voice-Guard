"""Benchmark script writes per-sample predictions and a summary."""

import json
import sys
from pathlib import Path
from unittest.mock import MagicMock

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "benchmark_asr_backends.py"


def test_benchmark_writes_predictions_and_summary(tmp_path, monkeypatch):
    import importlib.util

    spec = importlib.util.spec_from_file_location("benchmark_asr_backends", SCRIPT)
    mod = importlib.util.module_from_spec(spec)

    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text(
        json.dumps({"audio_path": "a.wav", "text": "你好"}) + "\n"
        + json.dumps({"audio_path": "b.wav", "text": "世界"}) + "\n",
        encoding="utf-8",
    )

    # Create dummy audio files
    (tmp_path / "a.wav").write_bytes(b"RIFF\x00\x00\x00\x00WAVE")
    (tmp_path / "b.wav").write_bytes(b"RIFF\x00\x00\x00\x00WAVE")

    out_predictions = tmp_path / "pred.jsonl"
    out_summary = tmp_path / "summary.json"

    fake_backend = MagicMock()
    fake_backend.name = "fake"
    fake_backend.transcribe_batch.return_value = [
        MagicMock(text="你好", inference_ms=100, language="zh", logprob_mean=-0.5,
                  has_punctuation=False, backend_name="fake"),
        MagicMock(text="世界", inference_ms=120, language="zh", logprob_mean=-0.4,
                  has_punctuation=False, backend_name="fake"),
    ]

    manifest_path = str(manifest)
    out_predictions_path = str(out_predictions)
    out_summary_path = str(out_summary)
    audio_root_path = str(tmp_path)

    class Args:
        manifest = manifest_path
        audio_root = audio_root_path
        backend_name = "fake"
        output_predictions = out_predictions_path
        output_summary = out_summary_path
        audio_field = "audio_path"
        text_field = "text"
        audio_duration_field = None

    monkeypatch.setattr(sys, "argv", ["benchmark"])
    spec.loader.exec_module(mod)
    mod.main(Args(), fake_backend)

    assert out_predictions.exists()
    assert out_summary.exists()
    preds = [json.loads(line) for line in out_predictions.read_text(encoding="utf-8").splitlines()]
    assert len(preds) == 2
    summary = json.loads(out_summary.read_text(encoding="utf-8"))
    assert "summary" in summary
    assert "mean_cer" in summary["summary"]
    assert "mean_rtf" in summary["summary"]


def test_summarize_uses_audio_duration_field():
    """When total_audio_seconds > 0, mean_rtf is non-zero and proportional."""
    from scripts.benchmark_asr_backends import summarize

    # 2 samples, each 2s. mean inference = 110ms => mean_rtf = 0.110/2.0 = 0.055
    preds = [
        {"cer": 0.1, "wer": 0.1, "inference_ms": 100},
        {"cer": 0.2, "wer": 0.2, "inference_ms": 120},
    ]
    summary = summarize(preds, total_audio_seconds=4.0)
    assert summary["mean_rtf"] > 0
    assert abs(summary["mean_rtf"] - (110 / 1000.0) / (4.0 / 2)) < 1e-6


def test_collect_total_audio_seconds_from_manifest(tmp_path):
    from scripts.benchmark_asr_backends import collect_total_audio_seconds

    manifest = [
        {"audio_path": "a.wav", "duration": 1.5},
        {"audio_path": "b.wav", "duration": 2.5},
    ]
    total = collect_total_audio_seconds(
        manifest, str(tmp_path), "audio_path", duration_field="duration"
    )
    assert abs(total - 4.0) < 1e-6


def test_collect_total_audio_seconds_missing_field_warns(tmp_path, capsys):
    from scripts.benchmark_asr_backends import collect_total_audio_seconds

    manifest = [{"audio_path": "a.wav"}]
    total = collect_total_audio_seconds(
        manifest, str(tmp_path), "audio_path", duration_field=None
    )
    captured = capsys.readouterr()
    assert total == 0.0
    assert "mean_rtf will be 0" in captured.err
