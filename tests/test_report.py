import json

from industrial_asr.eval.report import summarize_metrics


def test_summarize_metrics_includes_means_and_model_sizes(tmp_path):
    metrics_path = tmp_path / "metrics.json"
    metrics_path.write_text(
        json.dumps(
            [
                {
                    "cer": 0.12,
                    "wer": 0.34,
                    "rtf": 0.56,
                    "keyword_recall": {"recall": 0.78},
                }
            ]
        ),
        encoding="utf-8",
    )
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "weights.bin").write_bytes(b"0" * 1024 * 1024)

    summary = summarize_metrics(metrics_path, {"baseline": model_dir})

    assert summary["mean_cer"] == 0.12
    assert summary["mean_wer"] == 0.34
    assert summary["mean_rtf"] == 0.56
    assert summary["mean_keyword_recall"] == 0.78
    assert summary["model_size_mb"] == {"baseline": 1.0}
