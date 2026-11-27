"""Report helpers for evaluation result summaries."""

from __future__ import annotations

import json
from pathlib import Path

from industrial_asr.eval.metrics import model_size_mb


def summarize_metrics(
    metrics_path: str | Path,
    model_paths: dict[str, str | Path] | None = None,
) -> dict[str, float | dict[str, float]]:
    """Return aggregate metrics and optional model-size summaries."""

    rows = json.loads(Path(metrics_path).read_text(encoding="utf-8"))
    if not isinstance(rows, list):
        raise ValueError("metrics JSON must be a list")
    if not rows:
        raise ValueError("metrics JSON list must not be empty")

    row_count = len(rows)
    summary: dict[str, float | dict[str, float]] = {
        "mean_cer": sum(float(row["cer"]) for row in rows) / row_count,
        "mean_wer": sum(float(row["wer"]) for row in rows) / row_count,
        "mean_rtf": sum(float(row["rtf"]) for row in rows) / row_count,
        "mean_keyword_recall": sum(
            float(row["keyword_recall"]["recall"]) for row in rows
        )
        / row_count,
    }

    if model_paths is not None:
        summary["model_size_mb"] = {
            model_name: model_size_mb(model_path)
            for model_name, model_path in model_paths.items()
        }

    return summary
