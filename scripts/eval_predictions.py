#!/usr/bin/env python3
"""Evaluate ASR prediction JSONL files."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from industrial_asr.eval.metrics import cer, keyword_recall, model_size_mb, rtf, wer
from industrial_asr.eval.summarize_predictions import summarize_prediction_rows


REQUIRED_PREDICTION_FIELDS = (
    "audio",
    "reference",
    "prediction",
    "process_seconds",
    "audio_seconds",
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate ASR prediction JSONL output.")
    parser.add_argument("--predictions", required=True, help="Path to prediction JSONL file.")
    parser.add_argument(
        "--keywords",
        default="data/terms/industrial_terms.json",
        help="Path to canonical keyword JSON file.",
    )
    parser.add_argument("--output", required=True, help="Path to write metrics JSON.")
    parser.add_argument("--summary-output", help="Optional path to write grouped summary JSON.")
    parser.add_argument("--model-path", help="Optional model path to include size metadata.")
    parser.add_argument(
        "--model-name",
        help="Optional model name to include with model size metadata.",
    )
    args = parser.parse_args()

    predictions_path = Path(args.predictions)
    keywords = _load_keywords(Path(args.keywords))
    model_metadata = None
    if args.model_path:
        model_metadata = {
            "model_name": args.model_name or args.model_path,
            "model_size_mb": model_size_mb(args.model_path),
        }
    results = []

    prediction_rows = _read_jsonl(predictions_path)
    for row in prediction_rows:
        reference = str(row["reference"])
        prediction = str(row["prediction"])
        audio_seconds = float(row["audio_seconds"])
        process_seconds = float(row["process_seconds"])

        metrics = {
            "audio": row["audio"],
            "reference": reference,
            "prediction": prediction,
            "audio_seconds": audio_seconds,
            "process_seconds": process_seconds,
            "cer": cer(reference, prediction),
            "wer": wer(reference, prediction),
            "keyword_recall": keyword_recall(reference, prediction, keywords),
            "rtf": rtf(process_seconds, audio_seconds),
        }
        if model_metadata is not None:
            metrics.update(model_metadata)
        results.append(metrics)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(results, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    if args.summary_output:
        summary_path = Path(args.summary_output)
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(
            json.dumps(
                summarize_prediction_rows(prediction_rows, keywords),
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )


def _load_keywords(path: Path) -> list[str]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict):
        return [str(keyword) for keyword in data.keys()]
    if isinstance(data, list):
        return [str(keyword) for keyword in data]
    raise ValueError("keywords JSON must be an object or a list")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}: line {line_number}: invalid JSON: {exc.msg}") from exc
        if not isinstance(row, dict):
            raise ValueError(f"{path}: row {line_number} must be a JSON object")
        for field in REQUIRED_PREDICTION_FIELDS:
            if field not in row:
                raise ValueError(f"{path}: row {line_number}: missing required field {field!r}")
        rows.append(row)
    return rows


if __name__ == "__main__":
    main()
