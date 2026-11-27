#!/usr/bin/env python3
"""Evaluate a fine-tuned SenseVoice model on a labeled test manifest.

usage:
PYTHONNOUSERSITE=1 TMPDIR=/diskC/SJC/voice_recognization/outputs/tmp \
python scripts/evaluate_sensevoice_testset.py \
  --manifest voice_datasets/manifests/funasr/sensevoice_test.jsonl \
  --model outputs/models/funasr/sensevoice-industrial-finetune \
  --checkpoint model.pt.best \
  --device cuda:0 \
  --model-name sensevoice-industrial-finetune-best \
  --output-dir outputs/evaluations/sensevoice_testset_best
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from industrial_asr.asr_backend.factory import create_backend  # noqa: E402
from industrial_asr.audio.convert import probe_audio_seconds  # noqa: E402
from industrial_asr.eval.metrics import cer, keyword_recall, rtf, wer  # noqa: E402
from industrial_asr.eval.summarize_predictions import summarize_prediction_rows  # noqa: E402


DEFAULT_MANIFEST = "voice_datasets/manifests/funasr/sensevoice_test.jsonl"
DEFAULT_MODEL = "outputs/models/funasr/sensevoice-industrial-finetune"
DEFAULT_OUTPUT_DIR = "outputs/evaluations/sensevoice_testset"


@dataclass(frozen=True)
class ManifestRecord:
    audio: str
    reference: str
    metadata: dict[str, Any]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate SenseVoice/FunASR weights on a labeled test manifest.",
    )
    parser.add_argument("--manifest", default=DEFAULT_MANIFEST)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument(
        "--checkpoint",
        default=None,
        help="Optional checkpoint file. Relative paths resolve under --model when --model is a directory.",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--model-name", default="sensevoice-industrial-finetune")
    parser.add_argument("--language", default="auto")
    parser.add_argument("--no-itn", action="store_true")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--ncpu", type=int, default=4)
    parser.add_argument("--limit", type=int, default=None, help="Optional sample limit for smoke tests.")
    parser.add_argument("--audio-field", default=None)
    parser.add_argument("--text-field", default=None)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--keywords",
        default="data/terms/industrial_terms.json",
        help="Optional keyword JSON used for keyword recall.",
    )
    return parser.parse_args()


def build_backend_config(
    model: str,
    checkpoint: str | None,
    device: str,
    language: str,
    use_itn: bool,
    batch_size: int,
    ncpu: int,
) -> dict[str, Any]:
    section: dict[str, Any] = {
        "model": model,
        "checkpoint": checkpoint,
        "device": device,
        "language": language,
        "use_itn": use_itn,
        "batch_size": batch_size,
        "ncpu": ncpu,
    }
    return {"asr_backend": "sensevoice", "sensevoice": section}


def load_manifest_records(
    manifest: str | Path,
    limit: int | None = None,
    audio_field: str | None = None,
    text_field: str | None = None,
) -> list[ManifestRecord]:
    path = Path(manifest)
    records: list[ManifestRecord] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict):
            raise ValueError(f"{path}: line {line_number}: expected JSON object")

        audio = _first_present(row, [audio_field, "audio", "source", "audio_path"])
        reference = _first_present(row, [text_field, "reference_text", "target", "text"])
        if audio is None:
            raise ValueError(f"{path}: line {line_number}: missing audio field")
        if reference is None:
            raise ValueError(f"{path}: line {line_number}: missing reference text field")

        records.append(
            ManifestRecord(
                audio=str(audio),
                reference=str(reference),
                metadata=_metadata_from_row(row),
            )
        )
        if limit is not None and len(records) >= limit:
            break
    if not records:
        raise ValueError(f"{path}: no records found")
    return records


def run_evaluation(
    manifest: str | Path,
    output_dir: str | Path,
    model: str,
    checkpoint: str | None = None,
    device: str = "cuda:0",
    model_name: str = "sensevoice-industrial-finetune",
    language: str = "auto",
    use_itn: bool = True,
    batch_size: int = 1,
    ncpu: int = 4,
    limit: int | None = None,
    audio_field: str | None = None,
    text_field: str | None = None,
    keywords_path: str | Path = "data/terms/industrial_terms.json",
) -> dict[str, Path]:
    output_root = Path(output_dir)
    output_root.mkdir(parents=True, exist_ok=True)

    records = load_manifest_records(
        manifest,
        limit=limit,
        audio_field=audio_field,
        text_field=text_field,
    )
    backend = create_backend(
        build_backend_config(
            model=model,
            checkpoint=checkpoint,
            device=device,
            language=language,
            use_itn=use_itn,
            batch_size=batch_size,
            ncpu=ncpu,
        )
    )

    predictions_path = output_root / "predictions.jsonl"
    metrics_path = output_root / "metrics.json"
    summary_path = output_root / "summary.json"

    prediction_rows: list[dict[str, Any]] = []
    with predictions_path.open("w", encoding="utf-8") as file:
        for record in tqdm(records, desc="evaluating-sensevoice"):
            started = time.perf_counter()
            result = backend.transcribe(record.audio)
            measured_seconds = time.perf_counter() - started
            process_seconds = (
                float(result.inference_ms) / 1000.0
                if float(result.inference_ms) > 0
                else measured_seconds
            )
            row = {
                "audio": record.audio,
                "reference": record.reference,
                "raw_prediction": result.text,
                "prediction": result.text,
                "source": record.metadata["source"],
                "domain": record.metadata["domain"],
                "speaker": record.metadata["speaker"],
                "noise_level": record.metadata["noise_level"],
                "subset": record.metadata["subset"],
                "model_name": model_name,
                "backend": result.backend_name or getattr(backend, "name", "sensevoice"),
                "checkpoint": checkpoint,
                "postprocess": "backend",
                "has_punctuation": result.has_punctuation,
                "language": result.language,
                "audio_seconds": probe_audio_seconds(record.audio),
                "process_seconds": process_seconds,
            }
            prediction_rows.append(row)
            file.write(json.dumps(row, ensure_ascii=False))
            file.write("\n")

    keywords = _load_keywords(Path(keywords_path))
    metrics_path.write_text(
        json.dumps(_metric_rows(prediction_rows, keywords), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    summary_path.write_text(
        json.dumps(summarize_prediction_rows(prediction_rows, keywords), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    return {
        "predictions": predictions_path,
        "metrics": metrics_path,
        "summary": summary_path,
    }


def _first_present(row: dict[str, Any], fields: list[str | None]) -> Any:
    for field in fields:
        if field and field in row and row[field] not in (None, ""):
            return row[field]
    return None


def _metadata_from_row(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "source": row.get("source_dataset") or row.get("dataset") or row.get("source") or "unknown",
        "domain": row.get("domain") or "unknown",
        "speaker": row.get("speaker") or "unknown",
        "noise_level": row.get("noise_level") or "unknown",
        "subset": row.get("subset") or "unknown",
    }


def _load_keywords(path: Path) -> list[str]:
    if not path.exists():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict):
        return [str(keyword) for keyword in data.keys()]
    if isinstance(data, list):
        return [str(keyword) for keyword in data]
    raise ValueError("keywords JSON must be an object or a list")


def _metric_rows(rows: list[dict[str, Any]], keywords: list[str]) -> list[dict[str, Any]]:
    metrics = []
    for row in rows:
        reference = str(row["reference"])
        prediction = str(row["prediction"])
        audio_seconds = float(row["audio_seconds"])
        process_seconds = float(row["process_seconds"])
        metrics.append(
            {
                "audio": row["audio"],
                "reference": reference,
                "prediction": prediction,
                "cer": cer(reference, prediction),
                "wer": wer(reference, prediction),
                "keyword_recall": keyword_recall(reference, prediction, keywords),
                "rtf": rtf(process_seconds, audio_seconds),
                "audio_seconds": audio_seconds,
                "process_seconds": process_seconds,
            }
        )
    return metrics


def main() -> None:
    args = parse_args()
    outputs = run_evaluation(
        manifest=args.manifest,
        output_dir=args.output_dir,
        model=args.model,
        checkpoint=args.checkpoint,
        device=args.device,
        model_name=args.model_name,
        language=args.language,
        use_itn=not args.no_itn,
        batch_size=args.batch_size,
        ncpu=args.ncpu,
        limit=args.limit,
        audio_field=args.audio_field,
        text_field=args.text_field,
        keywords_path=args.keywords,
    )
    for name, path in outputs.items():
        print(f"{name}: {path}")


if __name__ == "__main__":
    main()
