#!/usr/bin/env python3
"""Evaluate a fine-tuned Whisper model on the labeled FunASR test manifest.

usage:
PYTHONNOUSERSITE=1 TMPDIR=/diskC/SJC/voice_recognization/outputs/tmp \
python scripts/evaluate_whisper_testset.py \
  --manifest voice_datasets/manifests/funasr/paraformer_test.jsonl \
  --base-model models/openai/whisper-medium \
  --adapter outputs/models/whisper-medium-funasr-lora \
  --device cuda \
  --model-name whisper-medium-funasr-lora \
  --output-dir outputs/evaluations/whisper_testset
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


DEFAULT_MANIFEST = "voice_datasets/manifests/funasr/paraformer_test.jsonl"
DEFAULT_BASE_MODEL = "models/openai/whisper-medium"
DEFAULT_ADAPTER = "outputs/models/whisper-medium-funasr-lora"
DEFAULT_OUTPUT_DIR = "outputs/evaluations/whisper_testset"


@dataclass(frozen=True)
class ManifestRecord:
    audio: str
    reference: str
    metadata: dict[str, Any]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate Whisper/Faster-Whisper or Whisper LoRA weights on a labeled test manifest.",
    )
    parser.add_argument("--manifest", default=DEFAULT_MANIFEST)
    parser.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    parser.add_argument(
        "--adapter",
        default=DEFAULT_ADAPTER,
        help="Optional LoRA adapter path. Pass an empty string to evaluate --base-model directly.",
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--compute-type", default="float16")
    parser.add_argument("--beam-size", type=int, default=5)
    parser.add_argument("--no-vad-filter", action="store_true")
    parser.add_argument("--initial-prompt", default="")
    parser.add_argument("--terms-path", default="data/terms/industrial_terms.jsonl")
    parser.add_argument("--language", default="Chinese")
    parser.add_argument("--task", default="transcribe")
    parser.add_argument("--model-name", default="whisper-medium-funasr-lora")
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
    base_model: str,
    adapter: str | None,
    device: str,
    compute_type: str,
    beam_size: int,
    vad_filter: bool,
    initial_prompt: str | None,
    terms_path: str,
    language: str,
    task: str,
) -> dict[str, Any]:
    section: dict[str, Any] = {
        "model_path": base_model,
        "adapter_path": _optional_string(adapter),
        "device": device,
        "compute_type": compute_type,
        "beam_size": beam_size,
        "vad_filter": vad_filter,
        "initial_prompt": initial_prompt or "",
        "terms_path": terms_path,
        "language": language,
        "task": task,
    }
    return {"asr_backend": "whisper", "whisper": section}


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
    base_model: str,
    adapter: str | None = DEFAULT_ADAPTER,
    device: str = "cuda",
    compute_type: str = "float16",
    beam_size: int = 5,
    vad_filter: bool = True,
    initial_prompt: str | None = "",
    terms_path: str = "data/terms/industrial_terms.jsonl",
    language: str = "Chinese",
    task: str = "transcribe",
    model_name: str = "whisper-medium-funasr-lora",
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
    normalized_adapter = _optional_string(adapter)
    backend = create_backend(
        build_backend_config(
            base_model=base_model,
            adapter=normalized_adapter,
            device=device,
            compute_type=compute_type,
            beam_size=beam_size,
            vad_filter=vad_filter,
            initial_prompt=initial_prompt,
            terms_path=terms_path,
            language=language,
            task=task,
        )
    )

    predictions_path = output_root / "predictions.jsonl"
    metrics_path = output_root / "metrics.json"
    summary_path = output_root / "summary.json"

    prediction_rows: list[dict[str, Any]] = []
    with predictions_path.open("w", encoding="utf-8") as file:
        for record in tqdm(records, desc="evaluating-whisper"):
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
                "backend": result.backend_name or getattr(backend, "name", "whisper"),
                "base_model": base_model,
                "adapter": normalized_adapter,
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


def _optional_string(value: str | None) -> str | None:
    if value is None:
        return None
    stripped = str(value).strip()
    return stripped or None


def main() -> None:
    args = parse_args()
    outputs = run_evaluation(
        manifest=args.manifest,
        output_dir=args.output_dir,
        base_model=args.base_model,
        adapter=args.adapter,
        device=args.device,
        compute_type=args.compute_type,
        beam_size=args.beam_size,
        vad_filter=not args.no_vad_filter,
        initial_prompt=args.initial_prompt,
        terms_path=args.terms_path,
        language=args.language,
        task=args.task,
        model_name=args.model_name,
        limit=args.limit,
        audio_field=args.audio_field,
        text_field=args.text_field,
        keywords_path=args.keywords,
    )
    for name, path in outputs.items():
        print(f"{name}: {path}")


if __name__ == "__main__":
    main()
