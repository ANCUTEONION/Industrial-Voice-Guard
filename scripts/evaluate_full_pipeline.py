#!/usr/bin/env python3
"""Evaluate the four-stage ASR pipeline on a manifest or an audio directory.

usage:
PYTHONNOUSERSITE=1 python scripts/evaluate_full_pipeline.py \
  --config configs/four_stage_pipeline.yaml \
  --manifest voice_datasets/manifests/funasr/sensevoice_test.jsonl \
  --backend sensevoice \
  --model outputs/models/funasr/sensevoice-industrial-finetune \
  --checkpoint model.pt.best \
  --device cuda:0 \
  --model-name sensevoice-full_pipeline \
  --evaluation-mode full_pipeline \
  --output-dir outputs/evaluations/sensevoice-full_pipeline
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from industrial_asr.audio.convert import probe_audio_seconds  # noqa: E402
from industrial_asr.eval.metrics import cer, keyword_recall, rtf, wer  # noqa: E402
from industrial_asr.eval.summarize_predictions import summarize_prediction_rows  # noqa: E402
from scripts.transcribe_four_stage import build_pipeline  # noqa: E402


DEFAULT_CONFIG = "configs/four_stage_pipeline.yaml"
DEFAULT_MANIFEST = "voice_datasets/manifests/funasr/sensevoice_test.jsonl"
DEFAULT_OUTPUT_DIR = "outputs/evaluations/full_pipeline"
SUPPORTED_AUDIO_EXTENSIONS = {".wav", ".mp3", ".flac", ".m4a", ".aac", ".ogg"}
EVALUATION_MODES = ("asr_only", "full_pipeline")


@dataclass(frozen=True)
class ManifestRecord:
    audio: str
    reference: str
    metadata: dict[str, Any]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate ASR -> punctuation -> rules -> LLM full pipeline.",
    )
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--manifest", default=None)
    parser.add_argument("--audio-dir", default=None)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--model-name", default="full-pipeline")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--audio-field", default=None)
    parser.add_argument("--text-field", default=None)
    parser.add_argument("--backend", choices=("whisper", "sensevoice", "paraformer"))
    parser.add_argument("--model", help="Backend model path or id.")
    parser.add_argument("--checkpoint", help="Optional FunASR checkpoint.")
    parser.add_argument("--device", help="Backend device override.")
    parser.add_argument("--base-model", help="Alias for Whisper model_path/base model override.")
    parser.add_argument("--adapter", help="Optional Whisper LoRA adapter path for full-pipeline Whisper.")
    parser.add_argument(
        "--evaluation-mode",
        choices=("full_pipeline", "asr_only", "compare"),
        default="full_pipeline",
        help=(
            "full_pipeline scores final_text, asr_only disables punctuation/rules/LLM/"
            "knowledge prompts, compare writes both rows for direct ablation."
        ),
    )
    parser.add_argument(
        "--keywords",
        default="data/terms/industrial_terms.json",
        help="Optional keyword JSON used for keyword recall.",
    )
    return parser.parse_args()


def load_pipeline_config(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as file:
        return yaml.safe_load(file) or {}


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

        records.append(
            ManifestRecord(
                audio=str(audio),
                reference="" if reference is None else str(reference),
                metadata=_metadata_from_row(row),
            )
        )
        if limit is not None and len(records) >= limit:
            break
    if not records:
        raise ValueError(f"{path}: no records found")
    return records


def collect_audio_records(audio_dir: str | Path, limit: int | None = None) -> list[ManifestRecord]:
    root = Path(audio_dir)
    audio_paths = sorted(
        path
        for path in root.rglob("*")
        if path.is_file() and path.suffix.lower() in SUPPORTED_AUDIO_EXTENSIONS
    )
    if limit is not None:
        audio_paths = audio_paths[:limit]
    if not audio_paths:
        raise ValueError(f"{root}: no supported audio files found")
    return [
        ManifestRecord(
            audio=str(path),
            reference="",
            metadata={
                "source": "audio_dir",
                "domain": "unknown",
                "speaker": "unknown",
                "noise_level": "unknown",
                "subset": "adhoc",
            },
        )
        for path in audio_paths
    ]


def apply_backend_overrides(
    config: dict[str, Any],
    backend: str | None = None,
    model: str | None = None,
    checkpoint: str | None = None,
    device: str | None = None,
    base_model: str | None = None,
    adapter: str | None = None,
) -> dict[str, Any]:
    updated = copy.deepcopy(config)
    selected_backend = backend or str(updated.get("asr_backend", ""))
    if not selected_backend:
        raise ValueError("pipeline config missing asr_backend")

    updated["asr_backend"] = selected_backend
    section = dict(updated.get(selected_backend, {}))

    if selected_backend == "whisper":
        model_path = model or base_model
        if model_path:
            section["model_path"] = model_path
        if adapter:
            section["adapter_path"] = adapter
        if device:
            section["device"] = device
    elif selected_backend in {"sensevoice", "paraformer"}:
        if model:
            section["model"] = model
        if checkpoint:
            section["checkpoint"] = checkpoint
        if device:
            section["device"] = device
    else:
        raise ValueError(f"unsupported backend: {selected_backend}")

    updated[selected_backend] = section
    return updated


def resolve_evaluation_modes(evaluation_mode: str) -> list[str]:
    if evaluation_mode == "compare":
        return list(EVALUATION_MODES)
    if evaluation_mode in EVALUATION_MODES:
        return [evaluation_mode]
    raise ValueError(f"unsupported evaluation_mode: {evaluation_mode}")


def make_evaluation_config(config: dict[str, Any], evaluation_mode: str) -> dict[str, Any]:
    updated = copy.deepcopy(config)
    if evaluation_mode == "full_pipeline":
        updated["enable_rules"] = bool(updated.get("enable_rules", True))
        return updated
    if evaluation_mode != "asr_only":
        raise ValueError(f"unsupported evaluation_mode: {evaluation_mode}")

    updated["enable_punctuation"] = False
    updated["enable_rules"] = False
    updated["enable_llm"] = False

    knowledge_config = dict(updated.get("knowledge", {}))
    knowledge_config["enabled"] = False
    updated["knowledge"] = knowledge_config

    prompt_config = dict(updated.get("asr_prompt", {}))
    prompt_config["enabled"] = False
    updated["asr_prompt"] = prompt_config
    return updated


def run_evaluation(
    config_path: str | Path,
    output_dir: str | Path,
    model_name: str,
    manifest: str | Path | None = None,
    audio_dir: str | Path | None = None,
    limit: int | None = None,
    audio_field: str | None = None,
    text_field: str | None = None,
    keywords_path: str | Path = "data/terms/industrial_terms.json",
    backend: str | None = None,
    model: str | None = None,
    checkpoint: str | None = None,
    device: str | None = None,
    base_model: str | None = None,
    adapter: str | None = None,
    evaluation_mode: str = "full_pipeline",
) -> dict[str, Path]:
    if bool(manifest) == bool(audio_dir):
        raise ValueError("provide exactly one of manifest or audio_dir")

    output_root = Path(output_dir)
    output_root.mkdir(parents=True, exist_ok=True)

    config = apply_backend_overrides(
        load_pipeline_config(config_path),
        backend=backend,
        model=model,
        checkpoint=checkpoint,
        device=device,
        base_model=base_model,
        adapter=adapter,
    )
    evaluation_modes = resolve_evaluation_modes(evaluation_mode)
    records = (
        load_manifest_records(
            manifest,
            limit=limit,
            audio_field=audio_field,
            text_field=text_field,
        )
        if manifest
        else collect_audio_records(audio_dir, limit=limit)
    )

    predictions_path = output_root / "predictions.jsonl"
    metrics_path = output_root / "metrics.json"
    summary_path = output_root / "summary.json"

    prediction_rows: list[dict[str, Any]] = []
    with predictions_path.open("w", encoding="utf-8") as file:
        for mode in evaluation_modes:
            pipeline = build_pipeline(make_evaluation_config(config, mode))
            try:
                for record in tqdm(records, desc=f"evaluating-{mode}"):
                    started = time.perf_counter()
                    result = pipeline.run(record.audio)
                    process_seconds = time.perf_counter() - started
                    audio_seconds = _safe_probe_audio_seconds(record.audio)
                    row = {
                        "audio": record.audio,
                        "reference": record.reference,
                        "raw_prediction": result.asr_text,
                        "prediction": result.final_text,
                        "asr_text": result.asr_text,
                        "punc_text": result.punc_text,
                        "rule_text": result.rule_text,
                        "final_text": result.final_text,
                        "source": record.metadata["source"],
                        "domain": record.metadata["domain"],
                        "speaker": record.metadata["speaker"],
                        "noise_level": record.metadata["noise_level"],
                        "subset": record.metadata["subset"],
                        "model_name": model_name,
                        "backend": result.asr_backend,
                        "asr_backend": result.asr_backend,
                        "postprocess": mode,
                        "triggered_rules": result.triggered_rules,
                        "degradation_chain": result.degradation_chain,
                        "evidence": result.evidence,
                        "validator": result.validator,
                        "audio_seconds": audio_seconds,
                        "process_seconds": process_seconds,
                    }
                    prediction_rows.append(row)
                    file.write(json.dumps(row, ensure_ascii=False))
                    file.write("\n")
            finally:
                del pipeline
                gc.collect()

    keywords = _load_keywords(Path(keywords_path))
    metrics = _metric_rows(prediction_rows, keywords)
    metrics_path.write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    summary_path.write_text(
        json.dumps(_summary(prediction_rows, keywords), ensure_ascii=False, indent=2),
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


def _safe_probe_audio_seconds(audio: str) -> float:
    try:
        return probe_audio_seconds(audio)
    except Exception:
        return 0.0


def _metric_rows(rows: list[dict[str, Any]], keywords: list[str]) -> list[dict[str, Any]]:
    metrics = []
    has_reference = any(str(row["reference"]).strip() for row in rows)
    for row in rows:
        reference = str(row["reference"])
        prediction = str(row["prediction"])
        audio_seconds = float(row["audio_seconds"])
        process_seconds = float(row["process_seconds"])
        base = {
            "audio": row["audio"],
            "model_name": row.get("model_name", ""),
            "backend": row.get("backend", row.get("asr_backend", "")),
            "postprocess": row.get("postprocess", ""),
            "reference": reference,
            "prediction": prediction,
            "audio_seconds": audio_seconds,
            "process_seconds": process_seconds,
        }
        if has_reference and reference:
            base.update(
                {
                    "cer": cer(reference, prediction),
                    "wer": wer(reference, prediction),
                    "keyword_recall": keyword_recall(reference, prediction, keywords),
                    "rtf": rtf(process_seconds, audio_seconds) if audio_seconds > 0 else None,
                }
            )
        else:
            base.update(
                {
                    "cer": None,
                    "wer": None,
                    "keyword_recall": None,
                    "rtf": rtf(process_seconds, audio_seconds) if audio_seconds > 0 else None,
                }
            )
        metrics.append(base)
    return metrics


def _summary(rows: list[dict[str, Any]], keywords: list[str]) -> dict[str, Any]:
    labeled_rows = [row for row in rows if str(row["reference"]).strip()]
    if labeled_rows and len(labeled_rows) == len(rows):
        summary = summarize_prediction_rows(rows, keywords)
        summary["by_postprocess"] = _summarize_by_postprocess(rows, keywords)
        return summary
    if labeled_rows:
        summary = {
            "overall": summarize_prediction_rows(labeled_rows, keywords)["overall"],
            "groups": summarize_prediction_rows(labeled_rows, keywords)["groups"],
            "unlabeled": _aggregate_unlabeled(
                [row for row in rows if not str(row["reference"]).strip()]
            ),
        }
        summary["by_postprocess"] = _summarize_by_postprocess(labeled_rows, keywords)
        return summary
    summary = {
        "overall": _aggregate_unlabeled(rows),
        "groups": {
            key: _aggregate_unlabeled(group_rows)
            for key, group_rows in sorted(_group_unlabeled(rows).items())
        },
    }
    summary["by_postprocess"] = {
        key: _aggregate_unlabeled(group_rows)
        for key, group_rows in sorted(_group_by_field(rows, "postprocess").items())
    }
    return summary


def _summarize_by_postprocess(
    rows: list[dict[str, Any]],
    keywords: list[str],
) -> dict[str, Any]:
    return {
        key: summarize_prediction_rows(group_rows, keywords)["overall"]
        for key, group_rows in sorted(_group_by_field(rows, "postprocess").items())
    }


def _group_by_field(
    rows: list[dict[str, Any]],
    field: str,
) -> dict[str, list[dict[str, Any]]]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        value = row.get(field) or "unknown"
        groups[str(value)].append(row)
    return groups


def _group_unlabeled(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        key = "|".join(
            f"{field}={row.get(field) or 'unknown'}"
            for field in ("source", "domain", "postprocess")
        )
        groups[key].append(row)
    return groups


def _aggregate_unlabeled(rows: list[dict[str, Any]]) -> dict[str, Any]:
    rtfs = [
        rtf(float(row["process_seconds"]), float(row["audio_seconds"]))
        for row in rows
        if float(row["audio_seconds"]) > 0
    ]
    return {
        "count": len(rows),
        "mean_cer": None,
        "mean_wer": None,
        "mean_rtf": sum(rtfs) / len(rtfs) if rtfs else None,
        "keyword_recall": {
            "reference_keywords": 0,
            "matched_keywords": 0,
            "recall": None,
        },
    }


def main() -> None:
    args = parse_args()
    manifest = args.manifest
    audio_dir = args.audio_dir
    if manifest is None and audio_dir is None:
        manifest = DEFAULT_MANIFEST
    outputs = run_evaluation(
        config_path=args.config,
        manifest=manifest,
        audio_dir=audio_dir,
        output_dir=args.output_dir,
        model_name=args.model_name,
        limit=args.limit,
        audio_field=args.audio_field,
        text_field=args.text_field,
        keywords_path=args.keywords,
        backend=args.backend,
        model=args.model,
        checkpoint=args.checkpoint,
        device=args.device,
        base_model=args.base_model,
        adapter=args.adapter,
        evaluation_mode=args.evaluation_mode,
    )
    for name, path in outputs.items():
        print(f"{name}: {path}")


if __name__ == "__main__":
    main()
