#!/usr/bin/env python3
"""Evaluate trained Whisper LoRA weights on sample_programs human voice samples."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from industrial_asr.data.manifest import ManifestRow, write_manifest  # noqa: E402
from industrial_asr.eval.metrics import cer, keyword_recall, rtf, wer  # noqa: E402
from industrial_asr.eval.summarize_predictions import summarize_prediction_rows  # noqa: E402
from scripts.transcribe_lora_batch import transcribe_batch  # noqa: E402


AUDIO_SUFFIXES = {".mp3", ".wav", ".flac", ".m4a"}
NUMBERED_REFERENCE_RE = re.compile(r"^\s*(\d+)\s*[.．、]\s*(.+?)\s*$")
TRAILING_INDEX_RE = re.compile(r"^(?P<prefix>.+)-(?P<index>\d+)$")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate a Whisper LoRA adapter on sample_programs human samples.",
    )
    parser.add_argument("--sample-root", default="sample_programs/人声样本")
    parser.add_argument(
        "--references",
        default="sample_programs/人声样本/测试语音文本原稿.txt",
    )
    parser.add_argument("--base-model", default="models/openai/whisper-medium")
    parser.add_argument(
        "--adapter",
        default="outputs/models/whisper-medium-industrial-lora-stage2",
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--model-name", default="whisper-medium-industrial-lora-stage2")
    parser.add_argument(
        "--output-dir",
        default="outputs/evaluations/human_samples_stage2",
    )
    parser.add_argument(
        "--keywords",
        default="data/terms/industrial_terms.json",
        help="Optional keyword JSON used for keyword recall in summary.",
    )
    parser.add_argument("--language", default="Chinese")
    parser.add_argument("--task", default="transcribe")
    parser.add_argument("--no-postprocess", action="store_true")
    return parser.parse_args()


def load_numbered_references(path: str | Path) -> dict[int, str]:
    references: dict[int, str] = {}
    for line_number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        match = NUMBERED_REFERENCE_RE.match(line)
        if not match:
            raise ValueError(f"{path}: line {line_number}: expected numbered reference text")
        references[int(match.group(1))] = match.group(2)
    if not references:
        raise ValueError(f"{path}: no numbered references found")
    return references


def build_manifest_rows(sample_root: str | Path, references: dict[int, str]) -> list[ManifestRow]:
    root = Path(sample_root)
    audio_paths = sorted(
        [path for path in root.rglob("*") if path.is_file() and path.suffix.lower() in AUDIO_SUFFIXES],
        key=_audio_sort_key,
    )
    rows: list[ManifestRow] = []
    for audio_path in audio_paths:
        match = TRAILING_INDEX_RE.match(audio_path.stem)
        if not match:
            continue
        reference_index = int(match.group("index"))
        if reference_index not in references:
            raise ValueError(f"missing reference text for audio index {reference_index}: {audio_path}")
        speaker_prefix = match.group("prefix")
        rows.append(
            ManifestRow(
                audio=str(audio_path),
                text=references[reference_index],
                speaker=f"{audio_path.parent.name}/{speaker_prefix}",
                domain="human_sample",
                noise_level="human_voice",
                source="sample_programs",
            )
        )
    if not rows:
        raise ValueError(f"no supported audio files found under {root}")
    return rows


def run_evaluation(
    sample_root: str | Path,
    reference_path: str | Path,
    output_dir: str | Path,
    base_model: str | Path,
    adapter: str | Path,
    device: str,
    model_name: str,
    language: str = "Chinese",
    task: str = "transcribe",
    postprocess: bool = True,
    keywords_path: str | Path = "data/terms/industrial_terms.json",
) -> dict[str, Path]:
    output_root = Path(output_dir)
    output_root.mkdir(parents=True, exist_ok=True)

    references = load_numbered_references(reference_path)
    rows = build_manifest_rows(sample_root, references)
    manifest_path = output_root / "human_samples_manifest.jsonl"
    predictions_path = output_root / "predictions.jsonl"
    metrics_path = output_root / "metrics.json"
    summary_path = output_root / "summary.json"

    write_manifest(manifest_path, rows)
    transcribe_batch(
        base_model=base_model,
        adapter=adapter,
        device=device,
        manifest=manifest_path,
        output=predictions_path,
        model_name=model_name,
        language=language,
        task=task,
        postprocess=postprocess,
    )
    prediction_rows = _read_jsonl(predictions_path)
    keywords = _load_keywords(Path(keywords_path))
    metrics_rows = _metric_rows(prediction_rows, keywords)
    metrics_path.write_text(
        json.dumps(metrics_rows, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    summary_path.write_text(
        json.dumps(summarize_prediction_rows(prediction_rows, keywords), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return {
        "manifest": manifest_path,
        "predictions": predictions_path,
        "metrics": metrics_path,
        "summary": summary_path,
    }


def _audio_sort_key(path: Path) -> tuple[str, str, int, str]:
    match = TRAILING_INDEX_RE.match(path.stem)
    if not match:
        return (path.parent.as_posix(), path.stem, 0, path.name)
    return (
        path.parent.as_posix(),
        match.group("prefix"),
        int(match.group("index")),
        path.name,
    )


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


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
        sample_root=args.sample_root,
        reference_path=args.references,
        output_dir=args.output_dir,
        base_model=args.base_model,
        adapter=args.adapter,
        device=args.device,
        model_name=args.model_name,
        language=args.language,
        task=args.task,
        postprocess=not args.no_postprocess,
        keywords_path=args.keywords,
    )
    for name, path in outputs.items():
        print(f"{name}: {path}")


if __name__ == "__main__":
    main()
