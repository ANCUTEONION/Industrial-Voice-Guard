#!/usr/bin/env python3
"""Transcribe a labeled manifest with a Whisper LoRA adapter."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from industrial_asr.audio.convert import probe_audio_seconds  # noqa: E402
from industrial_asr.data.manifest import read_manifest  # noqa: E402
from scripts.transcribe_lora import load_lora_transcriber  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Transcribe a labeled ASR manifest with Whisper LoRA.",
    )
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--manifest", required=True, help="Path to labeled manifest JSONL.")
    parser.add_argument("--output", required=True, help="Path to write prediction JSONL.")
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--language", default="Chinese")
    parser.add_argument("--task", default="transcribe")
    parser.add_argument("--no-postprocess", action="store_true")
    return parser.parse_args()


def transcribe_batch(
    base_model: str | Path,
    adapter: str | Path,
    device: str,
    manifest: str | Path,
    output: str | Path,
    model_name: str,
    language: str = "Chinese",
    task: str = "transcribe",
    postprocess: bool = True,
) -> None:
    transcriber = load_lora_transcriber(
        base_model=base_model,
        adapter=adapter,
        device=device,
        language=language,
        task=task,
    )
    rows = read_manifest(manifest)

    output_path = Path(output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file:
        for row in tqdm(rows, desc="transcribing-lora"):
            started = time.perf_counter()
            details = transcriber.transcribe_file_with_details(row.audio)
            process_seconds = time.perf_counter() - started
            raw_prediction = details["raw_prediction"]
            prediction = details["prediction"] if postprocess else raw_prediction
            result = {
                "audio": row.audio,
                "reference": row.text,
                "raw_prediction": raw_prediction,
                "prediction": prediction,
                "source": row.source,
                "domain": row.domain,
                "speaker": row.speaker,
                "noise_level": row.noise_level,
                "model_name": model_name,
                "postprocess": postprocess,
                "audio_seconds": probe_audio_seconds(row.audio),
                "process_seconds": process_seconds,
            }
            file.write(json.dumps(result, ensure_ascii=False))
            file.write("\n")


def run_batch(
    base_model: str | Path,
    adapter: str | Path,
    device: str,
    manifest: str | Path,
    output: str | Path,
    model_name: str,
    language: str = "Chinese",
    task: str = "transcribe",
    postprocess: bool = True,
) -> None:
    transcribe_batch(
        base_model=base_model,
        adapter=adapter,
        device=device,
        manifest=manifest,
        output=output,
        model_name=model_name,
        language=language,
        task=task,
        postprocess=postprocess,
    )


def main() -> None:
    args = parse_args()
    transcribe_batch(
        base_model=args.base_model,
        adapter=args.adapter,
        device=args.device,
        manifest=args.manifest,
        output=args.output,
        model_name=args.model_name,
        language=args.language,
        task=args.task,
        postprocess=not args.no_postprocess,
    )


if __name__ == "__main__":
    main()
