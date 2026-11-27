#!/usr/bin/env python3
"""Transcribe a labeled manifest with OpenAI Whisper."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import yaml
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from industrial_asr.audio.convert import probe_audio_seconds  # noqa: E402
from industrial_asr.data.manifest import read_manifest  # noqa: E402
from industrial_asr.inference.transcribe_openai import OpenAIWhisperTranscriber  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Transcribe a labeled ASR manifest with OpenAI Whisper.",
    )
    parser.add_argument("--config", required=True, help="Path to baseline YAML config.")
    parser.add_argument("--manifest", required=True, help="Path to labeled manifest JSONL.")
    parser.add_argument("--output", required=True, help="Path to write prediction JSONL.")
    return parser.parse_args()


def transcribe_batch(
    config: str | Path,
    manifest: str | Path,
    output: str | Path,
) -> None:
    config_data = _read_config(config)
    transcriber = OpenAIWhisperTranscriber(
        model_name=config_data["model_name"],
        device=config_data["device"],
        language=config_data["language"],
        initial_prompt=config_data["initial_prompt"],
        terms_path=config_data["terms_path"],
    )
    rows = read_manifest(manifest)

    output_path = Path(output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file:
        for row in tqdm(rows, desc="transcribing"):
            result = transcriber.transcribe(row.audio)
            result["reference"] = row.text
            result["audio_seconds"] = probe_audio_seconds(row.audio)
            file.write(json.dumps(result, ensure_ascii=False))
            file.write("\n")


def _read_config(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as file:
        data = yaml.safe_load(file)
    return data or {}


def main() -> None:
    args = parse_args()
    transcribe_batch(args.config, args.manifest, args.output)


if __name__ == "__main__":
    main()
