#!/usr/bin/env python3
"""Export a merged Whisper model to CTranslate2 format."""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path
from typing import Any, Sequence

import yaml


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export a Whisper model to faster-whisper/CTranslate2 format.",
    )
    parser.add_argument("--config", help="Path to quantization YAML config.")
    parser.add_argument("--model", help="Path or Hugging Face ID of the input model.")
    parser.add_argument("--output", help="Directory to write the CTranslate2 model.")
    parser.add_argument("--quantization", help="CTranslate2 quantization mode.")
    args = parser.parse_args(argv)
    if not args.config and not (args.model and args.output and args.quantization):
        parser.error("either --config or --model, --output, and --quantization are required")
    return args


def build_converter_command(
    input_model: str | Path,
    output_model: str | Path,
    quantization: str,
) -> list[str]:
    return [
        "ct2-transformers-converter",
        "--model",
        str(input_model),
        "--output_dir",
        str(output_model),
        "--quantization",
        str(quantization),
        "--copy_files",
        "tokenizer.json",
        "preprocessor_config.json",
    ]


def export(config: str | Path) -> None:
    config_data = _read_config(config)
    command = build_converter_command(
        config_data["input_model"],
        config_data["output_model"],
        config_data["quantization"],
    )
    subprocess.run(command, check=True)


def export_direct(input_model: str | Path, output_model: str | Path, quantization: str) -> None:
    command = build_converter_command(input_model, output_model, quantization)
    subprocess.run(command, check=True)


def export_faster_whisper(config: str | Path) -> None:
    export(config)


def _read_config(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as file:
        data = yaml.safe_load(file)
    return data or {}


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    if args.config:
        export(args.config)
        return
    export_direct(args.model, args.output, args.quantization)


if __name__ == "__main__":
    main()
