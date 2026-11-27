#!/usr/bin/env python3
"""Merge a PEFT LoRA adapter into a base model and save as HF format."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from peft import PeftModel
from transformers import WhisperForConditionalGeneration, WhisperProcessor

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))


def merge(base_model: str, adapter_path: str, output_dir: str) -> None:
    print(f"[merge] loading base model from {base_model}")
    base = WhisperForConditionalGeneration.from_pretrained(base_model)

    print(f"[merge] attaching adapter from {adapter_path}")
    model = PeftModel.from_pretrained(base, adapter_path)

    print("[merge] merging adapter weights into base")
    merged = model.merge_and_unload()

    Path(output_dir).mkdir(parents=True, exist_ok=True)
    print(f"[merge] saving merged model to {output_dir}")
    merged.save_pretrained(output_dir)

    # Copy tokenizer + processor files for downstream ct2 conversion
    try:
        processor = WhisperProcessor.from_pretrained(base_model)
        processor.save_pretrained(output_dir)
    except Exception as e:
        print(f"[merge] WARN: could not save processor: {e}")

    print("[merge] done")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    merge(args.base_model, args.adapter, args.output)


if __name__ == "__main__":
    main()
