#!/usr/bin/env python3
"""Download a Whisper model snapshot into the project models directory."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


REPO_ROOT = Path(__file__).resolve().parents[1]


def default_output_dir(model_id: str) -> Path:
    return REPO_ROOT / "models" / model_id


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download a Hugging Face Whisper model for local training.",
    )
    parser.add_argument(
        "model_id",
        nargs="?",
        default="openai/whisper-medium",
        help="Hugging Face model id, e.g. openai/whisper-medium or openai/whisper-large-v3",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Local directory. Defaults to models/<model_id> under the project root.",
    )
    parser.add_argument(
        "--endpoint",
        default=None,
        help="Optional HF_ENDPOINT value, e.g. https://hf-mirror.com",
    )
    parser.add_argument(
        "--revision",
        default=None,
        help="Optional model revision/branch/commit.",
    )
    return parser.parse_args()


def download_model(
    model_id: str,
    output_dir: str | Path | None = None,
    endpoint: str | None = None,
    revision: str | None = None,
) -> Path:
    if endpoint:
        os.environ["HF_ENDPOINT"] = endpoint

    from huggingface_hub import snapshot_download

    destination = Path(output_dir) if output_dir else default_output_dir(model_id)
    if not destination.is_absolute():
        destination = REPO_ROOT / destination
    destination.mkdir(parents=True, exist_ok=True)

    snapshot_download(
        repo_id=model_id,
        revision=revision,
        local_dir=destination,
        local_dir_use_symlinks=False,
        resume_download=True,
    )
    return destination


def main() -> None:
    args = parse_args()
    destination = download_model(
        model_id=args.model_id,
        output_dir=args.output_dir,
        endpoint=args.endpoint,
        revision=args.revision,
    )
    print(f"Model ready: {destination}")


if __name__ == "__main__":
    main()
