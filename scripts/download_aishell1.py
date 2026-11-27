#!/usr/bin/env python3
"""Download and extract AISHELL-1 into voice_datasets/AISHELL-1."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from industrial_asr.data.downloads import ensure_aishell1_downloaded


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download AISHELL-1 dataset.")
    parser.add_argument("--config", default="configs/datasets.yaml")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    aishell = config["aishell1"]
    marker = ensure_aishell1_downloaded(
        url=aishell["download_url"],
        archive_path=aishell["archive_path"],
        extract_dir=aishell["extract_dir"],
        marker_path=aishell["root"],
    )
    print(f"AISHELL-1 ready: {marker}")


if __name__ == "__main__":
    main()