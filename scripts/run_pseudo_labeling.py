#!/usr/bin/env python3
"""Generate pseudo-labels for an unlabeled ASR manifest."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from industrial_asr.training.pseudo_label import generate_pseudo_labels  # noqa: E402


DEFAULT_INITIAL_PROMPT = "你现在识别的语音包含工业设备、制药设备、运动控制和贝加莱相关专业术语。识别结束后请使用简体中文输出。"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate teacher pseudo-labels from an unlabeled ASR manifest.",
    )
    parser.add_argument("--input-manifest", required=True, type=Path)
    parser.add_argument("--output-manifest", required=True, type=Path)
    parser.add_argument("--model-name", default="large-v3")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--language", default="zh")
    parser.add_argument(
        "--terms-path",
        default=Path("data/terms/industrial_terms.json"),
        type=Path,
    )
    parser.add_argument("--initial-prompt", default=DEFAULT_INITIAL_PROMPT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    generate_pseudo_labels(
        input_manifest=args.input_manifest,
        output_manifest=args.output_manifest,
        model_name=args.model_name,
        device=args.device,
        language=args.language,
        initial_prompt=args.initial_prompt,
        terms_path=args.terms_path,
    )


if __name__ == "__main__":
    main()
