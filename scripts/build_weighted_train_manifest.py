#!/usr/bin/env python3
"""Build a weighted stage-two training manifest from source JSONL manifests."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as file:
        for line in file:
            stripped = line.strip()
            if not stripped:
                continue
            rows.append(json.loads(stripped))
    return rows


def build_weighted_rows(
    source_rows: dict[str, list[dict[str, Any]]],
    target_counts: dict[str, int],
    seed: int,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    mixed_rows: list[dict[str, Any]] = []

    for source_name, target_count in sorted(target_counts.items()):
        rows = list(source_rows.get(source_name, []))
        if target_count < 0:
            raise ValueError(f"negative target_count for source: {source_name}")
        if target_count == 0:
            continue
        if not rows:
            raise ValueError(f"empty source for positive target_count: {source_name}")

        source_samples: list[dict[str, Any]] = []
        while len(source_samples) < target_count:
            shuffled = list(rows)
            rng.shuffle(shuffled)
            source_samples.extend(shuffled)

        for row in source_samples[:target_count]:
            weighted_row = dict(row)
            weighted_row["sample_weight_source"] = source_name
            mixed_rows.append(weighted_row)

    rng.shuffle(mixed_rows)
    return mixed_rows


def write_jsonl(path: str | Path, rows: list[dict[str, Any]]) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a weighted stage-two ASR training JSONL manifest."
    )
    parser.add_argument("--industrial", required=True)
    parser.add_argument("--kespeech", required=True)
    parser.add_argument("--aishell", required=True)
    parser.add_argument("--kespeech-candidates", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--industrial-count", type=int, default=30000)
    parser.add_argument("--kespeech-count", type=int, default=50000)
    parser.add_argument("--aishell-count", type=int, default=20000)
    parser.add_argument("--candidate-count", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=2026)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    source_rows = {
        "industrial": read_jsonl(args.industrial),
        "kespeech": read_jsonl(args.kespeech),
        "aishell": read_jsonl(args.aishell),
        "kespeech_candidate": read_jsonl(args.kespeech_candidates),
    }
    target_counts = {
        "industrial": args.industrial_count,
        "kespeech": args.kespeech_count,
        "aishell": args.aishell_count,
        "kespeech_candidate": args.candidate_count,
    }
    rows = build_weighted_rows(source_rows, target_counts, seed=args.seed)
    write_jsonl(args.output, rows)


if __name__ == "__main__":
    main()
