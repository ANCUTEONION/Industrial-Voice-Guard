#!/usr/bin/env python3
"""Generate industrial question texts from term JSONL rows."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Iterable


ANCHOR_QUESTIONS = (
    "压片机的供料靴底板调整时，什么情况下需要将铜质密封条更换为尼龙密封条？",
    "供料靴底板调整时需要注意什么？",
    "铜质密封条磨损后会影响哪些设备状态？",
    "尼龙密封条更换后需要重新调整供料靴底板吗？",
)


def load_terms(jsonl: str | Path) -> list[dict[str, Any]]:
    terms: list[dict[str, Any]] = []
    with Path(jsonl).open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            payload = json.loads(line)
            if not isinstance(payload, dict):
                raise ValueError(f"term row must be an object: {payload!r}")
            terms.append(payload)
    return terms


def generate_questions(terms: Iterable[dict[str, Any]]) -> list[str]:
    questions: list[str] = list(ANCHOR_QUESTIONS)
    for row in terms:
        canonical = str(row.get("canonical", "")).strip()
        if not canonical:
            continue
        questions.extend(
            [
                f"{canonical} 的使用方法是什么？",
                f"{canonical} 报错应该怎么排查？",
                f"现场需要检查 {canonical} 的哪些状态？",
            ]
        )

    return sorted(dict.fromkeys(questions))


def write_csv(path: str | Path, questions: Iterable[str]) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["text"])
        for question in questions:
            writer.writerow([question])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate industrial question text CSV from term JSONL rows.",
    )
    parser.add_argument(
        "--terms-jsonl",
        default="data/terms/industrial_terms.jsonl",
        help="Input industrial term JSONL path.",
    )
    parser.add_argument(
        "--output",
        default="voice_datasets/industrial_tts/stage2_question_texts.csv",
        help="Output CSV path.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    write_csv(args.output, generate_questions(load_terms(args.terms_jsonl)))


if __name__ == "__main__":
    main()
