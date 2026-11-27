#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def mine_candidate_aliases(
    rows: list[dict[str, Any]],
    min_confidence: float = 0.8,
) -> dict[str, list[str]]:
    candidates: dict[str, list[str]] = {}
    for row in rows:
        if float(row.get("confidence", 0.0)) < min_confidence:
            continue
        asr_text = str(row.get("asr_text", "")).strip()
        final_text = str(row.get("final_text", "")).strip()
        if not asr_text or not final_text or asr_text == final_text:
            continue
        for term in row.get("detected_terms", []):
            canonical = str(term).strip()
            if canonical and canonical in final_text and canonical not in asr_text:
                aliases = candidates.setdefault(canonical, [])
                if asr_text not in aliases:
                    aliases.append(asr_text)
    return candidates


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--min-confidence", type=float, default=0.8)
    args = parser.parse_args()

    candidates = mine_candidate_aliases(
        load_jsonl(args.input),
        min_confidence=args.min_confidence,
    )
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(
        json.dumps(candidates, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
