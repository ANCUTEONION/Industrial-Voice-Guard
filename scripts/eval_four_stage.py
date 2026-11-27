"""Evaluate four-stage pipeline predictions."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from industrial_asr.eval.metrics import cer, wer  # type: ignore


def load_predictions(path: str) -> List[dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def keyword_recall(predictions: List[dict], keyword_dict: Dict[str, List[str]]) -> Dict[str, float]:
    """For each canonical term, check whether its variants or itself appear in prediction."""
    if not keyword_dict:
        return {}
    out = {}
    for canonical, variants in keyword_dict.items():
        forms = {canonical, *variants}
        total = 0
        hit = 0
        for p in predictions:
            ref = p.get("reference", "")
            pred = p.get("final_text", "")
            for form in forms:
                if form in ref:
                    total += 1
                    if form in pred:
                        hit += 1
                    break
        if total > 0:
            out[canonical] = hit / total
    return out


def summarize(predictions: List[dict], keyword_dict: Dict[str, List[str]]) -> dict:
    n = len(predictions)
    if n == 0:
        return {"count": 0}

    cer_vals = []
    wer_vals = []
    elapsed_vals = []
    for p in predictions:
        ref = p.get("reference", "")
        pred = p.get("final_text", "")
        cer_vals.append(cer(ref, pred))
        wer_vals.append(wer(ref, pred))
        elapsed_vals.append(p.get("elapsed_ms", 0))

    return {
        "count": n,
        "mean_cer": sum(cer_vals) / n,
        "mean_wer": sum(wer_vals) / n,
        "mean_elapsed_ms": sum(elapsed_vals) / n,
        "keyword_recall": keyword_recall(predictions, keyword_dict),
        "degradation_summary": _degradation_summary(predictions),
    }


def _degradation_summary(predictions: List[dict]) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for p in predictions:
        for tag in p.get("degradation_chain", []):
            key = tag.split(":", 1)[0]
            counts[key] = counts.get(key, 0) + 1
    return counts


def main(args: argparse.Namespace | None = None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--keyword-dict", default="")
    a = args or parser.parse_args()

    predictions = load_predictions(a.predictions)
    keyword_dict = {}
    if a.keyword_dict and Path(a.keyword_dict).exists():
        with open(a.keyword_dict, "r", encoding="utf-8") as f:
            keyword_dict = json.load(f)

    summary = summarize(predictions, keyword_dict)
    Path(a.output).parent.mkdir(parents=True, exist_ok=True)
    with open(a.output, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"Count: {summary['count']}")
    print(f"Mean CER: {summary.get('mean_cer', 0):.4f}")
    print(f"Mean WER: {summary.get('mean_wer', 0):.4f}")
    print(f"Keyword recall: {summary.get('keyword_recall', {})}")


if __name__ == "__main__":
    main()
