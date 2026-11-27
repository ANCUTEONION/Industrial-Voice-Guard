"""Grouped summaries for ASR prediction rows."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Iterable

from industrial_asr.eval.metrics import cer, keyword_recall, rtf, wer


GROUP_FIELDS = ("source", "domain", "postprocess")


def summarize_prediction_rows(
    rows: Iterable[dict[str, Any]],
    keywords: list[str],
) -> dict[str, Any]:
    """Return overall and grouped aggregate metrics for prediction rows."""

    scored_rows = [_score_row(row, keywords) for row in rows]
    return {
        "overall": _aggregate(scored_rows),
        "groups": _aggregate_groups(scored_rows),
    }


def _score_row(row: dict[str, Any], keywords: list[str]) -> dict[str, Any]:
    reference = str(row["reference"])
    prediction = str(row["prediction"])
    audio_seconds = float(row["audio_seconds"])
    process_seconds = float(row["process_seconds"])
    keyword_metrics = keyword_recall(reference, prediction, keywords)

    scored = dict(row)
    scored.update(
        {
            "cer": cer(reference, prediction),
            "wer": wer(reference, prediction),
            "rtf": rtf(process_seconds, audio_seconds) if audio_seconds > 0 else None,
            "_reference_keywords": int(keyword_metrics["reference_keywords"]),
            "_matched_keywords": int(keyword_metrics["matched_keywords"]),
        }
    )
    return scored


def _aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    count = len(rows)
    reference_keywords = sum(int(row["_reference_keywords"]) for row in rows)
    matched_keywords = sum(int(row["_matched_keywords"]) for row in rows)

    return {
        "count": count,
        "mean_cer": _mean(rows, "cer"),
        "mean_wer": _mean(rows, "wer"),
        "mean_rtf": _mean(rows, "rtf"),
        "keyword_recall": {
            "reference_keywords": reference_keywords,
            "matched_keywords": matched_keywords,
            "recall": (
                matched_keywords / reference_keywords
                if reference_keywords
                else 1.0
            ),
        },
    }


def _aggregate_groups(rows: list[dict[str, Any]]) -> dict[str, Any]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[_group_key(row)].append(row)

    return {
        key: _aggregate(group_rows)
        for key, group_rows in sorted(groups.items())
    }


def _group_key(row: dict[str, Any]) -> str:
    return "|".join(
        f"{field}={_group_value(row, field)}"
        for field in GROUP_FIELDS
    )


def _group_value(row: dict[str, Any], field: str) -> str:
    value = row.get(field)
    if value is None or value == "":
        return "unknown"
    return str(value)


def _mean(rows: list[dict[str, Any]], field: str) -> float | None:
    values = [row[field] for row in rows if row.get(field) is not None]
    if not values:
        return None
    return sum(float(value) for value in values) / len(values)
