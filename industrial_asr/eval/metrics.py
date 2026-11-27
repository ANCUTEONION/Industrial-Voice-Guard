"""Evaluation metrics for industrial ASR outputs."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re

from jiwer import cer as jiwer_cer
from jiwer import wer as jiwer_wer


@dataclass(frozen=True)
class PredictionRow:
    audio: str
    reference: str
    prediction: str
    audio_seconds: float
    process_seconds: float


def cer(reference: str, prediction: str) -> float:
    """Return character error rate."""

    return float(jiwer_cer(reference, prediction))


def wer(reference: str, prediction: str) -> float:
    """Return word error rate with stable Latin/CJK token boundaries."""

    return float(jiwer_wer(_word_text(reference), _word_text(prediction)))


def keyword_recall(
    reference: str, prediction: str, keywords: list[str]
) -> dict[str, float | int]:
    """Count referenced keywords and how many are preserved in prediction."""

    reference_keywords = [keyword for keyword in keywords if keyword in reference]
    matched = sum(1 for keyword in reference_keywords if keyword in prediction)
    reference_count = len(reference_keywords)
    recall = matched / reference_count if reference_count else 1.0

    return {
        "reference_keywords": reference_count,
        "matched_keywords": matched,
        "recall": recall,
    }


def rtf(process_seconds: float, audio_seconds: float) -> float:
    """Return real-time factor."""

    if audio_seconds <= 0:
        raise ValueError("audio_seconds must be greater than 0")

    return process_seconds / audio_seconds


def model_size_mb(path: str | Path) -> float:
    """Return file or directory size in MB, rounded to 3 decimals."""

    model_path = Path(path)
    if model_path.is_dir():
        total_bytes = sum(file_path.stat().st_size for file_path in model_path.rglob("*") if file_path.is_file())
    else:
        total_bytes = model_path.stat().st_size

    return round(total_bytes / (1024 * 1024), 3)


_ASCII_ALNUM_RE = re.compile(r"[A-Za-z0-9]+")


def _word_text(text: str) -> str:
    return " ".join(_word_tokens(text))


def _word_tokens(text: str) -> list[str]:
    tokens: list[str] = []
    index = 0
    while index < len(text):
        char = text[index]
        if char.isspace():
            index += 1
            continue

        ascii_run = _ASCII_ALNUM_RE.match(text, index)
        if ascii_run:
            tokens.append(ascii_run.group(0))
            index = ascii_run.end()
            continue

        tokens.append(char)
        index += 1

    return tokens
