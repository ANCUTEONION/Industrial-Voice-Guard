#!/usr/bin/env python3
"""Build KeSpeech industrial keyword candidate JSONL rows."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from industrial_asr.data.dataset_builders import read_kaldi_mapping


DEFAULT_INCLUDE_KEYWORDS = (
    "工业",
    "制造",
    "设备",
    "电气",
    "回路",
    "传感器",
    "变频器",
    "生产线",
    "控制器",
    "电机",
    "轴承",
    "故障",
    "报警",
    "温度",
    "压力",
)

DEFAULT_EXCLUDE_KEYWORDS = (
    "互联网平台",
    "教育教学平台",
    "证券公司",
    "金融系统",
    "医疗系统",
    "游戏平台",
)


@dataclass(frozen=True)
class CandidateRuleSet:
    include_keywords: tuple[str, ...]
    exclude_keywords: tuple[str, ...]
    min_include_hits: int = 1

    def __post_init__(self) -> None:
        if self.min_include_hits < 1:
            raise ValueError("min_include_hits must be >= 1")


@dataclass(frozen=True)
class CandidateItem:
    utt_id: str
    text: str
    matched_keywords: list[str]


def read_kaldi_text(path: str | Path) -> list[tuple[str, str]]:
    return list(read_kaldi_mapping(path).items())


def _infer_kespeech_root(wav_scp_path: str | Path) -> Path:
    path = Path(wav_scp_path)
    for parent in path.parents:
        if parent.name == "Tasks":
            return parent.parent
    for parent in path.parents:
        if parent.name == "KeSpeech":
            return parent
    return path.parent


def resolve_wav_paths(
    wav_by_utt: dict[str, str],
    wav_scp_path: str | Path,
) -> dict[str, str]:
    kespeech_root = _infer_kespeech_root(wav_scp_path)
    resolved: dict[str, str] = {}
    for utt_id, wav_path in wav_by_utt.items():
        # Keep POSIX-absolute paths (leading "/") unchanged so behaviour is
        # consistent on Windows, where Path("/abs/b.wav").is_absolute() is False.
        if isinstance(wav_path, str) and wav_path.startswith("/"):
            resolved[utt_id] = wav_path
            continue
        path = Path(wav_path)
        if path.is_absolute():
            resolved[utt_id] = str(path)
        else:
            resolved[utt_id] = str(kespeech_root / path)
    return resolved


def filter_kaldi_text_rows(
    rows: Iterable[tuple[str, str]],
    rules: CandidateRuleSet,
) -> list[CandidateItem]:
    candidates: list[CandidateItem] = []
    for utt_id, text in rows:
        if any(keyword in text for keyword in rules.exclude_keywords):
            continue
        matched_keywords = [
            keyword for keyword in rules.include_keywords
            if keyword in text
        ]
        if len(matched_keywords) < rules.min_include_hits:
            continue
        candidates.append(
            CandidateItem(
                utt_id=utt_id,
                text=text,
                matched_keywords=matched_keywords,
            )
        )
    return candidates


def write_candidates(
    output: str | Path,
    candidates: Iterable[CandidateItem],
    wav_by_utt: dict[str, str],
    speaker_by_utt: dict[str, str],
) -> None:
    output_path = Path(output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file:
        for candidate in candidates:
            audio = wav_by_utt.get(candidate.utt_id)
            if not audio:
                continue
            row = {
                "audio": audio,
                "text": candidate.text,
                "speaker": speaker_by_utt.get(candidate.utt_id, "unknown"),
                "domain": "industrial_keyword_candidate",
                "noise_level": "unknown",
                "source": "kespeech_keyword_candidate",
                "matched_keywords": candidate.matched_keywords,
            }
            file.write(json.dumps(row, ensure_ascii=False) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build KeSpeech industrial keyword candidate JSONL rows."
    )
    parser.add_argument("--text", required=True, help="KeSpeech Kaldi text file.")
    parser.add_argument("--wav-scp", required=True, help="KeSpeech Kaldi wav.scp file.")
    parser.add_argument("--utt2spk", required=True, help="KeSpeech Kaldi utt2spk file.")
    parser.add_argument("--output", required=True, help="Output JSONL path.")
    parser.add_argument("--min-include-hits", type=int, default=1)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rules = CandidateRuleSet(
        include_keywords=DEFAULT_INCLUDE_KEYWORDS,
        exclude_keywords=DEFAULT_EXCLUDE_KEYWORDS,
        min_include_hits=args.min_include_hits,
    )
    candidates = filter_kaldi_text_rows(read_kaldi_text(args.text), rules)
    write_candidates(
        args.output,
        candidates,
        wav_by_utt=resolve_wav_paths(read_kaldi_mapping(args.wav_scp), args.wav_scp),
        speaker_by_utt=read_kaldi_mapping(args.utt2spk),
    )


if __name__ == "__main__":
    main()
