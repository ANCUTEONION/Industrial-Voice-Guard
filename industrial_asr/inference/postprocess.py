"""Text normalization and industrial term post-processing."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from opencc import OpenCC

from industrial_asr.inference.term_corrector import IndustrialTermCorrector


_OPENCC = OpenCC("t2s")
_PUNCTUATION_RE = re.compile(r"[，。！？、；：,.!?;:]")
_WHITESPACE_RE = re.compile(r"\s+")


def load_term_map(path: str | Path) -> dict[str, list[str]]:
    """Load canonical-term -> variant list mapping.

    支持两种格式:
    - JSON dict: ``{canonical: [aliases]}``
    - JSONL: 每行 ``{"canonical": ..., "aliases": [...]}``(忽略其他字段)

    ``data/terms/industrial_terms.jsonl`` 是 JSONL 格式,原实现用
    ``json.load`` 读整体导致 "Extra data" 错误,此处兼容两种。
    """
    text = Path(path).read_text(encoding="utf-8").strip()
    if not text:
        return {}

    # 先尝试整体 JSON dict
    try:
        raw_terms = json.loads(text)
    except json.JSONDecodeError:
        raw_terms = None
    if isinstance(raw_terms, dict):
        term_map: dict[str, list[str]] = {}
        for canonical, variants in raw_terms.items():
            if isinstance(variants, list):
                term_map[str(canonical)] = [str(variant) for variant in variants]
            else:
                term_map[str(canonical)] = [str(variants)]
        return term_map

    # 否则按 JSONL 逐行解析
    term_map = {}
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        canonical = obj.get("canonical")
        if not canonical:
            continue
        aliases = obj.get("aliases", [])
        term_map[str(canonical)] = (
            [str(a) for a in aliases] if isinstance(aliases, list) else []
        )
    return term_map


def normalize_text(text: str, term_map: dict[str, list[str]]) -> str:
    """Normalize ASR text for industrial command recognition."""
    normalized = _OPENCC.convert(str(text))

    converted_term_map: dict[str, list[str]] = {}
    for canonical, variants in term_map.items():
        canonical_text = str(canonical)
        converted_term_map[canonical_text] = [_OPENCC.convert(str(variant)) for variant in variants]
    normalized = IndustrialTermCorrector(converted_term_map).correct(normalized)

    normalized = _PUNCTUATION_RE.sub(" ", normalized)
    normalized = _WHITESPACE_RE.sub(" ", normalized)
    return normalized.strip()
