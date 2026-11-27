"""Industrial term alias correction."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from industrial_asr.terms.alias_policy import is_blocked_alias, is_lookup_only_alias


class IndustrialTermCorrector:
    """Replace known ASR aliases with canonical industrial terms."""

    def __init__(self, replacements: dict[str, list[str]]):
        candidates: list[tuple[str, str]] = []
        alias_to_canonicals: dict[str, set[str]] = {}
        for canonical, aliases in replacements.items():
            canonical_text = str(canonical)
            for alias in aliases:
                alias_text = str(alias)
                if not alias_text or alias_text == canonical_text:
                    continue
                if is_blocked_alias(canonical_text, alias_text):
                    continue
                if is_lookup_only_alias(canonical_text, alias_text):
                    continue
                candidates.append((canonical_text, alias_text))
                alias_to_canonicals.setdefault(alias_text.casefold(), set()).add(
                    canonical_text
                )

        compiled: list[tuple[int, re.Pattern[str], str]] = []
        for canonical_text, alias_text in candidates:
            if len(alias_to_canonicals.get(alias_text.casefold(), set())) > 1:
                continue
            pattern = re.compile(re.escape(alias_text), re.IGNORECASE)
            compiled.append((len(alias_text), pattern, canonical_text))
        self._replacements = [
            (pattern, canonical)
            for _, pattern, canonical in sorted(
                compiled,
                key=lambda item: item[0],
                reverse=True,
            )
        ]

    @classmethod
    def from_json(cls, path: str | Path) -> "IndustrialTermCorrector":
        """Load canonical aliases from JSON object or row list."""
        with Path(path).open("r", encoding="utf-8") as f:
            data = json.load(f)
        return cls(_coerce_replacements(data))

    @classmethod
    def from_jsonl(cls, path: str | Path) -> "IndustrialTermCorrector":
        """Load canonical aliases from JSONL rows, skipping empty lines."""
        rows: list[Any] = []
        with Path(path).open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        return cls(_coerce_replacements(rows))

    @classmethod
    def default(cls) -> "IndustrialTermCorrector":
        """Load the first available project term list, or an empty corrector."""
        project_root = Path(__file__).resolve().parents[2]
        candidates = [
            (project_root / "data/terms/industrial_terms.json", cls.from_json),
            (project_root / "data/terms/industrial_terms.jsonl", cls.from_jsonl),
            (project_root / "industrial_asr/terms/industrial_terms.jsonl", cls.from_jsonl),
        ]
        for path, loader in candidates:
            if path.exists():
                return loader(path)
        return cls({})

    def correct(self, text: str) -> str:
        """Return text with known aliases replaced by canonical terms."""
        result = str(text)
        for pattern, canonical in self._replacements:
            result = _replace_outside_canonical(result, pattern, canonical)
        return result


def _coerce_replacements(data: Any) -> dict[str, list[str]]:
    if isinstance(data, dict):
        replacements: dict[str, list[str]] = {}
        for canonical, aliases in data.items():
            if isinstance(aliases, list):
                replacements[str(canonical)] = [str(alias) for alias in aliases]
            else:
                replacements[str(canonical)] = [str(aliases)]
        return replacements

    replacements = {}
    if isinstance(data, list):
        for row in data:
            if not isinstance(row, dict):
                continue
            canonical = row.get("canonical")
            aliases = row.get("aliases", [])
            if not canonical:
                continue
            if isinstance(aliases, list):
                replacements[str(canonical)] = [str(alias) for alias in aliases]
            elif aliases:
                replacements[str(canonical)] = [str(aliases)]
            else:
                replacements[str(canonical)] = []
    return replacements


def _replace_outside_canonical(
    text: str,
    alias_pattern: re.Pattern[str],
    canonical: str,
) -> str:
    canonical_spans = _literal_spans(text, canonical)
    if not canonical_spans:
        return alias_pattern.sub(canonical, text)

    def replace(match: re.Match[str]) -> str:
        if _span_inside_any(match.span(), canonical_spans):
            return match.group(0)
        return canonical

    return alias_pattern.sub(replace, text)


def _literal_spans(text: str, literal: str) -> list[tuple[int, int]]:
    if not literal:
        return []
    spans: list[tuple[int, int]] = []
    start = 0
    while True:
        index = text.find(literal, start)
        if index < 0:
            return spans
        spans.append((index, index + len(literal)))
        start = index + max(len(literal), 1)


def _span_inside_any(
    span: tuple[int, int],
    containers: list[tuple[int, int]],
) -> bool:
    start, end = span
    return any(
        container_start <= start and end <= container_end
        for container_start, container_end in containers
    )
