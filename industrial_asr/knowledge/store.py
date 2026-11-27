from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import yaml

from industrial_asr.knowledge.schema import KnowledgeTerm
from industrial_asr.terms.alias_policy import (
    generated_lookup_aliases,
    is_blocked_alias,
    is_lookup_only_alias,
    lookup_only_aliases_for,
)


class KnowledgeStore:
    def __init__(self, terms: list[KnowledgeTerm]):
        self.terms = sorted(terms, key=lambda item: (-item.priority, item.canonical))
        self.by_canonical = {term.canonical: term for term in self.terms}

    @classmethod
    def from_path(cls, path: str | Path) -> "KnowledgeStore":
        source = Path(path)
        if not source.exists():
            return cls([])
        if source.suffix in {".yaml", ".yml"}:
            return cls(_terms_from_yaml(source))
        if source.suffix == ".json":
            return cls(_terms_from_json(source))
        if source.suffix == ".jsonl":
            return cls(_terms_from_jsonl(source))
        raise ValueError(f"unsupported knowledge file: {source}")


def _terms_from_yaml(path: Path) -> list[KnowledgeTerm]:
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    seed_terms = data.get("seed_terms", data)
    manual_terms = seed_terms.get("manual_terms", [])
    return [_term_from_mapping(row, source=str(path)) for row in manual_terms]


def _terms_from_json(path: Path) -> list[KnowledgeTerm]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict):
        terms = []
        for canonical, aliases in data.items():
            canonical_text = str(canonical)
            safe_aliases, lookup_only_aliases = _split_aliases(
                canonical_text,
                _as_str_list(aliases),
                "",
            )
            terms.append(
                KnowledgeTerm(
                    canonical=canonical_text,
                    aliases=safe_aliases,
                    lookup_only_aliases=lookup_only_aliases,
                    safe_replace=_default_safe_replace(canonical_text, ""),
                    source=str(path),
                )
            )
        return terms
    if isinstance(data, list):
        return [_term_from_mapping(row, source=str(path)) for row in data if isinstance(row, dict)]
    raise ValueError(f"{path}: expected dict or list JSON")


def _terms_from_jsonl(path: Path) -> list[KnowledgeTerm]:
    terms: list[KnowledgeTerm] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict):
            raise ValueError(f"{path}: line {line_number}: expected object")
        terms.append(_term_from_mapping(row, source=str(path)))
    return terms


def _term_from_mapping(row: dict[str, Any], source: str) -> KnowledgeTerm:
    canonical = str(row.get("canonical", ""))
    category = str(row.get("category", ""))
    safe_aliases, lookup_only_aliases = _split_aliases(
        canonical,
        _as_str_list(row.get("aliases", [])),
        category,
        _as_str_list(row.get("lookup_only_aliases", [])),
    )
    return KnowledgeTerm(
        canonical=canonical,
        aliases=safe_aliases,
        lookup_only_aliases=lookup_only_aliases,
        category=category,
        context_triggers=_as_str_list(row.get("context_triggers", [])),
        priority=int(row.get("priority", 1)),
        safe_replace=_coerce_bool(
            row["safe_replace"]
            if "safe_replace" in row
            else _default_safe_replace(canonical, category)
        ),
        llm_allowed=bool(row.get("llm_allowed", True)),
        examples=_as_str_list(row.get("examples", [])),
        source=str(row.get("source", source)),
        metadata={
            key: value
            for key, value in row.items()
            if key
            not in {
                "canonical",
                "aliases",
                "lookup_only_aliases",
                "category",
                "context_triggers",
                "priority",
                "safe_replace",
                "llm_allowed",
                "examples",
                "source",
            }
        },
    )


def _as_str_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [str(item) for item in value]
    return [str(value)]


def _default_safe_replace(canonical: str, category: str) -> bool:
    if category == "alarm.error":
        return False
    if re.fullmatch(r"Error\s+-?\d{3,10}", canonical):
        return False
    return True


def _split_aliases(
    canonical: str,
    aliases: list[str],
    category: str,
    extra_lookup_only_aliases: list[str] | None = None,
) -> tuple[list[str], list[str]]:
    lookup_only_seeds = set(extra_lookup_only_aliases or [])
    lookup_only_seeds.update(lookup_only_aliases_for(canonical))
    lookup_only_seeds.update(generated_lookup_aliases(canonical, category))

    safe_aliases: list[str] = []
    lookup_only_aliases: list[str] = []
    for alias in [*aliases, *sorted(lookup_only_seeds)]:
        alias_text = str(alias).strip()
        if not alias_text or alias_text == str(canonical).strip():
            continue
        if is_blocked_alias(canonical, alias_text):
            continue
        if is_lookup_only_alias(
            canonical,
            alias_text,
            category,
            extra_lookup_only_aliases=lookup_only_seeds,
        ):
            lookup_only_aliases.append(alias_text)
        else:
            safe_aliases.append(alias_text)
    return _unique(safe_aliases), _unique(lookup_only_aliases)


def _coerce_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() not in {"0", "false", "no", "off"}
    return bool(value)


def _unique(values: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for value in values:
        item = str(value).strip()
        if item and item not in seen:
            seen.add(item)
            out.append(item)
    return out
