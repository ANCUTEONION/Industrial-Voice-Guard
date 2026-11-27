"""Lookup helpers for mapping user queries to industrial knowledge-base terms."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any


_PUNCTUATION_RE = re.compile(r"[，。！？、；：,.!?;:#号\s]+")


def load_lookup_map(path: str | Path) -> dict[str, list[str]]:
    """Load a canonical-term to query-alias mapping from JSON."""
    raw: dict[Any, Any] = json.loads(Path(path).read_text(encoding="utf-8"))
    lookup_map: dict[str, list[str]] = {}
    for canonical, aliases in raw.items():
        if isinstance(aliases, list):
            lookup_map[str(canonical)] = [str(alias) for alias in aliases]
        else:
            lookup_map[str(canonical)] = [str(aliases)]
    return lookup_map


def find_term_matches(text: str, lookup_map: dict[str, list[str]]) -> list[str]:
    """Return canonical terms whose aliases appear in a user query."""
    compact_text = _compact_for_lookup(text)
    matches: list[str] = []
    for canonical, aliases in lookup_map.items():
        candidates = [canonical, *aliases]
        if any(_compact_for_lookup(candidate) in compact_text for candidate in candidates if candidate):
            matches.append(canonical)
    return sorted(set(matches))


def _compact_for_lookup(text: str) -> str:
    return _PUNCTUATION_RE.sub("", str(text)).lower()
