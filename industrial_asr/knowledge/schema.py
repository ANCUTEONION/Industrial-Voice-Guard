from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from industrial_asr.terms.alias_policy import is_lookup_only_alias


def _unique(values: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for value in values:
        item = str(value).strip()
        if item and item not in seen:
            seen.add(item)
            out.append(item)
    return out


@dataclass(frozen=True)
class KnowledgeTerm:
    canonical: str
    aliases: list[str] = field(default_factory=list)
    lookup_only_aliases: list[str] = field(default_factory=list)
    category: str = ""
    context_triggers: list[str] = field(default_factory=list)
    priority: int = 1
    safe_replace: bool = True
    llm_allowed: bool = True
    examples: list[str] = field(default_factory=list)
    source: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "canonical", self.canonical.strip())
        object.__setattr__(self, "aliases", _unique(self.aliases))
        object.__setattr__(self, "lookup_only_aliases", _unique(self.lookup_only_aliases))
        object.__setattr__(self, "context_triggers", _unique(self.context_triggers))
        object.__setattr__(self, "examples", _unique(self.examples))
        if not self.canonical:
            raise ValueError("KnowledgeTerm.canonical must be non-empty")

    @property
    def search_terms(self) -> list[str]:
        return _unique(
            [
                self.canonical,
                *self.aliases,
                *self.lookup_only_aliases,
                *self.context_triggers,
            ]
        )

    def is_lookup_only_alias(self, alias: str) -> bool:
        alias_text = str(alias).strip()
        return (
            alias_text in self.lookup_only_aliases
            or is_lookup_only_alias(self.canonical, alias_text, self.category)
        )


@dataclass(frozen=True)
class EvidenceMatch:
    term: KnowledgeTerm
    matched_aliases: list[str]
    matched_contexts: list[str]
    score: float

    def to_prompt_line(self) -> str:
        aliases = ", ".join(
            alias for alias in self.term.aliases if not self.term.is_lookup_only_alias(alias)
        )
        lookup_only_matches = ", ".join(
            alias for alias in self.matched_aliases if self.term.is_lookup_only_alias(alias)
        )
        contexts = ", ".join(self.term.context_triggers)
        safe_matched_aliases = [
            alias
            for alias in self.matched_aliases
            if alias != self.term.canonical and not self.term.is_lookup_only_alias(alias)
        ]
        replacement_allowed = self.term.safe_replace and bool(safe_matched_aliases)
        return (
            f"{self.term.canonical}: aliases=[{aliases}], "
            f"lookup_only_matches=[{lookup_only_matches}], "
            f"context=[{contexts}], safe_replace={replacement_allowed}"
        )


@dataclass(frozen=True)
class EvidencePackage:
    query_text: str
    matches: list[EvidenceMatch]

    def allowed_canonicals(self) -> set[str]:
        return {match.term.canonical for match in self.matches if match.term.llm_allowed}

    def to_prompt_block(self) -> str:
        if not self.matches:
            return "(无相关工业术语证据)"
        return "\n".join(match.to_prompt_line() for match in self.matches)
