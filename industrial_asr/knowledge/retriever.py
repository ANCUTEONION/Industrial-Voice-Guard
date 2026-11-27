from __future__ import annotations

import re

from industrial_asr.knowledge.schema import EvidenceMatch, EvidencePackage, KnowledgeTerm
from industrial_asr.knowledge.store import KnowledgeStore


_PUNCT_RE = re.compile(r"[，。！？、；：,.!?;:#号\s]+")


class KnowledgeRetriever:
    def __init__(self, store: KnowledgeStore, top_k: int = 8, min_score: float = 1.0):
        self.store = store
        self.top_k = top_k
        self.min_score = min_score

    def retrieve(self, text: str) -> EvidencePackage:
        compact_text = _compact(text)
        matches: list[EvidenceMatch] = []
        for term in self.store.terms:
            matched_aliases = _matched_items(
                compact_text,
                [term.canonical, *term.aliases, *term.lookup_only_aliases],
            )
            matched_contexts = _matched_items(compact_text, term.context_triggers)
            score = _score(term, matched_aliases, matched_contexts)
            if score >= self.min_score:
                matches.append(
                    EvidenceMatch(
                        term=term,
                        matched_aliases=matched_aliases,
                        matched_contexts=matched_contexts,
                        score=score,
                    )
                )
        matches.sort(key=lambda item: (-item.score, -item.term.priority, item.term.canonical))
        return EvidencePackage(query_text=text, matches=matches[: self.top_k])


def _compact(text: str) -> str:
    return _PUNCT_RE.sub("", str(text)).lower()


def _matched_items(compact_text: str, candidates: list[str]) -> list[str]:
    out: list[str] = []
    for candidate in candidates:
        value = str(candidate).strip()
        if value and _compact(value) in compact_text:
            out.append(value)
    return out


def _score(term: KnowledgeTerm, aliases: list[str], contexts: list[str]) -> float:
    if not aliases and not contexts:
        return 0.0
    return float(len(aliases) * 10 + len(contexts) * 2 + term.priority)
