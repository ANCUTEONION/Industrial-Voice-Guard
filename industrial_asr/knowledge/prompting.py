from __future__ import annotations

from typing import Any

from industrial_asr.knowledge.schema import KnowledgeTerm
from industrial_asr.knowledge.store import KnowledgeStore

_ASR_PROMPT_EXCLUDED_CATEGORY_PREFIXES = ("process.",)
_ASR_PROMPT_EXCLUDED_CATEGORIES = {"hardware.sealing"}


def build_initial_prompt(store: KnowledgeStore, max_terms: int = 80) -> str:
    terms = _priority_terms(store, max_terms=max_terms)
    if not terms:
        return ""
    return "以下是ABB/贝加莱工业场景高频术语，转写时保持原始大小写和标准写法：" + "、".join(terms)


def build_hotwords(store: KnowledgeStore, max_terms: int = 120) -> str:
    return " ".join(build_hotword_list(store, max_terms=max_terms))


def build_hotword_list(store: KnowledgeStore, max_terms: int = 120) -> list[str]:
    words: list[str] = []
    selected_canonicals: list[str] = []
    for term in store.terms:
        if not _enabled_for_asr_prompt(term):
            continue
        if _is_redundant_child(term.canonical, selected_canonicals):
            continue
        _append_unique(selected_canonicals, term.canonical)
        for value in [term.canonical, *_explicit_asr_hotwords(term)]:
            _append_unique(words, value)
            if len(words) >= max_terms:
                return words
    return words


def _priority_terms(store: KnowledgeStore, max_terms: int) -> list[str]:
    out: list[str] = []
    for term in store.terms:
        if not _enabled_for_asr_prompt(term):
            continue
        if _is_redundant_child(term.canonical, out):
            continue
        _append_unique(out, term.canonical)
        if len(out) >= max_terms:
            break
    return out


def _enabled_for_asr_prompt(term: KnowledgeTerm) -> bool:
    if _coerce_bool(term.metadata.get("asr_prompt", True)) is False:
        return False
    if term.category in _ASR_PROMPT_EXCLUDED_CATEGORIES:
        return False
    return not term.category.startswith(_ASR_PROMPT_EXCLUDED_CATEGORY_PREFIXES)


def _explicit_asr_hotwords(term: KnowledgeTerm) -> list[str]:
    value = term.metadata.get("asr_hotwords", [])
    if value is None:
        return []
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    text = str(value).strip()
    return [text] if text else []


def _append_unique(values: list[str], value: str) -> None:
    item = str(value).strip()
    if item and item not in values:
        values.append(item)


def _is_redundant_child(canonical: str, selected: list[str]) -> bool:
    text = canonical.strip()
    for parent in selected:
        suffix = text.removeprefix(parent).strip()
        if suffix and suffix.replace(" ", "").isdigit():
            return True
    return False


def _coerce_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() not in {"0", "false", "no", "off"}
    return bool(value)
