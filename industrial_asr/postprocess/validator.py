from __future__ import annotations

import re
from dataclasses import dataclass

from industrial_asr.knowledge.schema import EvidencePackage


_PUNCT_RE = re.compile(r"[，。！？、；：,.!?;:#号\s]+")


@dataclass(frozen=True)
class ValidationResult:
    accepted: bool
    reason: str


class CorrectionValidator:
    def __init__(self, max_length_delta: float = 0.3):
        self.max_length_delta = max_length_delta

    def validate(
        self,
        before: str,
        after: str,
        evidence: EvidencePackage | None = None,
    ) -> ValidationResult:
        if not after:
            return ValidationResult(False, "empty_output")
        if "\n" in after:
            return ValidationResult(False, "multi_line")
        if not _length_ok(before, after, self.max_length_delta):
            return ValidationResult(False, "length_delta")
        if before == after:
            return ValidationResult(True, "unchanged")
        if evidence is not None and not evidence.matches:
            return ValidationResult(False, "no_evidence")
        if evidence is not None and not _supported_by_evidence(before, after, evidence):
            return ValidationResult(False, "unsupported_evidence")
        return ValidationResult(True, "accepted")


def _length_ok(before: str, after: str, max_delta: float) -> bool:
    if not before:
        return True
    lower = len(before) * (1 - max_delta)
    upper = len(before) * (1 + max_delta)
    return lower <= len(after) <= upper


def _supported_by_evidence(before: str, after: str, evidence: EvidencePackage) -> bool:
    before_compact = _compact(before)
    after_compact = _compact(after)
    if before_compact == after_compact:
        return True

    canonicalized = before_compact
    for match in evidence.matches:
        if not match.term.safe_replace:
            continue
        canonical = _compact(match.term.canonical)
        for alias in match.term.aliases:
            if match.term.is_lookup_only_alias(alias):
                continue
            alias_compact = _compact(alias)
            if alias_compact and alias_compact in canonicalized:
                canonicalized = canonicalized.replace(alias_compact, canonical)
    return canonicalized == after_compact


def _compact(text: str) -> str:
    return _PUNCT_RE.sub("", str(text)).lower()
