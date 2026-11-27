"""Source discovery and candidate review helpers for industrial term expansion."""

from __future__ import annotations

import csv
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable
from urllib.parse import urldefrag, urljoin

import yaml

from industrial_asr.terms.knowledge_base import TermEntry, extract_terms_from_markdown, merge_terms


@dataclass(frozen=True)
class CandidateTerm:
    canonical: str
    category: str
    score: int
    source_count: int
    source_kinds: list[str]
    source_urls: list[str]
    evidence: list[str]
    review_status: str = "pending"


_LINK_RE = re.compile(r"\[[^\]]+\]\(([^)]+)\)")
_SUPPORTED_SOURCE_RE = re.compile(r"\.(?:md|pdf)$", re.IGNORECASE)


def parse_sidebar_links(markdown: str) -> list[str]:
    """Return unique relative Markdown/PDF links from a Docsify sidebar."""
    links: list[str] = []
    seen: set[str] = set()
    for match in _LINK_RE.finditer(markdown):
        href = match.group(1).strip()
        href, _fragment = urldefrag(href)
        if not href or href.startswith(("#", "http://", "https://", "mailto:")):
            continue
        if not _SUPPORTED_SOURCE_RE.search(href):
            continue
        normalized = href.lstrip("/")
        if normalized not in seen:
            seen.add(normalized)
            links.append(normalized)
    return links


def discover_sidebar_sources(
    links: Iterable[str],
    base_url: str,
    mirror_base_url: str | None = None,
    source: str = "brhelp_full",
    mirror_source: str = "gitee_full",
) -> list[dict[str, str]]:
    """Build source records for a primary Docsify site and optional raw mirror."""
    records: list[dict[str, str]] = []
    for index, link in enumerate(links, start=1):
        kind = _source_kind(link)
        records.append(
            {
                "name": f"{source}_{index:03d}",
                "source": source,
                "url": urljoin(base_url.rstrip("/") + "/", link),
                "kind": kind,
            }
        )
        if mirror_base_url:
            records.append(
                {
                    "name": f"{mirror_source}_{index:03d}",
                    "source": mirror_source,
                    "url": urljoin(mirror_base_url.rstrip("/") + "/", link),
                    "kind": kind,
                }
            )
    return records


def extract_pdf_text(path: str | Path, reader_factory: Any | None = None) -> str:
    """Extract text from a PDF path with pypdf, or an injected compatible reader."""
    pdf_path = Path(path)
    if reader_factory is None:
        try:
            from pypdf import PdfReader  # type: ignore
        except ImportError as exc:
            raise RuntimeError("PDF extraction requires pypdf. Install it in the sjc_asr environment.") from exc
        reader_factory = PdfReader

    with pdf_path.open("rb") as file:
        reader = reader_factory(file)
        page_texts = [page.extract_text() or "" for page in reader.pages]
    return "\n".join(text.strip() for text in page_texts if text and text.strip())


def generate_review_candidates(
    texts: Iterable[tuple[str, str, str, str]],
) -> list[CandidateTerm]:
    """Extract candidate terms from source texts for human review."""
    text_rows = list(texts)
    entries: list[TermEntry] = []
    for kind, source, source_url, text in text_rows:
        for entry in extract_terms_from_markdown(text, source=source, source_url=source_url):
            entries.append(
                TermEntry(
                    canonical=entry.canonical,
                    aliases=entry.aliases,
                    zh_name=entry.zh_name,
                    category=entry.category,
                    source=source,
                    source_url=source_url,
                    priority=entry.priority,
                    examples=entry.examples,
                    tts_templates=[],
                )
            )

    candidates: list[CandidateTerm] = []
    for entry in merge_terms(entries):
        source_urls = _split_joined(entry.source_url)
        source_kinds = sorted(
            {
                kind
                for kind, _source, source_url, _text in text_rows
                if source_url in source_urls
            }
        )
        evidence = entry.examples[:3] or _find_evidence(entry, text_rows)
        candidates.append(
            CandidateTerm(
                canonical=entry.canonical,
                category=entry.category,
                score=_candidate_score(entry, source_urls),
                source_count=len(source_urls),
                source_kinds=source_kinds,
                source_urls=source_urls,
                evidence=evidence,
                review_status="pending",
            )
        )
    return sorted(candidates, key=lambda item: (-item.score, item.canonical.lower()))


def write_candidate_review_csv(path: str | Path, candidates: Iterable[CandidateTerm]) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "canonical",
                "category",
                "score",
                "source_count",
                "source_kinds",
                "source_urls",
                "evidence",
                "review_status",
                "postprocess_aliases",
                "lookup_only_aliases",
            ],
        )
        writer.writeheader()
        for candidate in candidates:
            writer.writerow(
                {
                    "canonical": candidate.canonical,
                    "category": candidate.category,
                    "score": candidate.score,
                    "source_count": candidate.source_count,
                    "source_kinds": "; ".join(candidate.source_kinds),
                    "source_urls": "; ".join(candidate.source_urls),
                    "evidence": " | ".join(candidate.evidence),
                    "review_status": candidate.review_status,
                    "postprocess_aliases": "",
                    "lookup_only_aliases": "",
                }
            )


def write_discovered_sources_json(path: str | Path, sources: list[dict[str, str]]) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(sources, ensure_ascii=False, indent=2), encoding="utf-8")


def apply_review_policy(
    candidates: Iterable[CandidateTerm],
    auto_approve_min_score: int = 0,
) -> list[CandidateTerm]:
    updated: list[CandidateTerm] = []
    for candidate in candidates:
        status = candidate.review_status
        if auto_approve_min_score > 0 and candidate.score >= auto_approve_min_score:
            status = "approved"
        updated.append(
            CandidateTerm(
                canonical=candidate.canonical,
                category=candidate.category,
                score=candidate.score,
                source_count=candidate.source_count,
                source_kinds=candidate.source_kinds,
                source_urls=candidate.source_urls,
                evidence=candidate.evidence,
                review_status=status,
            )
        )
    return updated


def load_source_list(path: str | Path) -> list[dict[str, str]]:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    records: list[dict[str, str]] = []
    for row in raw.get("sources", []):
        url = str(row["url"])
        kind = str(row.get("kind", _kind_from_url(url)))
        records.append(
            {
                "name": str(row["name"]),
                "source": str(row.get("source", "official_pdf")),
                "url": url,
                "kind": kind,
            }
        )
    return records


def candidate_to_term_entry(candidate: CandidateTerm) -> TermEntry:
    priority = 5 if candidate.score >= 10 else 3
    return TermEntry(
        canonical=candidate.canonical,
        aliases=[],
        zh_name="",
        category=candidate.category,
        source="expanded_review",
        source_url="; ".join(candidate.source_urls),
        priority=priority,
        examples=candidate.evidence,
        tts_templates=[],
    )


def _source_kind(link: str) -> str:
    return "pdf" if link.lower().endswith(".pdf") else "markdown"


def _kind_from_url(url: str) -> str:
    return "pdf" if url.lower().split("?", 1)[0].endswith(".pdf") else "markdown"


def _split_joined(value: str) -> list[str]:
    return [part.strip() for part in value.split(";") if part.strip()]


def _candidate_score(entry: TermEntry, source_urls: list[str]) -> int:
    category_weight = {
        "product.motion.drive": 8,
        "product.motion.transport": 8,
        "communication.protocol": 6,
        "parameter": 6,
        "alarm.error": 5,
        "hardware.io": 4,
        "hardware.drive": 4,
        "software.platform": 4,
        "software.mapp": 4,
    }.get(entry.category, 2)
    return category_weight + entry.priority + len(source_urls) + min(len(entry.examples), 3)


def _find_evidence(entry: TermEntry, texts: list[tuple[str, str, str, str]]) -> list[str]:
    needles = [entry.canonical, *entry.aliases]
    if entry.category == "alarm.error":
        code = re.search(r"-?\d{3,10}", entry.canonical)
        if code:
            needles.append(code.group(0))
    evidence: list[str] = []
    for _kind, _source, _source_url, text in texts:
        for line in text.splitlines() or [text]:
            normalized = line.strip()
            if not normalized:
                continue
            if any(needle and needle.lower() in normalized.lower() for needle in needles):
                evidence.append(normalized[:160])
                break
        if len(evidence) >= 3:
            break
    return evidence
