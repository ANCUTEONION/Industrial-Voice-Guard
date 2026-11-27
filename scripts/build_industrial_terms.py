#!/usr/bin/env python3
"""Build industrial term bank and TTS text prompts from configured sources."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import urllib.request
from pathlib import Path
import re
from typing import Any, Iterable
from urllib.parse import quote, urlsplit, urlunsplit

import yaml

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from industrial_asr.terms.knowledge_base import (
    TermEntry,
    extract_terms_from_markdown,
    generate_tts_templates,
    merge_terms,
    normalize_term_text,
    write_terms_jsonl,
    write_tts_csv,
)
from industrial_asr.terms.alias_policy import (
    lookup_only_aliases_for,
    generated_lookup_aliases as policy_generated_lookup_aliases,
    is_blocked_alias as policy_is_blocked_alias,
    is_lookup_only_alias as policy_is_lookup_only_alias,
)

BLOCKED_SEED_CANONICALS = {
    "mapping",
    "X20IF10431",
    "包衣机",
}

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build industrial ASR term bank and MiniMax TTS text CSV.",
    )
    parser.add_argument("--config", default="configs/industrial_terms.yaml")
    parser.add_argument("--offline", action="store_true", help="Use only local seed files.")
    return parser.parse_args()


def quote_url(url: str) -> str:
    parts = urlsplit(url)
    return urlunsplit(
        (
            parts.scheme,
            parts.netloc,
            quote(parts.path, safe="/%:"),
            quote(parts.query, safe="=&%:"),
            parts.fragment,
        )
    )


def fetch_text(url: str, timeout: int = 30) -> str:
    request = urllib.request.Request(quote_url(url), headers={"User-Agent": "industrial-asr-term-builder/0.1"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read().decode("utf-8", errors="replace")


def entries_from_alias_json(path: str | Path) -> list[TermEntry]:
    alias_path = Path(path)
    if not alias_path.exists():
        return []
    raw = json.loads(alias_path.read_text(encoding="utf-8"))
    entries: list[TermEntry] = []
    for canonical, aliases in raw.items():
        normalized_canonical = normalize_term_text(str(canonical))
        if normalized_canonical in BLOCKED_SEED_CANONICALS:
            continue
        alias_list = [str(alias) for alias in aliases] if isinstance(aliases, list) else [str(aliases)]
        entries.append(
            TermEntry(
                canonical=normalized_canonical,
                aliases=sorted({normalize_term_text(alias) for alias in alias_list if str(alias).strip()}),
                zh_name="",
                category="seed.sample_alias",
                source="local",
                source_url=str(alias_path),
                priority=5,
                examples=[],
                tts_templates=[],
            )
        )
    return entries


def entries_from_sample_text(path: str | Path) -> list[TermEntry]:
    sample_path = Path(path)
    if not sample_path.exists():
        return []
    markdown = sample_path.read_text(encoding="utf-8")
    return extract_terms_from_markdown(
        markdown,
        source="sample_programs",
        source_url=str(sample_path),
    )


def entries_from_manual_terms(rows: list[dict[str, Any]]) -> list[TermEntry]:
    entries: list[TermEntry] = []
    for row in rows:
        canonical = normalize_term_text(str(row["canonical"]))
        aliases = [
            normalize_term_text(str(alias))
            for alias in row.get("aliases", [])
            if str(alias).strip()
        ]
        entries.append(
            TermEntry(
                canonical=canonical,
                aliases=sorted({alias for alias in aliases if alias and alias != canonical}),
                zh_name=str(row.get("zh_name", "")),
                category=str(row.get("category", "industrial.term")),
                source=str(row.get("source", "manual_seed")),
                source_url=str(row.get("source_url", "configs/industrial_terms.yaml")),
                priority=int(row.get("priority", 5)),
                examples=[str(example) for example in row.get("examples", [])],
                tts_templates=[str(text) for text in row.get("tts_templates", [])],
            )
        )
    return entries


def entries_from_review_csv(
    path: str | Path,
    accepted_statuses: set[str] | None = None,
) -> tuple[list[TermEntry], dict[str, set[str]]]:
    review_path = Path(path)
    if not review_path.exists():
        return [], {}

    accepted = accepted_statuses or {"approved", "accept", "accepted"}
    entries: list[TermEntry] = []
    lookup_only: dict[str, set[str]] = {}
    with review_path.open("r", encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            if row.get("review_status", "").strip().lower() not in accepted:
                continue
            canonical = normalize_term_text(row.get("canonical", ""))
            if not canonical:
                continue
            postprocess_aliases = _split_alias_field(row.get("postprocess_aliases", ""))
            lookup_aliases = _split_alias_field(row.get("lookup_only_aliases", ""))
            aliases = sorted(
                {
                    normalize_term_text(alias)
                    for alias in [*postprocess_aliases, *lookup_aliases]
                    if alias.strip()
                }
            )
            if lookup_aliases:
                lookup_only.setdefault(canonical, set()).update(
                    normalize_term_text(alias) for alias in lookup_aliases if alias.strip()
                )
            entries.append(
                TermEntry(
                    canonical=canonical,
                    aliases=[alias for alias in aliases if alias != canonical],
                    zh_name="",
                    category=row.get("category", "industrial.term") or "industrial.term",
                    source="reviewed_generated",
                    source_url=row.get("source_urls", ""),
                    priority=_priority_from_score(row.get("score", "")),
                    examples=_split_evidence_field(row.get("evidence", "")),
                    tts_templates=[],
                )
            )
    return entries, lookup_only


def write_alias_json(
    path: str | Path,
    entries: list[TermEntry],
    extra_lookup_only_aliases: dict[str, set[str]] | None = None,
) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, list[str]] = {}
    duplicated_aliases = _postprocess_duplicate_aliases(entries, extra_lookup_only_aliases)
    for entry in sorted(entries, key=lambda item: item.canonical.lower()):
        variants = sorted(
            {
                alias
                for alias in entry.aliases
                if alias
                and alias != entry.canonical
                and not is_blocked_alias(entry, alias)
                and alias not in duplicated_aliases
                and not is_lookup_only_alias(entry, alias, extra_lookup_only_aliases)
            }
        )
        payload[entry.canonical] = variants
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def write_lookup_alias_json(path: str | Path, entries: list[TermEntry]) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, list[str]] = {}
    for entry in sorted(entries, key=lambda item: item.canonical.lower()):
        variants = [
            entry.canonical,
            *entry.aliases,
            *lookup_only_aliases_for(entry.canonical),
            *generated_lookup_aliases(entry),
        ]
        payload[entry.canonical] = sorted(
            {
                variant
                for variant in variants
                if variant and (
                    variant == entry.canonical or not is_blocked_alias(entry, variant)
                )
            }
        )
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _postprocess_duplicate_aliases(
    entries: list[TermEntry],
    extra_lookup_only_aliases: dict[str, set[str]] | None = None,
) -> set[str]:
    alias_to_canonicals: dict[str, set[str]] = {}
    for entry in entries:
        for alias in entry.aliases:
            if not alias or alias == entry.canonical:
                continue
            if is_blocked_alias(entry, alias):
                continue
            if is_lookup_only_alias(entry, alias, extra_lookup_only_aliases):
                continue
            alias_to_canonicals.setdefault(alias, set()).add(entry.canonical)
    return {
        alias
        for alias, canonicals in alias_to_canonicals.items()
        if len(canonicals) > 1
    }


def is_lookup_only_alias(
    entry: TermEntry,
    alias: str,
    extra_lookup_only_aliases: dict[str, set[str]] | None = None,
) -> bool:
    return policy_is_lookup_only_alias(
        entry.canonical,
        alias,
        category=entry.category,
        extra_lookup_only_aliases=(extra_lookup_only_aliases or {}).get(
            entry.canonical,
            set(),
        ),
    )


def is_blocked_alias(entry: TermEntry, alias: str) -> bool:
    return policy_is_blocked_alias(entry.canonical, alias)


def generated_lookup_aliases(entry: TermEntry) -> list[str]:
    return policy_generated_lookup_aliases(entry.canonical, entry.category)


def _split_alias_field(value: str) -> list[str]:
    return [part.strip() for part in re.split(r"[;；|]", value or "") if part.strip()]


def _split_evidence_field(value: str) -> list[str]:
    return [part.strip() for part in (value or "").split("|") if part.strip()]


def _priority_from_score(value: str) -> int:
    try:
        score = int(float(value))
    except (TypeError, ValueError):
        return 3
    if score >= 10:
        return 5
    if score >= 5:
        return 4
    return 3


def _merge_lookup_only_maps(maps: Iterable[dict[str, set[str]]]) -> dict[str, set[str]]:
    merged: dict[str, set[str]] = {}
    for source in maps:
        for canonical, aliases in source.items():
            merged.setdefault(canonical, set()).update(aliases)
    return merged


def write_report(path: str | Path, report: dict[str, Any]) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


def ensure_templates(entries: list[TermEntry]) -> list[TermEntry]:
    updated: list[TermEntry] = []
    for entry in entries:
        templates = entry.tts_templates or generate_tts_templates(entry)
        updated.append(
            TermEntry(
                canonical=entry.canonical,
                aliases=entry.aliases,
                zh_name=entry.zh_name,
                category=entry.category,
                source=entry.source,
                source_url=entry.source_url,
                priority=entry.priority,
                examples=entry.examples,
                tts_templates=templates,
            )
        )
    return updated


def main() -> None:
    args = parse_args()
    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    entries: list[TermEntry] = []
    report: dict[str, Any] = {"sources": [], "local_seed_files": []}

    seed_terms = config.get("seed_terms", {})
    entries.extend(entries_from_alias_json(seed_terms.get("alias_json", "")))
    entries.extend(entries_from_manual_terms(seed_terms.get("manual_terms", [])))
    review_lookup_only_maps: list[dict[str, set[str]]] = []
    for review_path in seed_terms.get("reviewed_candidates", []):
        review_entries, review_lookup_only = entries_from_review_csv(review_path)
        entries.extend(review_entries)
        review_lookup_only_maps.append(review_lookup_only)
    for sample_path in seed_terms.get("sample_texts", []):
        sample_entries = entries_from_sample_text(sample_path)
        entries.extend(sample_entries)
        report["local_seed_files"].append({"path": sample_path, "entries": len(sample_entries)})

    if not args.offline:
        for source_cfg in config.get("sources", []):
            url = source_cfg["url"]
            try:
                markdown = fetch_text(url)
            except Exception as exc:
                report["sources"].append({"url": url, "status": "error", "error": str(exc)})
                continue
            source_entries = extract_terms_from_markdown(
                markdown,
                source=source_cfg.get("source", source_cfg.get("name", "web")),
                source_url=url,
            )
            entries.extend(source_entries)
            report["sources"].append({"url": url, "status": "ok", "entries": len(source_entries)})

    merged = ensure_templates(merge_terms(entries))
    extra_lookup_only_aliases = _merge_lookup_only_maps(review_lookup_only_maps)
    outputs = config["outputs"]
    write_terms_jsonl(outputs["terms_jsonl"], merged)
    write_alias_json(outputs["aliases_json"], merged, extra_lookup_only_aliases)
    if outputs.get("lookup_aliases_json"):
        write_lookup_alias_json(outputs["lookup_aliases_json"], merged)
    write_tts_csv(outputs["tts_csv"], merged)
    report["term_count"] = len(merged)
    report["tts_text_count"] = sum(len(entry.tts_templates) for entry in merged)
    write_report(outputs["crawl_report"], report)
    print(f"terms: {outputs['terms_jsonl']} ({report['term_count']})")
    print(f"aliases: {outputs['aliases_json']}")
    if outputs.get("lookup_aliases_json"):
        print(f"lookup aliases: {outputs['lookup_aliases_json']}")
    print(f"tts: {outputs['tts_csv']} ({report['tts_text_count']})")
    print(f"report: {outputs['crawl_report']}")


if __name__ == "__main__":
    main()
