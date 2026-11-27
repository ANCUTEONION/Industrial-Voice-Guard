#!/usr/bin/env python3
"""Discover more industrial term sources and export candidate review files."""

from __future__ import annotations

import argparse
import tempfile
import sys
import urllib.request
from pathlib import Path
from urllib.parse import quote, urlsplit, urlunsplit

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from industrial_asr.terms.source_expansion import (
    apply_review_policy,
    discover_sidebar_sources,
    extract_pdf_text,
    generate_review_candidates,
    load_source_list,
    parse_sidebar_links,
    write_candidate_review_csv,
    write_discovered_sources_json,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Full brhelp/Gitee crawler plus PDF text extraction and candidate review export.",
    )
    parser.add_argument("--sidebar-url", default="https://www.brhelp.cn/_sidebar.md")
    parser.add_argument("--base-url", default="https://www.brhelp.cn/")
    parser.add_argument("--mirror-base-url", default="https://gitee.com/yzydeer/BuR-FAQ/raw/master/")
    parser.add_argument("--max-sources", type=int, default=0, help="Limit fetched sources; 0 means no limit.")
    parser.add_argument("--sources-json", default="data/terms/expanded_sources.json")
    parser.add_argument(
        "--extra-sources",
        action="append",
        default=[],
        help="YAML file with additional official markdown/pdf sources. Can be provided multiple times.",
    )
    parser.add_argument("--review-csv", default="data/terms/industrial_term_candidates_review.csv")
    parser.add_argument("--timeout", type=int, default=30)
    parser.add_argument("--discover-only", action="store_true")
    parser.add_argument(
        "--auto-approve-min-score",
        type=int,
        default=0,
        help="Mark candidates with score >= this value as approved. 0 disables auto-approval.",
    )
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


def fetch_bytes(url: str, timeout: int = 30) -> bytes:
    request = urllib.request.Request(quote_url(url), headers={"User-Agent": "industrial-asr-source-expander/0.1"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read()


def fetch_text(url: str, timeout: int = 30) -> str:
    return fetch_bytes(url, timeout=timeout).decode("utf-8", errors="replace")


def main() -> None:
    args = parse_args()
    sidebar = fetch_text(args.sidebar_url, timeout=args.timeout)
    links = parse_sidebar_links(sidebar)
    sources = discover_sidebar_sources(
        links,
        base_url=args.base_url,
        mirror_base_url=args.mirror_base_url,
    )
    for source_list in args.extra_sources:
        sources.extend(load_source_list(source_list))
    if args.max_sources > 0:
        sources = sources[: args.max_sources]
    write_discovered_sources_json(args.sources_json, sources)

    if args.discover_only:
        print(f"sources: {args.sources_json} ({len(sources)})")
        return

    texts: list[tuple[str, str, str, str]] = []
    for source in sources:
        try:
            if source["kind"] == "pdf":
                pdf_bytes = fetch_bytes(source["url"], timeout=args.timeout)
                with tempfile.NamedTemporaryFile(suffix=".pdf") as file:
                    file.write(pdf_bytes)
                    file.flush()
                    text = extract_pdf_text(file.name)
            else:
                text = fetch_text(source["url"], timeout=args.timeout)
        except Exception as exc:
            print(f"skip {source['url']}: {exc}")
            continue
        texts.append((source["kind"], source["source"], source["url"], text))

    candidates = generate_review_candidates(texts)
    candidates = apply_review_policy(candidates, auto_approve_min_score=args.auto_approve_min_score)
    write_candidate_review_csv(args.review_csv, candidates)
    print(f"sources: {args.sources_json} ({len(sources)})")
    print(f"candidates: {args.review_csv} ({len(candidates)})")


if __name__ == "__main__":
    main()
