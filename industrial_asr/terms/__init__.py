"""Industrial terminology knowledge base utilities."""

from industrial_asr.terms.knowledge_base import (
    TermEntry,
    extract_terms_from_markdown,
    generate_tts_templates,
    merge_terms,
    normalize_term_text,
    read_terms_jsonl,
    write_terms_jsonl,
    write_tts_csv,
)
from industrial_asr.terms.lookup import find_term_matches, load_lookup_map
from industrial_asr.terms.source_expansion import (
    CandidateTerm,
    discover_sidebar_sources,
    extract_pdf_text,
    generate_review_candidates,
    parse_sidebar_links,
    write_candidate_review_csv,
    write_discovered_sources_json,
)

__all__ = [
    "TermEntry",
    "extract_terms_from_markdown",
    "generate_tts_templates",
    "merge_terms",
    "normalize_term_text",
    "read_terms_jsonl",
    "write_terms_jsonl",
    "write_tts_csv",
    "find_term_matches",
    "load_lookup_map",
    "CandidateTerm",
    "discover_sidebar_sources",
    "extract_pdf_text",
    "generate_review_candidates",
    "parse_sidebar_links",
    "write_candidate_review_csv",
    "write_discovered_sources_json",
]
