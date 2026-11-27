import csv
import json

from industrial_asr.terms.source_expansion import (
    CandidateTerm,
    apply_review_policy,
    candidate_to_term_entry,
    discover_sidebar_sources,
    extract_pdf_text,
    generate_review_candidates,
    load_source_list,
    parse_sidebar_links,
    write_candidate_review_csv,
    write_discovered_sources_json,
)


def test_parse_sidebar_links_keeps_markdown_and_pdf_links_once():
    markdown = """
    - [Motion](A02_产品_Motion/000A02_产品_Motion.md)
    - [Motion Duplicate](A02_产品_Motion/000A02_产品_Motion.md#section)
    - [ACOPOS P3](A02_产品_Motion/041ACOPOS P3硬件从零开始搭建测试说明.md)
    - [Manual](downloads/ACOPOS P3 用户手册.pdf)
    - [External](https://example.com/ignore.md)
    - [Anchor](#目录)
    """

    assert parse_sidebar_links(markdown) == [
        "A02_产品_Motion/000A02_产品_Motion.md",
        "A02_产品_Motion/041ACOPOS P3硬件从零开始搭建测试说明.md",
        "downloads/ACOPOS P3 用户手册.pdf",
    ]


def test_discover_sidebar_sources_builds_brhelp_and_gitee_urls():
    links = [
        "A02_产品_Motion/000A02_产品_Motion.md",
        "downloads/ACOPOS P3 用户手册.pdf",
    ]

    sources = discover_sidebar_sources(
        links,
        base_url="https://www.brhelp.cn/",
        mirror_base_url="https://gitee.com/yzydeer/BuR-FAQ/raw/master/",
        source="brhelp_full",
        mirror_source="gitee_full",
    )

    assert sources == [
        {
            "name": "brhelp_full_001",
            "source": "brhelp_full",
            "url": "https://www.brhelp.cn/A02_产品_Motion/000A02_产品_Motion.md",
            "kind": "markdown",
        },
        {
            "name": "gitee_full_001",
            "source": "gitee_full",
            "url": "https://gitee.com/yzydeer/BuR-FAQ/raw/master/A02_产品_Motion/000A02_产品_Motion.md",
            "kind": "markdown",
        },
        {
            "name": "brhelp_full_002",
            "source": "brhelp_full",
            "url": "https://www.brhelp.cn/downloads/ACOPOS P3 用户手册.pdf",
            "kind": "pdf",
        },
        {
            "name": "gitee_full_002",
            "source": "gitee_full",
            "url": "https://gitee.com/yzydeer/BuR-FAQ/raw/master/downloads/ACOPOS P3 用户手册.pdf",
            "kind": "pdf",
        },
    ]


def test_generate_review_candidates_deduplicates_and_scores_terms():
    texts = [
        (
            "markdown",
            "brhelp_full",
            "https://example.test/a.md",
            "ACOPOS P3 通过 POWERLINK 通信，报警 4007 时需要检查编码器。",
        ),
        (
            "pdf",
            "manual",
            "manual.pdf",
            "ACOPOS P3 hardware manual mentions ParID 381 and X20IF1043-1.",
        ),
    ]

    candidates = generate_review_candidates(texts)

    by_term = {candidate.canonical: candidate for candidate in candidates}
    assert by_term["ACOPOS P3"].score > by_term["X20IF1043-1"].score
    assert by_term["ACOPOS P3"].review_status == "pending"
    assert by_term["ACOPOS P3"].source_kinds == ["markdown", "pdf"]
    assert by_term["ParID 381"].category == "parameter"
    assert by_term["Error 4007"].evidence


def test_apply_review_policy_auto_approves_high_score_candidates_only():
    candidates = [
        CandidateTerm(
            canonical="ACOPOS P3",
            category="product.motion.drive",
            score=16,
            source_count=2,
            source_kinds=["pdf"],
            source_urls=["manual.pdf"],
            evidence=["ACOPOS P3"],
        ),
        CandidateTerm(
            canonical="NoiseTerm",
            category="industrial.term",
            score=2,
            source_count=1,
            source_kinds=["pdf"],
            source_urls=["manual.pdf"],
            evidence=["NoiseTerm"],
        ),
    ]

    updated = apply_review_policy(candidates, auto_approve_min_score=10)

    assert [candidate.review_status for candidate in updated] == ["approved", "pending"]


def test_write_candidate_review_csv_and_sources_json(tmp_path):
    csv_path = tmp_path / "review.csv"
    json_path = tmp_path / "sources.json"
    candidates = [
        CandidateTerm(
            canonical="ACOPOS P3",
            category="product.motion.drive",
            score=10,
            source_count=2,
            source_kinds=["markdown", "pdf"],
            source_urls=["https://example.test/a.md", "manual.pdf"],
            evidence=["ACOPOS P3 通过 POWERLINK 通信"],
            review_status="pending",
        )
    ]
    sources = [
        {
            "name": "brhelp_full_001",
            "source": "brhelp_full",
            "url": "https://example.test/a.md",
            "kind": "markdown",
        }
    ]

    write_candidate_review_csv(csv_path, candidates)
    write_discovered_sources_json(json_path, sources)

    with csv_path.open("r", encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    assert rows[0]["canonical"] == "ACOPOS P3"
    assert rows[0]["review_status"] == "pending"
    assert rows[0]["source_kinds"] == "markdown; pdf"
    assert json.loads(json_path.read_text(encoding="utf-8")) == sources


def test_extract_pdf_text_uses_injected_reader_factory(tmp_path):
    pdf_path = tmp_path / "manual.pdf"
    pdf_path.write_bytes(b"%PDF-pretend")

    class Page:
        def __init__(self, text):
            self.text = text

        def extract_text(self):
            return self.text

    class Reader:
        def __init__(self, _file):
            self.pages = [Page("ACOPOS P3"), Page("ParID 381")]

    assert extract_pdf_text(pdf_path, reader_factory=Reader) == "ACOPOS P3\nParID 381"


def test_load_source_list_reads_official_pdf_sources(tmp_path):
    source_list = tmp_path / "official_pdf_sources.yaml"
    source_list.write_text(
        """
sources:
  - name: abb_ac500_system_manual
    source: abb_library
    url: https://library.e.abb.com/public/ac500.pdf
    kind: pdf
  - name: br_automation_studio
    source: br_automation
    url: https://www.br-automation.com/en/products/software/automation-studio/
""",
        encoding="utf-8",
    )

    assert load_source_list(source_list) == [
        {
            "name": "abb_ac500_system_manual",
            "source": "abb_library",
            "url": "https://library.e.abb.com/public/ac500.pdf",
            "kind": "pdf",
        },
        {
            "name": "br_automation_studio",
            "source": "br_automation",
            "url": "https://www.br-automation.com/en/products/software/automation-studio/",
            "kind": "markdown",
        },
    ]


def test_candidate_to_term_entry_preserves_review_source_metadata():
    candidate = CandidateTerm(
        canonical="ACOPOS P3",
        category="product.motion.drive",
        score=16,
        source_count=2,
        source_kinds=["markdown", "pdf"],
        source_urls=["https://example.test/a.md", "manual.pdf"],
        evidence=["ACOPOS P3 setup"],
        review_status="approved",
    )

    entry = candidate_to_term_entry(candidate)

    assert entry.canonical == "ACOPOS P3"
    assert entry.category == "product.motion.drive"
    assert entry.source == "expanded_review"
    assert entry.source_url == "https://example.test/a.md; manual.pdf"
    assert entry.examples == ["ACOPOS P3 setup"]
    assert entry.priority == 5
