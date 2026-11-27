import json

from scripts.build_industrial_terms import (
    entries_from_alias_json,
    entries_from_manual_terms,
    entries_from_review_csv,
    generated_lookup_aliases,
    ensure_templates,
    is_lookup_only_alias,
    quote_url,
    write_alias_json,
    write_lookup_alias_json,
)
from industrial_asr.terms.knowledge_base import TermEntry


def test_ensure_templates_adds_templates_to_entries_without_templates():
    entries = [
        TermEntry(
            canonical="ACOPOS P3",
            aliases=[],
            zh_name="",
            category="product.motion",
            source="unit",
            source_url="unit",
            priority=5,
            examples=[],
            tts_templates=[],
        )
    ]

    updated = ensure_templates(entries)

    assert updated[0].tts_templates
    assert any("ACOPOS P3" in text for text in updated[0].tts_templates)


def test_write_alias_json_writes_postprocess_compatible_mapping(tmp_path):
    output = tmp_path / "terms.json"
    entries = [
        TermEntry(
            canonical="ACOPOStrak",
            aliases=["AcOPOstrak", "ACOPOS track"],
            zh_name="",
            category="product.motion",
            source="unit",
            source_url="unit",
            priority=5,
            examples=[],
            tts_templates=["如何检查 ACOPOStrak 导轨"],
        )
    ]

    write_alias_json(output, entries)

    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload == {"ACOPOStrak": ["ACOPOS track", "AcOPOstrak"]}


def test_error_natural_phrases_are_lookup_only_not_postprocess_aliases(tmp_path):
    output = tmp_path / "terms.json"
    lookup_output = tmp_path / "terms_lookup.json"
    entry = TermEntry(
        canonical="Error 29207",
        aliases=["报错29207", "报警 29207", "29207报警", "29207LagError报错"],
        zh_name="报警或错误码",
        category="alarm.error",
        source="unit",
        source_url="unit",
        priority=2,
        examples=[],
        tts_templates=[],
    )

    write_alias_json(output, [entry])
    write_lookup_alias_json(lookup_output, [entry])

    postprocess_payload = json.loads(output.read_text(encoding="utf-8"))
    lookup_payload = json.loads(lookup_output.read_text(encoding="utf-8"))
    assert is_lookup_only_alias(entry, "报错29207")
    assert "报错29207" not in postprocess_payload["Error 29207"]
    assert "报警 29207" not in postprocess_payload["Error 29207"]
    assert "29207报警" not in postprocess_payload["Error 29207"]
    assert "29207LagError报错" in postprocess_payload["Error 29207"]
    assert "报错29207" in lookup_payload["Error 29207"]
    assert "报警 29207" in lookup_payload["Error 29207"]
    assert "29207报警" in lookup_payload["Error 29207"]
    assert "错误码29207" in generated_lookup_aliases(entry)


def test_error_code_numbers_and_spoken_negative_are_lookup_only(tmp_path):
    output = tmp_path / "terms.json"
    lookup_output = tmp_path / "terms_lookup.json"
    entry = TermEntry(
        canonical="Error -1067186135",
        aliases=[
            "1067186135",
            "-1067186135",
            "负1067186135",
            "付1067186135",
            "复1067186135",
            "报错1067186135",
            "报错-1067186135",
            "错误码 -1067186135",
        ],
        zh_name="报警或错误码",
        category="alarm.error",
        source="unit",
        source_url="unit",
        priority=5,
        examples=[],
        tts_templates=[],
    )

    write_alias_json(output, [entry])
    write_lookup_alias_json(lookup_output, [entry])

    postprocess_payload = json.loads(output.read_text(encoding="utf-8"))
    lookup_payload = json.loads(lookup_output.read_text(encoding="utf-8"))
    assert postprocess_payload["Error -1067186135"] == []
    for alias in entry.aliases:
        assert is_lookup_only_alias(entry, alias)
        assert alias in lookup_payload["Error -1067186135"]


def test_valid_natural_terms_are_lookup_only_not_postprocess_aliases(tmp_path):
    output = tmp_path / "terms.json"
    lookup_output = tmp_path / "terms_lookup.json"
    entries = [
        TermEntry(
            canonical="ACOPOS P3",
            aliases=["P三", "ACOPOS P三", "Akphos B3"],
            zh_name="",
            category="product.motion",
            source="unit",
            source_url="unit",
            priority=5,
            examples=[],
            tts_templates=[],
        ),
        TermEntry(
            canonical="铜质密封条",
            aliases=["铜制密封条", "同质密封条"],
            zh_name="",
            category="hardware.sealing",
            source="unit",
            source_url="unit",
            priority=5,
            examples=[],
            tts_templates=[],
        ),
        TermEntry(
            canonical="尼龙密封条",
            aliases=["尼龙封条", "泥龙密封条"],
            zh_name="",
            category="hardware.sealing",
            source="unit",
            source_url="unit",
            priority=5,
            examples=[],
            tts_templates=[],
        ),
        TermEntry(
            canonical="报警",
            aliases=["告警", "温度报警"],
            zh_name="",
            category="alarm",
            source="unit",
            source_url="unit",
            priority=5,
            examples=[],
            tts_templates=[],
        ),
        TermEntry(
            canonical="三环参数",
            aliases=["三环", "速度环", "电流环"],
            zh_name="",
            category="motion.tuning",
            source="unit",
            source_url="unit",
            priority=5,
            examples=[],
            tts_templates=[],
        ),
        TermEntry(
            canonical="压片机",
            aliases=["包衣机", "架片机"],
            zh_name="",
            category="process.pharma",
            source="unit",
            source_url="unit",
            priority=5,
            examples=[],
            tts_templates=[],
        ),
        TermEntry(
            canonical="小车",
            aliases=["移动小车", "小球"],
            zh_name="",
            category="motion.transport",
            source="unit",
            source_url="unit",
            priority=5,
            examples=[],
            tts_templates=[],
        ),
        TermEntry(
            canonical="设备温度",
            aliases=["设备温度值", "設備溫度"],
            zh_name="",
            category="monitoring.temperature",
            source="unit",
            source_url="unit",
            priority=5,
            examples=[],
            tts_templates=[],
        ),
    ]

    write_alias_json(output, entries)
    write_lookup_alias_json(lookup_output, entries)

    postprocess_payload = json.loads(output.read_text(encoding="utf-8"))
    lookup_payload = json.loads(lookup_output.read_text(encoding="utf-8"))
    assert "P三" not in postprocess_payload["ACOPOS P3"]
    assert "ACOPOS P三" in postprocess_payload["ACOPOS P3"]
    assert "Akphos B3" in postprocess_payload["ACOPOS P3"]
    assert "P三" not in lookup_payload["ACOPOS P3"]
    assert "ACOPOS P三" in lookup_payload["ACOPOS P3"]
    assert "铜制密封条" in postprocess_payload["铜质密封条"]
    assert "铜制密封条" in lookup_payload["铜质密封条"]
    assert "尼龙封条" not in postprocess_payload["尼龙密封条"]
    assert "尼龙封条" not in lookup_payload["尼龙密封条"]
    assert "泥龙密封条" in postprocess_payload["尼龙密封条"]
    assert "告警" not in postprocess_payload["报警"]
    assert "温度报警" not in postprocess_payload["报警"]
    assert "三环" not in postprocess_payload["三环参数"]
    assert "速度环" not in postprocess_payload["三环参数"]
    assert "包衣机" not in postprocess_payload["压片机"]
    assert "包衣机" not in lookup_payload["压片机"]
    assert "移动小车" in postprocess_payload["小车"]
    assert "设备温度值" not in postprocess_payload["设备温度"]
    assert "告警" in lookup_payload["报警"]
    assert "温度报警" in lookup_payload["报警"]
    assert "三环" not in lookup_payload["三环参数"]
    assert "速度环" in lookup_payload["三环参数"]
    assert "移动小车" in lookup_payload["小车"]
    assert "小球" in lookup_payload["小车"]
    assert "设备温度值" in lookup_payload["设备温度"]


def test_configured_lookup_only_aliases_are_available_without_postprocess_aliases(tmp_path):
    output = tmp_path / "terms.json"
    lookup_output = tmp_path / "terms_lookup.json"
    entries = [
        TermEntry(
            canonical="小车",
            aliases=[],
            category="motion.transport",
            source="unit",
            source_url="unit",
            priority=5,
        ),
        TermEntry(
            canonical="三环参数",
            aliases=[],
            category="motion.tuning",
            source="unit",
            source_url="unit",
            priority=5,
        ),
    ]

    write_alias_json(output, entries)
    write_lookup_alias_json(lookup_output, entries)

    postprocess_payload = json.loads(output.read_text(encoding="utf-8"))
    lookup_payload = json.loads(lookup_output.read_text(encoding="utf-8"))
    assert "小球" not in postprocess_payload["小车"]
    assert "小球" in lookup_payload["小车"]
    assert "速度环" not in postprocess_payload["三环参数"]
    assert "速度环" in lookup_payload["三环参数"]


def test_write_alias_json_drops_aliases_that_point_to_multiple_canonicals(tmp_path):
    output = tmp_path / "terms.json"
    entries = [
        TermEntry(
            canonical="实际值",
            aliases=["十亿值", "实机值"],
            category="measurement",
            source="unit",
            source_url="unit",
            priority=5,
        ),
        TermEntry(
            canonical="进风量实际值",
            aliases=["十亿值", "实机值", "进封量实际值"],
            category="process.measurement",
            source="unit",
            source_url="unit",
            priority=5,
        ),
    ]

    write_alias_json(output, entries)

    payload = json.loads(output.read_text(encoding="utf-8"))
    all_aliases = [
        alias
        for aliases in payload.values()
        for alias in aliases
    ]
    assert "十亿值" not in all_aliases
    assert "实机值" not in all_aliases
    assert payload["进风量实际值"] == ["进封量实际值"]


def test_entries_from_manual_terms_normalizes_seed_aliases():
    entries = entries_from_manual_terms(
        [
            {
                "canonical": "AcOPOs P3",
                "aliases": ["ACOPOSB3", "P三"],
                "category": "product.motion.drive",
                "priority": 5,
            }
        ]
    )

    assert entries[0].canonical == "ACOPOS P3"
    assert entries[0].aliases == ["ACOPOSB3", "P三"]


def test_entries_from_alias_json_skips_historically_polluted_terms(tmp_path):
    seed = tmp_path / "seed.json"
    seed.write_text(
        json.dumps(
            {
                "mapping": [],
                "X20IF10431": [],
                "包衣机": ["压片机", "架片机"],
                "ParID": ["Par id"],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    entries = entries_from_alias_json(seed)

    assert [entry.canonical for entry in entries] == ["ParID"]


def test_entries_from_review_csv_accepts_reviewed_rows_and_alias_boundaries(tmp_path):
    review_csv = tmp_path / "review.csv"
    review_csv.write_text(
        "\n".join(
            [
                "canonical,category,score,source_count,source_kinds,source_urls,evidence,review_status,postprocess_aliases,lookup_only_aliases",
                "三环参数,motion.tuning,16,2,pdf,manual.pdf,三环参数 setup,approved,,速度环",
                "NoiseTerm,industrial.term,2,1,pdf,noise.pdf,noise,rejected,,",
            ]
        ),
        encoding="utf-8",
    )

    entries, lookup_only = entries_from_review_csv(review_csv)

    assert len(entries) == 1
    assert entries[0].canonical == "三环参数"
    assert entries[0].aliases == ["速度环"]
    assert entries[0].source == "reviewed_generated"
    assert entries[0].source_url == "manual.pdf"
    assert entries[0].examples == ["三环参数 setup"]
    assert lookup_only == {"三环参数": {"速度环"}}


def test_reviewed_lookup_only_aliases_stay_out_of_postprocess_json(tmp_path):
    output = tmp_path / "terms.json"
    lookup_output = tmp_path / "terms_lookup.json"
    entry = TermEntry(
        canonical="三环参数",
        aliases=["速度环"],
        category="motion.tuning",
        source="reviewed_generated",
        source_url="manual.pdf",
        priority=5,
    )
    reviewed_lookup_only = {"三环参数": {"速度环"}}

    write_alias_json(output, [entry], extra_lookup_only_aliases=reviewed_lookup_only)
    write_lookup_alias_json(lookup_output, [entry])

    aliases = json.loads(output.read_text(encoding="utf-8"))
    lookup = json.loads(lookup_output.read_text(encoding="utf-8"))
    assert aliases["三环参数"] == []
    assert "速度环" in lookup["三环参数"]


def test_quote_url_percent_encodes_chinese_path():
    quoted = quote_url("https://www.brhelp.cn/A02_产品_Motion/041ACOPOS P3硬件.md")

    assert "A02_%E4%BA%A7%E5%93%81_Motion" in quoted
    assert "041ACOPOS%20P3%E7%A1%AC%E4%BB%B6.md" in quoted
