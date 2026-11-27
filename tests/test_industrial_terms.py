import csv

from industrial_asr.terms import (
    TermEntry,
    extract_terms_from_markdown,
    merge_terms,
    normalize_term_text,
    read_terms_jsonl,
    write_terms_jsonl,
    write_tts_csv,
)


def test_normalize_term_text_strips_markdown_and_acopos_variants():
    assert normalize_term_text("### **🚨 AcOPOs P3**  ") == "ACOPOS P3"
    assert normalize_term_text("`AcOPOSmulti`") == "ACOPOSmulti"
    assert normalize_term_text("[AcOPOstrak](demo.md)") == "ACOPOStrak"
    assert normalize_term_text("ParaID") == "ParID"
    assert normalize_term_text("Parld") == "ParID"
    assert normalize_term_text("X20IF1043_1") == "X20IF1043-1"


def test_extract_terms_from_markdown_covers_core_industrial_terms():
    markdown = """
    # A02 产品 Motion
    ## ACOPOStrak 和 AcOPOSmulti 调试
    - [ACOPOS P3 报警 4007](alarm.md)
    - `ParID 381` 写入失败
    - Automation Studio 连接 Automation Runtime
    - mappView 和 mappServices
    - POWERLINK, OPC UA, ModbusTCP, CANopen, PROFIBUS DP, PROFINET, EtherCAT
    - X20IF1043-1 模块，8EAC0152.003-1 编码器接口卡
    - 现场报错 -1067186135
    """

    entries = extract_terms_from_markdown(markdown, "unit-test", "https://example.test/doc.md")
    by_canonical = {entry.canonical: entry for entry in entries}

    for canonical in [
        "ACOPOStrak",
        "ACOPOSmulti",
        "ACOPOS P3",
        "ParID 381",
        "Automation Studio",
        "Automation Runtime",
        "mappView",
        "mappServices",
        "POWERLINK",
        "OPC UA",
        "ModbusTCP",
        "CANopen",
        "PROFIBUS DP",
        "PROFINET",
        "EtherCAT",
        "X20IF1043-1",
        "8EAC0152.003-1",
        "Error 4007",
        "Error -1067186135",
    ]:
        assert canonical in by_canonical

    assert by_canonical["ACOPOStrak"].category == "product.motion.transport"
    assert by_canonical["OPC UA"].category == "communication.protocol"
    assert by_canonical["Error 4007"].category == "alarm.error"
    assert by_canonical["ACOPOSmulti"].aliases == ["AcOPOSmulti"]


def test_extract_terms_does_not_treat_mapping_as_mapp_product():
    entries = extract_terms_from_markdown(
        "ABB motion control mapping table mentions ordinary mapping text.",
        "unit-test",
        "https://example.test/mapping.md",
    )

    assert all(entry.canonical != "mapping" for entry in entries)


def test_merge_terms_combines_aliases_examples_templates_and_sources():
    entries = [
        TermEntry(
            canonical="AcOPOstrak",
            aliases=["ACOPOS trak"],
            category="product.motion.transport",
            source="sample_programs",
            source_url="file://sample",
            priority=3,
            examples=["ACOPOStrak 小车移动"],
            tts_templates=["查询 ACOPOStrak 状态"],
        ),
        TermEntry(
            canonical="ACOPOStrak",
            aliases=["AcOPOstrak"],
            source="brhelp",
            source_url="https://www.brhelp.cn/a.md",
            priority=5,
            examples=["ACOPOStrak 报警排查"],
            tts_templates=["ACOPOStrak 报错应该怎么排查"],
        ),
    ]

    merged = merge_terms(entries)

    assert merged == [
        TermEntry(
            canonical="ACOPOStrak",
            aliases=["ACOPOS trak", "AcOPOstrak"],
            category="product.motion.transport",
            source="sample_programs; brhelp",
            source_url="file://sample; https://www.brhelp.cn/a.md",
            priority=5,
            examples=["ACOPOStrak 小车移动", "ACOPOStrak 报警排查"],
            tts_templates=["查询 ACOPOStrak 状态", "ACOPOStrak 报错应该怎么排查"],
        )
    ]


def test_terms_jsonl_round_trip_preserves_entry(tmp_path):
    path = tmp_path / "terms" / "industrial_terms.jsonl"
    entry = TermEntry(
        canonical="OPC UA",
        aliases=["OPCUA"],
        zh_name="工业互联通信协议",
        category="communication.protocol",
        source="unit-test",
        source_url="https://example.test/opcua",
        priority=4,
        examples=["OPC UA 客户端无法连接"],
        tts_templates=["OPC UA 客户端无法连接 PLC 怎么处理"],
    )

    write_terms_jsonl(path, [entry])

    assert read_terms_jsonl(path) == [entry]


def test_write_tts_csv_uses_existing_or_generated_templates(tmp_path):
    path = tmp_path / "tts.csv"
    entries = [
        TermEntry(
            canonical="ParID",
            category="parameter",
            source="unit-test",
            priority=5,
            tts_templates=["查询 ParID 的当前数值"],
        ),
        TermEntry(
            canonical="OPC UA",
            category="communication.protocol",
            source="unit-test",
            priority=4,
        ),
    ]

    write_tts_csv(path, entries)

    with path.open("r", encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))

    assert rows[0] == {
        "canonical": "ParID",
        "category": "parameter",
        "priority": "5",
        "text": "查询 ParID 的当前数值",
        "source": "unit-test",
    }
    assert any(row["canonical"] == "OPC UA" and "无法连接 PLC" in row["text"] for row in rows)
