import csv
import json

from scripts.generate_industrial_question_texts import (
    ANCHOR_QUESTIONS,
    generate_questions,
    load_terms,
    write_csv,
)

EXPECTED_ANCHOR_QUESTIONS = (
    "压片机的供料靴底板调整时，什么情况下需要将铜质密封条更换为尼龙密封条？",
    "供料靴底板调整时需要注意什么？",
    "铜质密封条磨损后会影响哪些设备状态？",
    "尼龙密封条更换后需要重新调整供料靴底板吗？",
)


def test_generate_questions_adds_anchors_templates_ignores_blank_and_sorts():
    questions = generate_questions(
        [
            {"canonical": "供料靴底板"},
            {"canonical": "铜质密封条"},
            {"canonical": "铜质密封条", "tts_templates": ["不应该使用自带模板"]},
            {"canonical": ""},
            {"canonical": "   "},
            {},
            {"canonical": "尼龙密封条"},
        ]
    )
    expected = [
        *EXPECTED_ANCHOR_QUESTIONS,
        "供料靴底板 的使用方法是什么？",
        "供料靴底板 报错应该怎么排查？",
        "现场需要检查 供料靴底板 的哪些状态？",
        "铜质密封条 的使用方法是什么？",
        "铜质密封条 报错应该怎么排查？",
        "现场需要检查 铜质密封条 的哪些状态？",
        "尼龙密封条 的使用方法是什么？",
        "尼龙密封条 报错应该怎么排查？",
        "现场需要检查 尼龙密封条 的哪些状态？",
    ]

    assert questions == sorted(dict.fromkeys(expected))
    assert "不应该使用自带模板" not in questions


def test_anchor_questions_are_fixed_texts():
    assert ANCHOR_QUESTIONS == EXPECTED_ANCHOR_QUESTIONS


def test_load_terms_reads_jsonl_and_skips_blank_lines(tmp_path):
    terms_jsonl = tmp_path / "terms.jsonl"
    rows = [
        {"canonical": "供料靴底板"},
        {"canonical": "铜质密封条", "category": "hardware.sealing"},
    ]
    terms_jsonl.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n\n",
        encoding="utf-8",
    )

    assert load_terms(terms_jsonl) == rows


def test_write_csv_writes_text_header(tmp_path):
    output = tmp_path / "questions.csv"

    write_csv(output, ["供料靴底板调整时需要注意什么？"])

    with output.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.reader(handle))
    assert rows[0] == ["text"]
    assert rows[1:] == [["供料靴底板调整时需要注意什么？"]]
