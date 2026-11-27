import json

from industrial_asr.inference.postprocess import load_term_map, normalize_text
from industrial_asr.inference.term_corrector import IndustrialTermCorrector


def test_load_term_map_casts_temp_json_to_strings(tmp_path):
    term_path = tmp_path / "terms.json"
    term_path.write_text(
        json.dumps({"ACOPOStrak": ["Akphos shock"]}, ensure_ascii=False),
        encoding="utf-8",
    )

    assert load_term_map(term_path) == {"ACOPOStrak": ["Akphos shock"]}


def test_loaded_term_map_normalizes_industrial_terms(tmp_path):
    term_path = tmp_path / "terms.json"
    term_path.write_text(
        json.dumps({"ACOPOStrak": ["Akphos shock"]}, ensure_ascii=False),
        encoding="utf-8",
    )

    term_map = load_term_map(term_path)

    assert normalize_text("Akphos shock 导轨", term_map) == "ACOPOStrak 导轨"


def test_normalize_text_corrects_measured_industrial_confusions():
    term_map = {
        "供料靴": ["功料学", "供料学"],
        "铜质密封条": ["同质密封条", "同字密封条"],
        "尼龙密封条": ["尼龙密尝条", "泥龙密封条"],
    }

    text = "压片机的功料学底板调整时需要将同质密封条更换为尼龙密尝条"

    assert (
        normalize_text(text, term_map)
        == "压片机的供料靴底板调整时需要将铜质密封条更换为尼龙密封条"
    )


def test_industrial_term_corrector_prefers_longest_alias():
    corrector = IndustrialTermCorrector(
        {
            "长术语": ["AB"],
            "完整术语": ["ABC"],
        }
    )

    assert corrector.correct("abc") == "完整术语"


def test_industrial_term_corrector_loads_json_object(tmp_path):
    term_path = tmp_path / "terms.json"
    term_path.write_text(
        json.dumps({"铜质密封条": ["同质密封条"]}, ensure_ascii=False),
        encoding="utf-8",
    )

    corrector = IndustrialTermCorrector.from_json(term_path)

    assert corrector.correct("同质密封条") == "铜质密封条"


def test_industrial_term_corrector_loads_json_rows_and_jsonl(tmp_path):
    json_path = tmp_path / "terms.json"
    json_path.write_text(
        json.dumps(
            [{"canonical": "供料靴", "aliases": ["功料学"]}],
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    jsonl_path = tmp_path / "terms.jsonl"
    jsonl_path.write_text(
        "\n"
        + json.dumps(
            {"canonical": "尼龙密封条", "aliases": ["尼龙密尝条"]},
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    json_corrector = IndustrialTermCorrector.from_json(json_path)
    jsonl_corrector = IndustrialTermCorrector.from_jsonl(jsonl_path)

    assert json_corrector.correct("功料学") == "供料靴"
    assert jsonl_corrector.correct("尼龙密尝条") == "尼龙密封条"


def test_default_term_corrector_uses_repo_paths_when_cwd_changes(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    corrector = IndustrialTermCorrector.default()

    assert corrector.correct("功料学") == "供料靴"


def test_default_term_corrector_does_not_replace_correct_tablet_press_term():
    corrector = IndustrialTermCorrector.default()

    text = "压片机的供料靴底板调整时需要更换密封条"

    assert corrector.correct(text) == text


def test_industrial_term_corrector_does_not_rewrite_alias_inside_canonical():
    corrector = IndustrialTermCorrector(
        {
            "mcTCs坐标系": ["mcTCs"],
            "Error -1067186135": ["1067186135"],
        }
    )

    assert corrector.correct("mcTCs坐标系") == "mcTCs坐标系"
    assert corrector.correct("Error -1067186135") == "Error -1067186135"


def test_default_term_corrector_does_not_englishize_chinese_error_code_phrases():
    corrector = IndustrialTermCorrector.default()

    examples = [
        "编码器错误提示报错-1067186135怎么回事?",
        "编码器错误提示报错1067186135怎么回事?",
        "编码器错误提示报警1067186135怎么回事?",
        "编码器错误码1067186135怎么回事?",
        "-1067186135",
        "1067186135",
    ]

    for text in examples:
        assert corrector.correct(text) == text


def test_default_term_corrector_does_not_replace_short_generic_lookup_terms():
    corrector = IndustrialTermCorrector.default()

    assert corrector.correct("P三考试") == "P三考试"
    assert corrector.correct("ACOPOS P三") == "ACOPOS P3"
    assert corrector.correct("这里是小球比赛") == "这里是小球比赛"


def test_default_term_corrector_does_not_link_distinct_machine_terms():
    corrector = IndustrialTermCorrector.default()

    assert corrector.correct("包衣机供料靴怎么调整") == "包衣机供料靴怎么调整"
    assert corrector.correct("尼龙封条需要更换") == "尼龙封条需要更换"
    assert corrector.correct("铜制密封条需要更换") == "铜质密封条需要更换"
