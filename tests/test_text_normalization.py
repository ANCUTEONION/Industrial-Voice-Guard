from industrial_asr.inference.postprocess import normalize_text


def test_normalize_text_converts_traditional_and_punctuation():
    assert (
        normalize_text("幫我移動小車，停頓20秒後移動到C工位。", {})
        == "帮我移动小车 停顿20秒后移动到C工位"
    )


def test_normalize_text_replaces_domain_term_variants():
    term_map = {
        "ACOPOStrak": ["Akphos shock"],
        "供料靴": ["供料穴"],
        "实际值": ["十亿值"],
    }

    normalized = normalize_text("Akphos shock，供料穴，十亿值", term_map)

    assert "ACOPOStrak" in normalized
    assert "供料靴" in normalized
    assert "实际值" in normalized
