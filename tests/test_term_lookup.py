import json

from industrial_asr.terms.lookup import find_term_matches, load_lookup_map


def test_find_term_matches_aligns_natural_error_phrases_to_canonical(tmp_path):
    path = tmp_path / "terms_lookup.json"
    path.write_text(
        json.dumps(
            {
                "Error 29207": ["Error 29207", "报错29207", "报警 29207", "29207报警"],
                "ACOPOStrak": ["ACOPOS track"],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    lookup_map = load_lookup_map(path)

    assert find_term_matches("请帮我查询报错 29207的原因", lookup_map) == ["Error 29207"]
    assert find_term_matches("现场出现29207报警", lookup_map) == ["Error 29207"]
