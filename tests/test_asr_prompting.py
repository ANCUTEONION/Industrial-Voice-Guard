from industrial_asr.knowledge.prompting import build_hotwords, build_initial_prompt
from industrial_asr.knowledge.schema import KnowledgeTerm
from industrial_asr.knowledge.store import KnowledgeStore


def test_build_initial_prompt_uses_priority_terms_and_respects_limit():
    store = KnowledgeStore(
        [
            KnowledgeTerm(canonical="ACOPOS D1", priority=5),
            KnowledgeTerm(canonical="供料靴底板", priority=5),
            KnowledgeTerm(canonical="低优先级术语", priority=1),
        ]
    )

    prompt = build_initial_prompt(store, max_terms=2)

    assert "ACOPOS D1" in prompt
    assert "供料靴底板" in prompt
    assert "低优先级术语" not in prompt


def test_build_hotwords_returns_one_line_terms():
    store = KnowledgeStore(
        [
            KnowledgeTerm(
                canonical="ACOPOS D1",
                aliases=["ACOPOSD1"],
                priority=5,
                metadata={"asr_hotwords": ["ACOPOSD1"]},
            ),
            KnowledgeTerm(canonical="mcTCs坐标系", priority=5),
        ]
    )

    assert build_hotwords(store, max_terms=4) == "ACOPOS D1 ACOPOSD1 mcTCs坐标系"


def test_build_hotwords_excludes_correction_only_aliases():
    store = KnowledgeStore(
        [
            KnowledgeTerm(
                canonical="ACOPOS D1",
                aliases=["ACOPOSD1", "ArkPos第1驱动器"],
                priority=5,
                metadata={"asr_hotwords": ["ACOPOSD1", "D1驱动器"]},
            ),
            KnowledgeTerm(
                canonical="尼龙密封条",
                aliases=["一龙密封条", "尼龙密尝条"],
                category="hardware.sealing",
                priority=5,
            ),
        ]
    )

    hotwords = build_hotwords(store, max_terms=10)

    assert "ACOPOS D1" in hotwords
    assert "ACOPOSD1" in hotwords
    assert "D1驱动器" in hotwords
    assert "尼龙密封条" not in hotwords
    assert "ArkPos第1驱动器" not in hotwords
    assert "一龙密封条" not in hotwords
    assert "尼龙密尝条" not in hotwords


def test_build_hotwords_filters_redundant_child_terms():
    store = KnowledgeStore(
        [
            KnowledgeTerm(canonical="ParID", category="parameter", priority=5),
            KnowledgeTerm(canonical="ParID 381", category="parameter", priority=5),
        ]
    )

    hotwords = build_hotwords(store, max_terms=10)

    assert "ParID" in hotwords
    assert "ParID 381" not in hotwords


def test_build_initial_prompt_filters_non_abb_terms_and_redundant_children():
    store = KnowledgeStore(
        [
            KnowledgeTerm(canonical="ACOPOS D1", category="product.motion.drive", priority=5),
            KnowledgeTerm(canonical="ParID", category="parameter", priority=5),
            KnowledgeTerm(canonical="ParID 381", category="parameter", priority=5),
            KnowledgeTerm(canonical="供料靴底板", category="process.tablet", priority=5),
            KnowledgeTerm(canonical="包衣机", category="process.pharma", priority=5),
            KnowledgeTerm(canonical="铜质密封条", category="hardware.sealing", priority=5),
        ]
    )

    prompt = build_initial_prompt(store, max_terms=10)

    assert "ACOPOS D1" in prompt
    assert "ParID" in prompt
    assert "ParID 381" not in prompt
    assert "供料靴底板" not in prompt
    assert "包衣机" not in prompt
    assert "铜质密封条" not in prompt
