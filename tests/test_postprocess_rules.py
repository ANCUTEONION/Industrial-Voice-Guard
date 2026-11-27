"""Extended rule-based post-processing for error codes and industrial terms."""

from unittest.mock import MagicMock

from industrial_asr.knowledge.schema import EvidenceMatch, EvidencePackage, KnowledgeTerm
from industrial_asr.postprocess.rules import RuleNormalizer


def _empty_corrector():
    """An IndustrialTermCorrector with no replacements, for isolated rule tests."""
    from industrial_asr.inference.term_corrector import IndustrialTermCorrector

    return IndustrialTermCorrector({})


def test_normalize_error_code_chinese_digits():
    norm = RuleNormalizer(term_corrector=_empty_corrector())
    # 负 + 幺/一 + 数字读法 → -<digits>
    assert "-1067186135" in norm.normalize("负幺零六七一八六一三五")


def test_normalize_acopos_d1_with_context():
    norm = RuleNormalizer(term_corrector=_empty_corrector())
    assert "ACOPOSD1" in norm.normalize("ACOPOS 第1驱动器")


def test_normalize_acopos_d1_no_context_unchanged():
    norm = RuleNormalizer(term_corrector=_empty_corrector())
    # 没有 ACOPOS 上下文时不替换
    assert norm.normalize("我买了第1个") == "我买了第1个"


def test_normalize_parid_number_to_digits():
    norm = RuleNormalizer(term_corrector=_empty_corrector())
    result = norm.normalize("ParID 一零二四")
    assert "ParID 1024" in result


def test_normalize_protects_chinese_quantifiers():
    norm = RuleNormalizer(term_corrector=_empty_corrector())
    assert "一台" in norm.normalize("我有一台设备")
    assert "一条" in norm.normalize("这是一条新产线")


def test_normalize_typo_canonical():
    norm = RuleNormalizer(term_corrector=_empty_corrector())
    assert "范围" in norm.normalize("范位")
    assert "供料靴" in norm.normalize("功料学")


def test_normalize_returns_unchanged_when_no_rule_matches():
    norm = RuleNormalizer(term_corrector=_empty_corrector())
    assert norm.normalize("今天天气不错") == "今天天气不错"


def test_normalize_logs_triggered_rules():
    norm = RuleNormalizer(term_corrector=_empty_corrector())
    norm.normalize("负幺零六七一八六一三五")
    assert len(norm.last_triggered) >= 1
    assert any("error_code" in t["pattern"] for t in norm.last_triggered)


def test_normalize_delegates_to_term_corrector():
    """RuleNormalizer must call into IndustrialTermCorrector for alias maps."""
    from industrial_asr.inference.term_corrector import IndustrialTermCorrector

    corrector = IndustrialTermCorrector(
        {"ACOPOStrak": ["ACOPOS track", "akphos shock"]}
    )
    norm = RuleNormalizer(term_corrector=corrector)
    assert norm.normalize("ACOPOS track 是什么") == "ACOPOStrak 是什么"


def test_normalize_accepts_mock_term_corrector():
    """Constructor must accept an injected term_corrector for testing."""
    mock = MagicMock()
    mock.correct.return_value = "fixed"
    norm = RuleNormalizer(term_corrector=mock)
    assert norm.normalize("anything") == "fixed"
    mock.correct.assert_called_once()


def test_normalize_default_loads_term_corrector():
    """Constructor without term_corrector still wires one up (default load)."""
    norm = RuleNormalizer()
    assert norm._term_corrector is not None


def test_rule_normalizer_uses_safe_evidence_aliases():
    norm = RuleNormalizer(term_corrector=_empty_corrector())
    evidence = EvidencePackage(
        query_text="压片机的功料学底板需要调整",
        matches=[
            EvidenceMatch(
                term=KnowledgeTerm(
                    canonical="供料靴底板",
                    aliases=["功料学底板"],
                    safe_replace=True,
                ),
                matched_aliases=["功料学底板"],
                matched_contexts=[],
                score=15.0,
            )
        ],
    )

    assert norm.normalize("压片机的功料学底板需要调整", evidence=evidence) == "压片机的供料靴底板需要调整"
    assert norm.last_triggered[-1]["pattern"] == "evidence_alias:功料学底板->供料靴底板"


def test_rule_normalizer_does_not_expand_alias_already_inside_canonical():
    norm = RuleNormalizer(term_corrector=_empty_corrector())
    evidence = EvidencePackage(
        query_text="mcTCs坐标系",
        matches=[
            EvidenceMatch(
                term=KnowledgeTerm(
                    canonical="mcTCs坐标系",
                    aliases=["mcTCs", "MCTCS"],
                    safe_replace=True,
                ),
                matched_aliases=["mcTCs坐标系", "mcTCs", "MCTCS"],
                matched_contexts=[],
                score=35.0,
            )
        ],
    )

    assert norm.normalize("mcTCs坐标系", evidence=evidence) == "mcTCs坐标系"
    assert norm.last_triggered == []


def test_rule_normalizer_does_not_replace_lookup_only_evidence_aliases():
    norm = RuleNormalizer(term_corrector=_empty_corrector())
    evidence = EvidencePackage(
        query_text="速度环参数和温度报警需要检查",
        matches=[
            EvidenceMatch(
                term=KnowledgeTerm(
                    canonical="三环参数",
                    aliases=["速度环"],
                    safe_replace=True,
                ),
                matched_aliases=["速度环"],
                matched_contexts=[],
                score=15.0,
            ),
            EvidenceMatch(
                term=KnowledgeTerm(
                    canonical="报警",
                    aliases=["温度报警"],
                    safe_replace=True,
                ),
                matched_aliases=["温度报警"],
                matched_contexts=[],
                score=15.0,
            ),
        ],
    )

    text = "速度环参数和温度报警需要检查"

    assert norm.normalize(text, evidence=evidence) == text
    assert norm.last_triggered == []
