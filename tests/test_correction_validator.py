from industrial_asr.knowledge.schema import EvidenceMatch, EvidencePackage, KnowledgeTerm
from industrial_asr.postprocess.validator import CorrectionValidator


def test_validator_allows_evidence_supported_rewrite():
    evidence = EvidencePackage(
        query_text="功料学底板",
        matches=[
            EvidenceMatch(
                term=KnowledgeTerm(canonical="供料靴底板", aliases=["功料学底板"]),
                matched_aliases=["功料学底板"],
                matched_contexts=[],
                score=15.0,
            )
        ],
    )
    validator = CorrectionValidator(max_length_delta=0.5)

    result = validator.validate("功料学底板需要调整", "供料靴底板需要调整", evidence)

    assert result.accepted is True
    assert result.reason == "accepted"


def test_validator_rejects_unsupported_entity_insertion():
    evidence = EvidencePackage(query_text="功料学底板", matches=[])
    validator = CorrectionValidator(max_length_delta=0.5)

    result = validator.validate("功料学底板需要调整", "ACOPOS P3需要调整", evidence)

    assert result.accepted is False
    assert result.reason == "no_evidence"


def test_validator_rejects_rewrite_not_supported_by_evidence():
    evidence = EvidencePackage(
        query_text="功料学底板",
        matches=[
            EvidenceMatch(
                term=KnowledgeTerm(canonical="供料靴底板", aliases=["功料学底板"]),
                matched_aliases=["功料学底板"],
                matched_contexts=[],
                score=15.0,
            )
        ],
    )
    validator = CorrectionValidator(max_length_delta=0.8)

    result = validator.validate("功料学底板需要调整", "ACOPOS P3需要调整", evidence)

    assert result.accepted is False
    assert result.reason == "unsupported_evidence"


def test_validator_rejects_lookup_only_alias_rewrite():
    evidence = EvidencePackage(
        query_text="速度环需要调整",
        matches=[
            EvidenceMatch(
                term=KnowledgeTerm(
                    canonical="三环参数",
                    aliases=[],
                    lookup_only_aliases=["速度环"],
                    category="motion.tuning",
                ),
                matched_aliases=["速度环"],
                matched_contexts=[],
                score=15.0,
            )
        ],
    )
    validator = CorrectionValidator(max_length_delta=0.8)

    result = validator.validate("速度环需要调整", "三环参数需要调整", evidence)

    assert result.accepted is False
    assert result.reason == "unsupported_evidence"


def test_validator_accepts_safe_alias_rewrite_when_lookup_alias_exists():
    evidence = EvidencePackage(
        query_text="架片机需要调整",
        matches=[
            EvidenceMatch(
                term=KnowledgeTerm(
                    canonical="压片机",
                    aliases=["架片机"],
                    category="process.pharma",
                ),
                matched_aliases=["架片机"],
                matched_contexts=[],
                score=15.0,
            )
        ],
    )
    validator = CorrectionValidator(max_length_delta=0.8)

    result = validator.validate("架片机需要调整", "压片机需要调整", evidence)

    assert result.accepted is True
    assert result.reason == "accepted"
