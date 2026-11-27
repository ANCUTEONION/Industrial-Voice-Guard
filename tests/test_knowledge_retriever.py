from industrial_asr.knowledge.retriever import KnowledgeRetriever
from industrial_asr.knowledge.schema import KnowledgeTerm
from industrial_asr.knowledge.store import KnowledgeStore


def test_retriever_returns_alias_and_context_matches_in_priority_order():
    store = KnowledgeStore(
        [
            KnowledgeTerm(
                canonical="供料靴底板",
                aliases=["功料学底板", "供料学底板"],
                context_triggers=["压片机", "调整"],
                priority=5,
            ),
            KnowledgeTerm(
                canonical="ACOPOS D1",
                aliases=["ACOPOSD1"],
                context_triggers=["驱动器"],
                priority=4,
            ),
        ]
    )
    retriever = KnowledgeRetriever(store, top_k=3)

    evidence = retriever.retrieve("压片机的功料学底板调整时需要注意什么")

    assert [match.term.canonical for match in evidence.matches] == ["供料靴底板"]
    assert evidence.matches[0].matched_aliases == ["功料学底板"]
    assert evidence.matches[0].matched_contexts == ["压片机", "调整"]


def test_retriever_limits_top_k():
    store = KnowledgeStore(
        [
            KnowledgeTerm(canonical="A工位", aliases=["A岗位"], priority=5),
            KnowledgeTerm(canonical="B工位", aliases=["B岗位"], priority=4),
            KnowledgeTerm(canonical="C工位", aliases=["C岗位"], priority=3),
        ]
    )
    retriever = KnowledgeRetriever(store, top_k=2)

    evidence = retriever.retrieve("A岗位 B岗位 C岗位")

    assert [match.term.canonical for match in evidence.matches] == ["A工位", "B工位"]


def test_retriever_matches_lookup_only_aliases():
    store = KnowledgeStore(
        [
            KnowledgeTerm(
                canonical="三环参数",
                aliases=[],
                lookup_only_aliases=["速度环"],
                category="motion.tuning",
                priority=5,
            ),
        ]
    )
    retriever = KnowledgeRetriever(store, top_k=3)

    evidence = retriever.retrieve("速度环参数怎么调整")

    assert [match.term.canonical for match in evidence.matches] == ["三环参数"]
    assert evidence.matches[0].matched_aliases == ["速度环"]


def test_retriever_does_not_match_blocked_distinct_machine_aliases():
    store = KnowledgeStore(
        [
            KnowledgeTerm(
                canonical="压片机",
                aliases=["架片机"],
                category="process.pharma",
                priority=5,
            ),
        ]
    )
    retriever = KnowledgeRetriever(store, top_k=3)

    evidence = retriever.retrieve("包衣机供料靴怎么调整")

    assert evidence.matches == []
