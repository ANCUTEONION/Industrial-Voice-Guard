import json

import yaml

from industrial_asr.knowledge.schema import KnowledgeTerm
from industrial_asr.knowledge.store import KnowledgeStore


def test_knowledge_term_normalizes_aliases_and_flags():
    term = KnowledgeTerm(
        canonical="供料靴底板",
        aliases=["功料学底板", "供料学底板", "功料学底板"],
        category="process.tablet",
        context_triggers=["压片机", "调整"],
        priority=5,
        safe_replace=True,
        llm_allowed=True,
        source="manual",
    )

    assert term.canonical == "供料靴底板"
    assert term.aliases == ["功料学底板", "供料学底板"]
    assert term.search_terms == ["供料靴底板", "功料学底板", "供料学底板", "压片机", "调整"]


def test_store_loads_manual_terms_from_industrial_yaml(tmp_path):
    path = tmp_path / "industrial_terms.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "seed_terms": {
                    "manual_terms": [
                        {
                            "canonical": "ACOPOS D1",
                            "aliases": ["ACOPOSD1", "D1驱动器"],
                            "category": "product.motion.drive",
                            "priority": 5,
                        }
                    ]
                }
            },
            allow_unicode=True,
        ),
        encoding="utf-8",
    )

    store = KnowledgeStore.from_path(path)

    assert [term.canonical for term in store.terms] == ["ACOPOS D1"]
    assert store.by_canonical["ACOPOS D1"].aliases == ["ACOPOSD1", "D1驱动器"]
    assert store.by_canonical["ACOPOS D1"].priority == 5


def test_store_adds_lookup_only_aliases_without_safe_replacement(tmp_path):
    path = tmp_path / "industrial_terms.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "seed_terms": {
                    "manual_terms": [
                        {
                            "canonical": "三环参数",
                            "aliases": [],
                            "category": "motion.tuning",
                            "priority": 5,
                        }
                    ]
                }
            },
            allow_unicode=True,
        ),
        encoding="utf-8",
    )

    store = KnowledgeStore.from_path(path)
    term = store.by_canonical["三环参数"]

    assert term.aliases == []
    assert "速度环" in term.lookup_only_aliases
    assert "速度环" in term.search_terms


def test_store_does_not_link_distinct_machine_or_sealing_terms(tmp_path):
    path = tmp_path / "industrial_terms.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "seed_terms": {
                    "manual_terms": [
                        {
                            "canonical": "压片机",
                            "aliases": ["架片机", "包衣机"],
                            "category": "process.pharma",
                            "priority": 5,
                        },
                        {
                            "canonical": "尼龙密封条",
                            "aliases": ["泥龙密封条", "尼龙封条"],
                            "category": "hardware.sealing",
                            "priority": 5,
                        },
                    ]
                }
            },
            allow_unicode=True,
        ),
        encoding="utf-8",
    )

    store = KnowledgeStore.from_path(path)

    assert store.by_canonical["压片机"].aliases == ["架片机"]
    assert "包衣机" not in store.by_canonical["压片机"].lookup_only_aliases
    assert "包衣机" not in store.by_canonical["压片机"].search_terms
    assert store.by_canonical["尼龙密封条"].aliases == ["泥龙密封条"]
    assert "尼龙封条" not in store.by_canonical["尼龙密封条"].lookup_only_aliases
    assert "尼龙封条" not in store.by_canonical["尼龙密封条"].search_terms


def test_store_loads_alias_json_map(tmp_path):
    path = tmp_path / "terms.json"
    path.write_text(
        json.dumps({"供料靴底板": ["功料学底板", "供料学底板"]}, ensure_ascii=False),
        encoding="utf-8",
    )

    store = KnowledgeStore.from_path(path)

    assert store.by_canonical["供料靴底板"].aliases == ["功料学底板", "供料学底板"]


def test_alarm_error_terms_default_to_lookup_only_safe_replace_false(tmp_path):
    path = tmp_path / "terms.jsonl"
    path.write_text(
        json.dumps(
            {
                "canonical": "Error -1067186135",
                "aliases": ["报错1067186135", "1067186135"],
                "category": "alarm.error",
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    store = KnowledgeStore.from_path(path)

    assert store.by_canonical["Error -1067186135"].safe_replace is False
