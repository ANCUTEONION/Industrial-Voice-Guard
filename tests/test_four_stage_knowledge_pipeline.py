from industrial_asr.asr_backend.base import ASRResult
from industrial_asr.knowledge.retriever import KnowledgeRetriever
from industrial_asr.knowledge.schema import KnowledgeTerm
from industrial_asr.knowledge.store import KnowledgeStore
from industrial_asr.inference.term_corrector import IndustrialTermCorrector
from industrial_asr.pipeline.four_stage import FourStagePipeline
from industrial_asr.postprocess.rules import RuleNormalizer
from scripts.transcribe_four_stage import build_knowledge_components, build_rule_normalizer


class Backend:
    name = "fake"

    def transcribe(self, audio_path):
        return ASRResult(
            text="压片机的功料学底板需要调整",
            has_punctuation=True,
            backend_name="fake",
            inference_ms=1.0,
        )


def test_pipeline_attaches_evidence_and_uses_it_for_rules():
    retriever = KnowledgeRetriever(
        KnowledgeStore(
            [
                KnowledgeTerm(
                    canonical="供料靴底板",
                    aliases=["功料学底板"],
                    context_triggers=["压片机"],
                    priority=5,
                )
            ]
        )
    )
    pipeline = FourStagePipeline(
        config={"enable_punctuation": False, "enable_llm": False},
        asr_backend=Backend(),
        rule_normalizer=RuleNormalizer(term_corrector=IndustrialTermCorrector({})),
        knowledge_retriever=retriever,
    )

    result = pipeline.run("fake.wav")

    assert result.rule_text == "压片机的供料靴底板需要调整"
    assert result.evidence["matches"][0]["canonical"] == "供料靴底板"


def test_build_knowledge_components_from_config(tmp_path):
    terms = tmp_path / "terms.json"
    terms.write_text('{"供料靴底板": ["功料学底板"]}', encoding="utf-8")
    config = {
        "knowledge": {
            "enabled": True,
            "path": str(terms),
            "top_k": 5,
            "min_score": 1.0,
        }
    }

    store, retriever = build_knowledge_components(config)

    assert store.by_canonical["供料靴底板"].aliases == ["功料学底板"]
    assert retriever.retrieve("功料学底板").matches[0].term.canonical == "供料靴底板"


def test_build_rule_normalizer_uses_empty_global_corrector_when_knowledge_enabled():
    normalizer = build_rule_normalizer(knowledge_enabled=True)

    assert normalizer.normalize("压片机") == "压片机"


def test_apply_asr_knowledge_prompts_injects_whisper_initial_prompt():
    from scripts import transcribe_four_stage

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
    config = {
        "asr_backend": "whisper",
        "asr_prompt": {"enabled": True, "max_terms": 2},
        "whisper": {"model_path": "models/openai/whisper-medium"},
    }

    transcribe_four_stage.apply_asr_knowledge_prompts(config, store)

    prompt = config["whisper"]["initial_prompt"]
    assert "ACOPOS D1" in prompt
    assert "mcTCs坐标系" in prompt


def test_apply_asr_knowledge_prompts_injects_funasr_hotwords():
    from scripts import transcribe_four_stage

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
    config = {
        "asr_backend": "sensevoice",
        "asr_prompt": {"enabled": True, "max_terms": 3},
        "sensevoice": {"model": "iic/SenseVoiceSmall"},
    }

    transcribe_four_stage.apply_asr_knowledge_prompts(config, store)

    assert config["sensevoice"]["hotwords"] == [
        "ACOPOS D1",
        "ACOPOSD1",
        "mcTCs坐标系",
    ]


def test_apply_asr_knowledge_prompts_leaves_explicit_prompt_unchanged():
    from scripts import transcribe_four_stage

    store = KnowledgeStore([KnowledgeTerm(canonical="ACOPOS D1", priority=5)])
    config = {
        "asr_backend": "whisper",
        "asr_prompt": {"enabled": True, "max_terms": 1},
        "whisper": {
            "model_path": "models/openai/whisper-medium",
            "initial_prompt": "手写提示",
        },
    }

    transcribe_four_stage.apply_asr_knowledge_prompts(config, store)

    assert config["whisper"]["initial_prompt"] == "手写提示"
