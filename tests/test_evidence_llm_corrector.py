from industrial_asr.knowledge.schema import EvidenceMatch, EvidencePackage, KnowledgeTerm
from industrial_asr.postprocess.llm_corrector import LLMCorrector


class RecordingRuntime:
    def __init__(self, output):
        self.output = output
        self.prompt = ""

    def complete(self, prompt, max_tokens):
        self.prompt = prompt
        return self.output


def test_llm_prompt_contains_only_evidence_terms_not_full_dict():
    runtime = RecordingRuntime("压片机的供料靴底板需要调整")
    corrector = LLMCorrector(
        runtime=runtime,
        term_dict={"无关术语": ["不应该出现在prompt"]},
    )
    evidence = EvidencePackage(
        query_text="压片机的功料学底板需要调整",
        matches=[
            EvidenceMatch(
                term=KnowledgeTerm(canonical="供料靴底板", aliases=["功料学底板"]),
                matched_aliases=["功料学底板"],
                matched_contexts=["压片机"],
                score=17.0,
            )
        ],
    )

    corrector.correct("压片机的功料学底板需要调整", evidence=evidence)

    assert "供料靴底板" in runtime.prompt
    assert "功料学底板" in runtime.prompt
    assert "无关术语" not in runtime.prompt


def test_llm_returns_original_when_no_evidence():
    runtime = RecordingRuntime("被自由改写的句子")
    corrector = LLMCorrector(runtime=runtime, term_dict={})

    assert corrector.correct("普通句子", evidence=EvidencePackage("普通句子", [])) == "普通句子"


def test_llm_evidence_only_skips_runtime_when_evidence_missing():
    runtime = RecordingRuntime("被自由改写的句子")
    corrector = LLMCorrector(
        runtime=runtime,
        term_dict={"供料靴底板": ["功料学底板"]},
        evidence_only=True,
    )

    assert corrector.correct("普通句子", evidence=None) == "普通句子"
    assert runtime.prompt == ""
