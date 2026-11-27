"""FourStagePipeline orchestrates ASR -> punctuation -> rules -> LLM."""

from unittest.mock import MagicMock

import pytest

from industrial_asr.asr_backend.base import ASRResult
from industrial_asr.pipeline.four_stage import FourStagePipeline


def _stub_asr(text="原始文本", has_punct=False):
    return ASRResult(
        text=text,
        has_punctuation=has_punct,
        language="zh",
        logprob_mean=-0.5,
        inference_ms=100,
        backend_name="stub",
    )


def test_pipeline_runs_asr_then_rules(tmp_path):
    from industrial_asr.inference.term_corrector import IndustrialTermCorrector
    from industrial_asr.postprocess.rules import RuleNormalizer

    config = {
        "asr_backend": "stub",
        "enable_punctuation": False,
        "enable_llm": False,
    }
    backend = MagicMock()
    backend.transcribe.return_value = _stub_asr(text="ACOPOS 第1")
    backend.name = "stub"

    # Use an empty corrector so the test is isolated from the default term
    # alias map (which is curated for production, not unit testing).
    rule_normalizer = RuleNormalizer(term_corrector=IndustrialTermCorrector({}))
    pipeline = FourStagePipeline(
        config=config, asr_backend=backend, rule_normalizer=rule_normalizer
    )
    result = pipeline.run("test.wav")

    assert result.final_text == "ACOPOSD1"  # rule normalizes
    assert result.asr_text == "ACOPOS 第1"
    assert result.rule_text == "ACOPOSD1"


def test_pipeline_skips_punctuation_when_asr_has_it():
    config = {
        "asr_backend": "stub",
        "enable_punctuation": True,
        "enable_llm": False,
    }
    backend = MagicMock()
    backend.transcribe.return_value = _stub_asr(text="你好。", has_punct=True)
    backend.name = "stub"

    pipeline = FourStagePipeline(config=config, asr_backend=backend, punctuation=None)
    result = pipeline.run("test.wav")

    assert result.final_text == "你好。"


def test_pipeline_skips_llm_when_disabled():
    config = {
        "asr_backend": "stub",
        "enable_punctuation": False,
        "enable_llm": False,
    }
    backend = MagicMock()
    backend.transcribe.return_value = _stub_asr(text="供料靴")
    backend.name = "stub"

    pipeline = FourStagePipeline(config=config, asr_backend=backend, llm_corrector=None)
    result = pipeline.run("test.wav")

    assert result.final_text == "供料靴"


def test_pipeline_can_disable_rules_for_asr_only_mode():
    class TrackingRules:
        last_triggered = [{"pattern": "should_not_run"}]

        def __init__(self):
            self.calls = 0

        def normalize(self, text, evidence=None):
            self.calls += 1
            return "ACOPOSD1驱动器范围"

    config = {
        "asr_backend": "stub",
        "enable_punctuation": False,
        "enable_rules": False,
        "enable_llm": False,
    }
    backend = MagicMock()
    backend.transcribe.return_value = _stub_asr(
        text="ArkPos 第1驱动器范位",
        has_punct=True,
    )
    backend.name = "stub"
    rules = TrackingRules()

    pipeline = FourStagePipeline(
        config=config,
        asr_backend=backend,
        rule_normalizer=rules,
    )
    result = pipeline.run("test.wav")

    assert rules.calls == 0
    assert result.asr_text == "ArkPos 第1驱动器范位"
    assert result.punc_text == "ArkPos 第1驱动器范位"
    assert result.rule_text == "ArkPos 第1驱动器范位"
    assert result.final_text == "ArkPos 第1驱动器范位"
    assert result.triggered_rules == []


def test_pipeline_falls_back_when_llm_fails():
    config = {
        "asr_backend": "stub",
        "enable_punctuation": False,
        "enable_llm": True,
    }
    backend = MagicMock()
    backend.transcribe.return_value = _stub_asr(text="原始文本")

    llm = MagicMock()
    llm.correct.side_effect = RuntimeError("LLM down")

    pipeline = FourStagePipeline(config=config, asr_backend=backend, llm_corrector=llm)
    result = pipeline.run("test.wav")

    assert result.final_text == "原始文本"
    assert any("llm_failed" in entry for entry in result.degradation_chain)
