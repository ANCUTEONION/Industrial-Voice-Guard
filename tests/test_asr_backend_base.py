"""Verify ASR backend abstract interface is importable and well-typed."""

from industrial_asr.asr_backend.base import ASRResult, ASRBackend


def test_asr_result_has_required_fields():
    result = ASRResult(
        text="你好",
        has_punctuation=False,
        language="zh",
        logprob_mean=-0.5,
        inference_ms=200,
        backend_name="test",
    )
    assert result.text == "你好"
    assert result.has_punctuation is False
    assert result.language == "zh"
    assert result.backend_name == "test"


def test_asr_backend_is_a_protocol():
    # Protocol classes should be detectable via __abstractmethods__
    assert hasattr(ASRBackend, "__abstractmethods__")