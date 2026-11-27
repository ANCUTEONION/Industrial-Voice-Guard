"""LLMCorrector applies restricted post-processing via local LLM."""

from unittest.mock import MagicMock

import pytest

from industrial_asr.postprocess.llm_corrector import LLMCorrector


def test_corrector_passes_through_when_runtime_returns_empty():
    runtime = MagicMock()
    runtime.complete.return_value = ""

    corrector = LLMCorrector(runtime=runtime, term_dict={})
    assert corrector.correct("原始文本") == "原始文本"


def test_corrector_uses_returned_text():
    runtime = MagicMock()
    runtime.complete.return_value = "修正后文本"

    corrector = LLMCorrector(runtime=runtime, term_dict={})
    assert corrector.correct("原始文本") == "修正后文本"


def test_corrector_falls_back_on_runtime_error():
    runtime = MagicMock()
    runtime.complete.side_effect = RuntimeError("LLM unavailable")

    corrector = LLMCorrector(runtime=runtime, term_dict={})
    assert corrector.correct("原始文本") == "原始文本"


def test_corrector_falls_back_on_length_overflow():
    runtime = MagicMock()
    runtime.complete.return_value = "x" * 1000  # >30% diff

    corrector = LLMCorrector(runtime=runtime, term_dict={})
    short = "短文本"
    assert corrector.correct(short) == short


def test_corrector_includes_term_dict_in_prompt():
    runtime = MagicMock()
    runtime.complete.return_value = "ok"

    corrector = LLMCorrector(
        runtime=runtime,
        term_dict={"ACOPOStrak": ["ArcPos Track"]},
    )
    corrector.correct("ArcPos Track 是什么")

    prompt_arg = runtime.complete.call_args[0][0]
    assert "ACOPOStrak" in prompt_arg


def test_corrector_prompt_template_has_constraints():
    runtime = MagicMock()
    runtime.complete.return_value = "ok"

    corrector = LLMCorrector(runtime=runtime, term_dict={})
    corrector.correct("test")

    prompt_arg = runtime.complete.call_args[0][0]
    assert "不允许新增" in prompt_arg
    assert "不允许删除" in prompt_arg
    assert "不确定时原样输出" in prompt_arg


def test_corrector_prompt_scope_focuses_on_homophone_typos_without_open_ended_corner_cases():
    runtime = MagicMock()
    runtime.complete.return_value = "ok"

    corrector = LLMCorrector(runtime=runtime, term_dict={})
    corrector.correct("压片机的功料学底板")

    prompt_arg = runtime.complete.call_args[0][0]
    assert "修正词语中的同音错字" in prompt_arg
    assert "高置信工业错字" not in prompt_arg
    assert "规则未能覆盖" not in prompt_arg
    assert "边角情况" not in prompt_arg


def test_corrector_prompt_renders_term_dict_as_lines():
    """term_dict must be rendered as 'canonical: a, b' lines, not Python repr."""
    runtime = MagicMock()
    runtime.complete.return_value = "ok"

    corrector = LLMCorrector(
        runtime=runtime,
        term_dict={"ACOPOStrak": ["ACOPOS track", "akphos shock"]},
    )
    corrector.correct("ACOPOS track 是什么")

    prompt_arg = runtime.complete.call_args[0][0]
    # Should NOT start with a Python dict literal
    user_block = prompt_arg.split("输入：", 1)[0]
    assert not user_block.rstrip().endswith("{")
    # Should include a 'canonical: a, b' style line
    assert "ACOPOStrak: ACOPOS track, akphos shock" in prompt_arg


def test_corrector_times_out_after_2_seconds():
    """If complete() takes >2s, return original text (spec §6.6)."""
    import time as _time

    runtime = MagicMock()

    def slow_complete(*args, **kwargs):
        _time.sleep(2.5)
        return "should not be used"

    runtime.complete.side_effect = slow_complete

    corrector = LLMCorrector(runtime=runtime, term_dict={}, timeout_seconds=2.0)
    out = corrector.correct("原始文本")
    assert out == "原始文本"
