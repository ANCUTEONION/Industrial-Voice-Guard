"""Tests for proxy_confidence (text-based confidence for non-logprob backends)."""

from __future__ import annotations

from industrial_asr.asr_backend.confidence_proxy import (
    BASE_CONFIDENCE,
    EMPTY_CONFIDENCE,
    LONG_CONFIDENCE,
    MAX_CHARS,
    MIN_CHARS,
    SHORT_CONFIDENCE,
    proxy_confidence,
)


def test_empty_text_zero_confidence():
    """空文本 -> 0.0,触发"重说"闸门。"""
    conf, extras = proxy_confidence("")
    assert conf == EMPTY_CONFIDENCE
    assert extras["reason"] == "empty"


def test_none_text_zero_confidence():
    conf, _ = proxy_confidence(None)
    assert conf == EMPTY_CONFIDENCE


def test_whitespace_only_zero_confidence():
    conf, _ = proxy_confidence("   \t  ")
    assert conf == EMPTY_CONFIDENCE


def test_too_short_text_low_confidence():
    """单字(如"启")-> 低于阈值,疑似噪声。"""
    conf, extras = proxy_confidence("启")
    assert conf == SHORT_CONFIDENCE
    assert conf < 0.75
    assert extras["reason"] == "too_short"


def test_normal_text_base_confidence():
    """正常指令长度 -> 基础置信度。"""
    conf, extras = proxy_confidence("启动电机")
    assert conf == BASE_CONFIDENCE
    assert extras["has_cjk"] is True
    assert "reason" not in extras


def test_too_long_text_low_confidence():
    """超长文本(>MAX_CHARS)-> 疑似广播。"""
    long_text = "把转速调到八十五" * 20  # 远超 MAX_CHARS
    assert len(long_text) > MAX_CHARS
    conf, extras = proxy_confidence(long_text)
    assert conf == LONG_CONFIDENCE
    assert extras["reason"] == "too_long"


def test_boundary_min_chars():
    """长度 = MIN_CHARS 为正常(边界)。"""
    conf, _ = proxy_confidence("停")  # len=1 < MIN_CHARS=2
    assert conf == SHORT_CONFIDENCE
    conf, _ = proxy_confidence("停止")  # len=2 == MIN_CHARS,正常
    assert conf == BASE_CONFIDENCE


def test_extras_fields_populated():
    """extras 记录长度/是否含中文/数字/来源。"""
    _, extras = proxy_confidence("把转速调到85")
    assert extras["length"] == 7
    assert extras["has_cjk"] is True
    assert extras["has_digit"] is True
    assert extras["confidence_source"] == "proxy_text"


def test_confidence_in_valid_range():
    """所有置信度在 [0, 1]。"""
    for text in ["", "启", "启动电机", "x" * 100]:
        conf, _ = proxy_confidence(text)
        assert 0.0 <= conf <= 1.0
