"""Tests for faster-whisper CT2 confidence aggregation.

验证 FasterWhisperTranscriber._aggregate_confidence 从 segment 级
avg_logprob / no_speech_prob 聚合句级置信度的正确性。不依赖真实模型。
"""

from __future__ import annotations

import math

from industrial_asr.inference.transcribe_faster import FasterWhisperTranscriber


def test_aggregate_confidence_single_segment():
    """单段:置信度 = exp(avg_logprob)。"""
    texts = ["启动电机"]
    avg_logprobs = [-0.3]
    no_speech_probs = [0.05]
    logprob_mean, no_speech, confidence = FasterWhisperTranscriber._aggregate_confidence(
        texts, avg_logprobs, no_speech_probs
    )
    assert logprob_mean == -0.3
    assert no_speech == 0.05
    assert confidence == math.exp(-0.3)
    assert 0.0 < confidence < 1.0


def test_aggregate_confidence_weighted_multi_segment():
    """多段:按段文本字符数加权平均。

    段1 "启动"(2字) logprob=-0.2;段2 "把转速调到八十五"(8字) logprob=-0.6
    加权 = (-0.2*2 + -0.6*8) / 10 = -0.52
    """
    texts = ["启动", "把转速调到八十五"]
    avg_logprobs = [-0.2, -0.6]
    no_speech_probs = [0.02, 0.1]
    logprob_mean, no_speech, confidence = FasterWhisperTranscriber._aggregate_confidence(
        texts, avg_logprobs, no_speech_probs
    )
    expected_logprob = (-0.2 * 2 + -0.6 * 8) / 10
    assert abs(logprob_mean - expected_logprob) < 1e-9
    assert confidence == math.exp(expected_logprob)
    expected_no_speech = (0.02 * 2 + 0.1 * 8) / 10
    assert abs(no_speech - expected_no_speech) < 1e-9


def test_aggregate_confidence_empty_segments():
    """无段(纯噪声/静音)-> 置信度 0.0,触发"重说"闸门。"""
    logprob_mean, no_speech, confidence = FasterWhisperTranscriber._aggregate_confidence(
        [], [], []
    )
    assert logprob_mean is None
    assert no_speech is None
    assert confidence == 0.0


def test_aggregate_confidence_high_confidence_near_one():
    """logprob 接近 0 -> confidence 接近 1(清晰语音)。"""
    texts = ["停止"]
    avg_logprobs = [-0.01]
    no_speech_probs = [0.001]
    _, _, confidence = FasterWhisperTranscriber._aggregate_confidence(
        texts, avg_logprobs, no_speech_probs
    )
    assert confidence > 0.99


def test_aggregate_confidence_low_confidence_triggers_reshout():
    """logprob 很低 -> confidence < 默认阈值 0.75,应触发"重说"。"""
    texts = ["启动"]
    avg_logprobs = [-1.5]
    no_speech_probs = [0.6]
    _, _, confidence = FasterWhisperTranscriber._aggregate_confidence(
        texts, avg_logprobs, no_speech_probs
    )
    assert confidence < 0.75


def test_aggregate_confidence_empty_text_segment_uses_weight_one():
    """空文本段权重应为 1(避免除零),不崩溃。"""
    texts = ["", "启动"]
    avg_logprobs = [-0.5, -0.3]
    no_speech_probs = [0.1, 0.05]
    logprob_mean, _, _ = FasterWhisperTranscriber._aggregate_confidence(
        texts, avg_logprobs, no_speech_probs
    )
    # 权重:空=1,"启动"=2 -> (-0.5*1 + -0.3*2)/3
    expected = (-0.5 * 1 + -0.3 * 2) / 3
    assert abs(logprob_mean - expected) < 1e-9
