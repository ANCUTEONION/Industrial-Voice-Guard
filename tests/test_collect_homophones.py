"""collect_homophones.py 纯函数单元测试。

不触 SAPI / SenseVoice / GPU--只测短语生成、文本清洗与比对、
音频混噪数学、建议渲染这些可独立验证的部分。
"""

from __future__ import annotations

import importlib.util
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = PROJECT_ROOT / "scripts" / "collect_homophones.py"

# scripts/ 不是包,按路径加载模块(名字避免与其他模块冲突)。
_spec = importlib.util.spec_from_file_location("collect_homophones", SCRIPT_PATH)
ch = importlib.util.module_from_spec(_spec)
sys.modules.setdefault("collect_homophones", ch)
_spec.loader.exec_module(ch)


# ---------------------------------------------------------------------------
# build_test_phrases
# ---------------------------------------------------------------------------

def test_build_test_phrases_splits_by_language():
    terms = {
        "换向": ["反向", "reverse"],
        "复位": [],
        "纯英文": ["english only"],
    }
    groups = ch.build_test_phrases(terms)
    assert "换向" in groups["zh"] and "反向" in groups["zh"]
    assert "复位" in groups["zh"]
    assert "reverse" in groups["en"]
    assert "english only" in groups["en"]


def test_build_test_phrases_deduplicates_across_groups():
    terms = {"换向": ["换向", "反向"], "反向别名组": ["反向"]}
    groups = ch.build_test_phrases(terms)
    assert groups["zh"].count("换向") == 1
    assert groups["zh"].count("反向") == 1
    # 同一短语只进一个语言组。
    assert "反向" not in groups["en"]


def test_build_test_phrases_empty_terms():
    assert ch.build_test_phrases({}) == {"zh": [], "en": []}
    assert ch.build_test_phrases(None) == {"zh": [], "en": []}


# ---------------------------------------------------------------------------
# clean_asr_text / describe_substitutions
# ---------------------------------------------------------------------------

def test_clean_asr_text_strips_punctuation_and_itags():
    assert ch.clean_asr_text("<|zh|><|NEUTRAL|>复位，报警！") == "复位报警"
    assert ch.clean_asr_text("  换向 。 ") == "换向"
    assert ch.clean_asr_text("") == ""
    assert ch.clean_asr_text(None) == ""


def test_clean_asr_text_keeps_english_letters():
    # 英文命令词的字母必须保留(itag 与标点仍去掉),大小写原样。
    assert ch.clean_asr_text("<|en|><|EMO_UNKNOWN|>Start!") == "Start"
    assert ch.clean_asr_text("auto cycle stop,") == "autocyclestop"


def test_describe_substitutions_english_word():
    assert ch.describe_substitutions("start", "smart") == "t->m"
    assert ch.describe_substitutions("quickstop", "quick") == "stop->∅"


def test_describe_substitutions_single_char_difference():
    assert ch.describe_substitutions("复位报警", "复卫报警") == "位->卫"


def test_describe_substitutions_identical_is_empty():
    assert ch.describe_substitutions("复位报警", "复位，报警") == ""


def test_describe_substitutions_insert_and_delete_labels():
    # delete: 原文有识别没有;insert: 识别有原文没有。
    assert ch.describe_substitutions("点动", "点") == "动->∅"
    assert ch.describe_substitutions("点", "点动") == "∅->动"


def test_describe_substitutions_empty_input_is_empty():
    assert ch.describe_substitutions("", "复卫") == ""
    assert ch.describe_substitutions("复位", "") == ""


# ---------------------------------------------------------------------------
# 音频工具
# ---------------------------------------------------------------------------

def test_resample_linear_same_rate_returns_same_length():
    data = np.ones(1600, dtype=np.float32)
    out = ch.resample_linear(data, TARGET_SR := 16000, TARGET_SR)
    assert out.size == 1600


def test_resample_linear_halves_length():
    data = np.ones(1600, dtype=np.float32)
    out = ch.resample_linear(data, 16000, 8000)
    assert out.size == 800


def test_make_noise_lengths_and_unknown_kind():
    rng = np.random.default_rng(0)
    for kind in ("white", "pink", "babble"):
        noise = ch.make_noise(kind, 8000, rng)
        assert noise.shape == (8000,)
        assert np.all(np.isfinite(noise))
    with pytest.raises(ValueError):
        ch.make_noise("unknown", 8, rng)


def test_mix_snr_controls_noise_level():
    rng = np.random.default_rng(1)
    speech = (0.5 * np.sin(
        np.linspace(0.0, 100.0, 16000))).astype(np.float32)
    noise = rng.standard_normal(16000).astype(np.float32)
    mixed = ch.mix_snr(speech, noise, 20.0)
    # 混合 = speech + scale*noise 且不 clip 时,噪声与语音的 RMS 比应接近
    # 10^(-snr/20) = 0.1。
    residual = mixed - speech
    speech_rms = float(np.sqrt(np.mean(speech ** 2)))
    residual_rms = float(np.sqrt(np.mean(residual ** 2)))
    ratio = residual_rms / speech_rms
    assert ratio == pytest.approx(0.1, rel=0.05)


def test_mix_snr_silence_noise_returns_speech():
    speech = np.ones(100, dtype=np.float32) * 0.3
    silent = np.zeros(100, dtype=np.float32)
    out = ch.mix_snr(speech, silent, 10.0)
    assert np.allclose(out, speech)


def test_mix_snr_clips_to_unit_range():
    rng = np.random.default_rng(2)
    speech = np.ones(1000, dtype=np.float32) * 0.9
    noise = rng.standard_normal(1000).astype(np.float32)
    for snr in (-5.0, 0.0, 5.0):
        mixed = ch.mix_snr(speech, noise, snr)
        assert float(np.max(np.abs(mixed))) <= 1.0 + 1e-6


def test_mix_snr_pads_short_noise_by_tiling():
    rng = np.random.default_rng(3)
    speech = rng.standard_normal(1000).astype(np.float32) * 0.1
    noise = rng.standard_normal(10).astype(np.float32)
    mixed = ch.mix_snr(speech, noise, 20.0)
    assert mixed.shape == (1000,)


# ---------------------------------------------------------------------------
# format_suggestions(输出为与 config.yaml 的 asr_homophones 同构的
# 「正确词: [错词列表]」分组片段,可直接粘贴)
# ---------------------------------------------------------------------------

def _render(counter, samples=None, existing=None, min_count=2):
    return ch.format_suggestions(
        counter, samples or {}, existing or set(), min_count)


def test_format_suggestions_filters_by_min_count_and_existing():
    counter = Counter({("复卫报警", "复位报警"): 3, ("万象", "换向"): 1})
    text = _render(counter)
    assert "复位报警:" in text and "- 复卫报警" in text
    assert "换向:" not in text  # 频次不足 min_count
    text2 = _render(counter, existing={("复卫报警", "复位报警")})
    assert "- 复卫报警" not in text2  # 已有配置不再建议


def test_format_suggestions_groups_multiple_wrong_words():
    counter = Counter({("复卫报警", "复位报警"): 3, ("部位", "复位报警"): 2})
    text = _render(counter)
    # 同一正确词的多个错词归到一组(与 config.yaml 同构,直接粘贴)。
    assert text.count("复位报警:") == 1
    assert "- 复卫报警" in text and "- 部位" in text
    # 组内按频次降序。
    assert text.index("- 复卫报警") < text.index("- 部位")


def test_format_suggestions_includes_sample_and_diff_comments():
    counter = Counter({("复卫报警", "复位报警"): 5})
    samples = {("复卫报警", "复位报警"): [
        ("复卫报警 [voice=A, rate=180, noise=white, snr=10]", "位->卫")]}
    text = _render(counter, samples=samples)
    assert "- 复卫报警  # 5 次" in text
    assert "差异: 位->卫" in text
    assert "voice=A" in text


def test_format_suggestions_empty_mentions_existing_count():
    counter = Counter({("复卫报警", "复位报警"): 3})
    text = _render(counter, existing={("复卫报警", "复位报警")})
    assert "没有达到" in text
    assert "已有 1 对" in text


def test_format_suggestions_sorts_groups_by_total_count():
    counter = Counter({("乙", "乙词"): 2, ("甲", "甲词"): 9})
    text = _render(counter)
    assert text.index("甲词:") < text.index("乙词:")


def test_format_suggestions_skips_identical_pair():
    counter = Counter({("复位报警", "复位报警"): 5})
    text = _render(counter)
    assert "- 复位报警" not in text
