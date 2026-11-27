"""Verify the onnxruntime SenseVoice backend (B2) pure logic.

No onnxruntime session, model files or GPU are needed: only the numpy
decode/normalize helpers and the lazy-loading behaviour are exercised.
"""

import numpy as np
import pytest

from industrial_asr.asr_backend.onnx_backend import (
    OnnxSenseVoiceBackend,
    _log_softmax,
)


def _backend(**kw) -> OnnxSenseVoiceBackend:
    kw.setdefault("model", "nowhere/model.onnx")
    return OnnxSenseVoiceBackend(**kw)


# ---------------------------------------------------------------- decode


def test_log_softmax_rows_sum_to_one():
    logits = np.array([[1.0, 2.0, 3.0], [0.0, 0.0, 0.0]], dtype=np.float32)
    out = _log_softmax(logits)
    assert np.allclose(np.exp(out).sum(axis=-1), 1.0, atol=1e-6)
    assert np.allclose(out[1], np.log([1 / 3] * 3), atol=1e-6)


def test_log_softmax_numerically_stable_for_large_logits():
    logits = np.array([[1000.0, 0.0, -1000.0]], dtype=np.float32)
    out = _log_softmax(logits)
    assert np.isfinite(out).all()
    assert np.allclose(np.exp(out).sum(axis=-1), 1.0, atol=1e-6)


def test_greedy_decode_collapses_repeats_and_blank():
    be = _backend()
    vocab = 5
    # 头 4 帧是标签 query, 会被跳过
    head = np.full((4, vocab), -10.0, dtype=np.float32)
    head[:, 0] = 10.0
    # blank=0, A=1, B=2: [blank, A, A, blank, B, B] -> ids [A, B], frames [1, 4]
    tail = np.full((6, vocab), -10.0, dtype=np.float32)
    for t, token in enumerate([0, 1, 1, 0, 2, 2]):
        tail[t, token] = 10.0
    ids, frames, logp = be._greedy_decode(np.vstack([head, tail]))
    assert ids == [1, 2]
    assert frames == [1, 4]
    assert logp.shape[0] == 6
    # logp 是 log 域: 强势帧的后验概率应约等于 1
    assert np.exp(logp[1, 1]) == pytest.approx(1.0, abs=1e-5)


def test_greedy_decode_all_blank():
    be = _backend()
    logits = np.full((10, 5), -1.0, dtype=np.float32)
    logits[:, 0] = 5.0
    ids, frames, _ = be._greedy_decode(logits)
    assert ids == [] and frames == []


def test_greedy_decode_empty_after_head_strip():
    be = _backend()
    ids, frames, logp = be._greedy_decode(np.zeros((4, 5), dtype=np.float32))
    assert ids == [] and frames == [] and logp.shape[0] == 0


# ------------------------------------------------------------------ text


def test_ids_to_text_strips_tags_and_underscores():
    be = _backend()
    be._id2piece = ["<blk>", "<|zh|>", "<|NEUTRAL|>", "<|Speech|>",
                    "<|withitn|>", "你", "好", "▁world"]
    text, raw = be._ids_to_text([1, 2, 3, 4, 5, 6, 7])
    assert text == "你好 world"
    assert raw == "<|zh|><|NEUTRAL|><|Speech|><|withitn|>你好▁world"


def test_detected_language_auto_uses_tag():
    be = _backend()
    assert be._detected_language("<|en|>hello", "auto") == "en"
    assert be._detected_language("<|zh|>你好", "auto") == "zh"
    # 显式语言不被标签覆盖
    assert be._detected_language("<|zh|>你好", "en") == "en"
    assert be._detected_language("no tag here", "auto") == "auto"


def test_language_id_falls_back_to_auto():
    be = _backend()
    assert be._language_id("zh") == 3
    assert be._language_id("en") == 4
    assert be._language_id("made-up-lang") == 0  # auto
    assert be._language_id("") == 0
    assert be._language_id(None) == 0


# ----------------------------------------------------------------- audio


def test_prepare_audio_array_clips_and_validates():
    audio = np.array([0.5, -0.5, 2.0, -2.0], dtype=np.float32)
    prepared = OnnxSenseVoiceBackend._prepare_audio_array(audio)
    assert prepared.max() <= 1.0 and prepared.min() >= -1.0
    with pytest.raises(ValueError):
        OnnxSenseVoiceBackend._prepare_audio_array(np.array([], dtype=np.float32))
    with pytest.raises(ValueError):
        OnnxSenseVoiceBackend._prepare_audio_array(
            np.array([np.nan, 0.1], dtype=np.float32))


def test_prepare_audio_array_flattens_and_contiguity():
    stereo = np.zeros((100, 2), dtype=np.float32)
    prepared = OnnxSenseVoiceBackend._prepare_audio_array(stereo)
    assert prepared.shape == (200,)
    assert prepared.flags["C_CONTIGUOUS"]


# ------------------------------------------------------------ lazy setup


def test_constructor_is_lazy_no_model_load():
    # 构造不得触发 onnxruntime/模型加载(_ensure_loaded 才加载)
    be = _backend(model="missing/model.onnx")
    assert be._session is None
    assert be.name == "sensevoice_onnx"
    assert be._inference_lock is not None


def test_device_normalization():
    assert _backend(device="cuda:0")._device == "cuda:0"
    assert _backend(device="cuda")._device == "cuda"
    assert _backend(device="CPU")._device == "cpu"
    assert _backend(device=None)._device == "cpu"


# ------------------------------------------------------- confidence core


def test_confidence_skips_label_tokens(monkeypatch):
    """标签 token(<|zh|> 等)不得计入句级置信度(与 funasr 语义对齐)。"""
    be = _backend()
    be._ensure_loaded = lambda: be  # 跳过模型加载
    be._language = "zh"
    be._use_itn = True
    be._ctc_confidence = True
    be._id2piece = ["<blk>", "<|zh|>", "<|NEUTRAL|>", "你", "好"]
    be._lid = {"zh": 3, "auto": 0}
    be._textnorm = {"withitn": 14, "woitn": 15}

    vocab = 5

    def fake_run_logits(audio, lang_id):
        head = np.full((4, vocab), -1e9, dtype=np.float32)
        head[:, 0] = 10.0
        body = np.full((6, vocab), -1e9, dtype=np.float32)
        # 帧: [zh, NEUTRAL, 你, 你, 好, 好] 概率精确受控
        body[0, 1] = 10.0
        body[1, 2] = 10.0
        body[2, 3], body[2, 0] = np.log(0.6), np.log(0.4)
        body[3, 3], body[3, 0] = np.log(0.6), np.log(0.4)
        body[4, 4], body[4, 0] = np.log(0.9), np.log(0.1)
        body[5, 4], body[5, 0] = np.log(0.9), np.log(0.1)
        return np.vstack([head, body])

    monkeypatch.setattr(be, "_run_logits", fake_run_logits)
    result = be.transcribe_array(np.zeros(16000, dtype=np.float32))

    assert result.text == "你好"
    # 置信度只含 你/好: exp(mean(log(0.6), log(0.9))) = sqrt(0.54)
    assert result.logprob_mean == pytest.approx((0.6 * 0.9) ** 0.5, rel=1e-4)
    pieces = [rec["token"] for rec in result.extras["token_confidences"]]
    assert pieces == ["你", "好"]
    assert result.extras["token_count"] == 4  # 原始 ids 含标签


def test_confidence_empty_when_all_labels(monkeypatch):
    """全部 token 都是标签时, 置信度保持 0(不除零)。"""
    be = _backend()
    be._ensure_loaded = lambda: be
    be._language = "zh"
    be._use_itn = True
    be._ctc_confidence = True
    be._id2piece = ["<blk>", "<|zh|>"]
    be._lid = {"zh": 3, "auto": 0}
    be._textnorm = {"withitn": 14, "woitn": 15}

    def fake_run_logits(audio, lang_id):
        logits = np.full((6, 2), -10.0, dtype=np.float32)
        logits[:, 1] = 10.0
        return logits

    monkeypatch.setattr(be, "_run_logits", fake_run_logits)
    result = be.transcribe_array(np.zeros(16000, dtype=np.float32))
    assert result.text == ""
    assert result.logprob_mean == 0.0
    assert "token_confidences" not in result.extras


# ------------------------------------------------- asr_server wiring


def test_asr_server_build_backend_onnx_branch(tmp_path, monkeypatch):
    """config backend=sensevoice_onnx 应构造 OnnxSenseVoiceBackend(不 import torch)"""
    from industrial_asr.voice_operator import asr_server

    cfg = tmp_path / "config.yaml"
    (tmp_path / "models").mkdir()
    onnx_file = tmp_path / "models" / "model.onnx"
    onnx_file.write_bytes(b"dummy")
    cfg.write_text(
        "asr:\n"
        "  backend: sensevoice_onnx\n"
        "  model: models/model.onnx\n"
        "  device: cpu\n"
        "  use_itn: false\n"
        "  language: en\n"
        "  ctc_confidence: true\n"
        "  ncpu: 2\n",
        encoding="utf-8")
    backend = asr_server.build_backend_from_config(cfg)
    assert isinstance(backend, OnnxSenseVoiceBackend)
    assert backend._model_path == onnx_file.resolve()
    assert backend._use_itn is False
    assert backend._language == "en"
    assert backend._num_threads == 2
