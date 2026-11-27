"""Verify the pure-numpy B2 frontend (kaldi fbank + LFR + CMVN).

These tests only exercise numpy logic; no torch/funasr/onnxruntime and no
model files are needed, so they run in every environment.
"""

import numpy as np
import pytest

from industrial_asr.asr_backend.onnx_frontend import (
    OnnxFrontend,
    apply_lfr,
    kaldi_fbank,
    load_cmvn,
)


def _wave(seconds: float = 1.0, amp: float = 0.05, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return (rng.normal(0, amp, int(16000 * seconds))).astype(np.float32)


def test_kaldi_fbank_frame_count_formula():
    # snip_edges=True: 帧数 = 1 + (N - 400) // 160
    for n in (16000, 64000, 8000, 16000 + 159, 16000 + 160):
        feat = kaldi_fbank(np.zeros(n, dtype=np.float32))
        expected = 0 if n < 400 else 1 + (n - 400) // 160
        assert feat.shape == (expected, 80), (n, feat.shape)


def test_kaldi_fbank_short_input_returns_empty():
    assert kaldi_fbank(np.zeros(399, dtype=np.float32)).shape == (0, 80)


def test_kaldi_fbank_deterministic_and_finite():
    wave = _wave(seconds=0.5, seed=3)
    a = kaldi_fbank(wave)
    b = kaldi_fbank(wave)
    assert np.array_equal(a, b)  # dither=0: 确定性
    assert np.isfinite(a).all()
    # log-mel 值域合理(全零波形 -> log(eps) 量级下界)
    silence = kaldi_fbank(np.zeros(16000, dtype=np.float32))
    assert float(silence.max()) <= 1.0


def test_kaldi_fbank_zero_wave_hits_eps_floor():
    # 全零帧的 mel 能量为 0, log(max(0, eps)) 应等于 log(float32 eps)
    silence = kaldi_fbank(np.zeros(16000, dtype=np.float32))
    assert silence.min() == pytest.approx(np.log(np.finfo(np.float32).eps),
                                          rel=1e-6)


def test_apply_lfr_shape_formula():
    for T in (1, 5, 6, 7, 13, 100):
        feat = np.zeros((T, 80), dtype=np.float32)
        out = apply_lfr(feat, lfr_m=7, lfr_n=6)
        assert out.shape == (int(np.ceil(T / 6)), 560), (T, out.shape)


def test_apply_lfr_rows_are_concatenated_frames():
    # T=6, m=7, n=6: 左侧复制首帧 3 次 -> 9 帧; T_lfr=1; 行 0 = 帧 [0:7]
    feat = np.arange(6 * 2, dtype=np.float32).reshape(6, 2)
    out = apply_lfr(feat, lfr_m=7, lfr_n=6)
    assert out.shape == (1, 14)
    expected = np.concatenate([feat[0]] * 3 + [feat[0], feat[1], feat[2], feat[3]])
    assert np.allclose(out[0], expected)


def test_apply_lfr_empty():
    assert apply_lfr(np.zeros((0, 80), dtype=np.float32)).shape == (0, 80)


def test_load_cmvn_parses_kaldi_am_mvn(tmp_path):
    # 真实 am.mvn 段格式:
    #   <AddShift> 560 560 \n<LearnRateCoef> 0 [ v1 v2 ... ]
    am_mvn = tmp_path / "am.mvn"
    am_mvn.write_text(
        "<Nnet> \n"
        "<AddShift> 4 4 \n"
        "<LearnRateCoef> 0 [ 0.1 0.2 0.3 0.4 ]\n"
        "<Rescale> 4 4 \n"
        "<LearnRateCoef> 0 [ 1.0 2.0 3.0 4.0 ]\n",
        encoding="utf-8")
    add_shift, rescale = load_cmvn(str(am_mvn))
    assert np.allclose(add_shift, [0.1, 0.2, 0.3, 0.4])
    assert np.allclose(rescale, [1.0, 2.0, 3.0, 4.0])


def test_load_cmvn_rejects_missing_sections(tmp_path):
    bad = tmp_path / "bad.mvn"
    bad.write_text("<NOP>\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_cmvn(str(bad))


def test_frontend_end_to_without_cmvn():
    fe = OnnxFrontend()  # 无 CMVN: 只 fbank + LFR
    out = fe(_wave(seconds=0.3, seed=1))
    assert out.dtype == np.float32
    assert out.shape[1] == 560
    assert np.isfinite(out).all()


def test_frontend_applies_cmvn(tmp_path):
    # am.mvn 是 560 维(80 mel x LFR 7); 前 2 列非平凡, 其余列
    # shift=0 / scale=1(即不变)
    shift_pad = " ".join(["0.0"] * 558)
    scale_pad = " ".join(["1.0"] * 558)
    am_mvn = tmp_path / "am.mvn"
    am_mvn.write_text(
        "<Nnet> \n"
        "<AddShift> 560 560 \n"
        "<LearnRateCoef> 0 [ -1.0 -2.0 " + shift_pad + " ]\n"
        "<Rescale> 560 560 \n"
        "<LearnRateCoef> 0 [ 2.0 0.5 " + scale_pad + " ]\n",
        encoding="utf-8")
    fe_plain = OnnxFrontend()
    fe_cmvn = OnnxFrontend(cmvn_file=str(am_mvn))
    wave = _wave(seconds=0.2, seed=5)
    plain = fe_plain(wave)
    shifted = fe_cmvn(wave)
    # CMVN 按 funasr 语义: (特征 + shift) * scale, 逐列广播
    shift = np.zeros(560, dtype=np.float32)
    shift[:2] = [-1.0, -2.0]
    scale = np.ones(560, dtype=np.float32)
    scale[:2] = [2.0, 0.5]
    expected = (plain + shift) * scale
    assert np.allclose(shifted, expected, atol=1e-5)
    # 后 558 列不变
    assert np.allclose(shifted[:, 2:], plain[:, 2:], atol=1e-5)


def test_frontend_is_sensitive_to_amplitude():
    # 前端内部 x32768: 幅度不同的波形产生不同特征; 值域内 clip 无影响
    wave = _wave(seconds=0.1, seed=7)
    fe = OnnxFrontend()
    assert not np.allclose(fe(wave), fe(wave * 2.0), atol=1e-3)
    assert np.array_equal(fe(wave), fe(np.clip(wave, -1, 1)))
