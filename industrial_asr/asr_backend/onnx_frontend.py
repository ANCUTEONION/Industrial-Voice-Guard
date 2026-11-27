# -*- coding: utf-8 -*-
"""B2 纯 numpy 前端: kaldi fbank + LFR + CMVN。

为 onnxruntime 推理提供与 funasr WavFrontend 对齐的特征, 使 B2(onnx)链路的
置信度信号与现役 funasr 链路可比。逐项对照:

- torchaudio.compliance.kaldi.fbank:
  hamming(periodic=False)/80 mel/25ms/10ms/snip_edges/preemphasis 0.97/
  remove_dc_offset/use_power/use_log_fbank/low 20/high 0(Nyquist)/
  use_energy=False/round_to_power_of_two。EPSILON=float32 eps。
- funasr.frontends.wav_frontend: 波形 x32768, apply_lfr(m=7,n=6) 后
  apply_cmvn(am.mvn 的 <AddShift> 加、<Rescale> 乘)。

与现役链路唯一的(有意)差异: dither 固定为 0。funasr 运行时 dither=1.0,
实测同一音频置信度有 ±3e-4 抖动(远低于 0.75 阈值, 从未暴露); 本前端为
确定版, 特征更稳, 且与 sherpa-onnx C++ 前端(无 dither)一致。
"""
from __future__ import annotations

import numpy as np

_EPS = float(np.finfo(np.float32).eps)


def _mel_scale(freq):
    return 1127.0 * np.log(1.0 + np.asarray(freq, dtype=np.float64) / 700.0)


def _next_pow2(x: int) -> int:
    return 1 if x == 0 else 2 ** (x - 1).bit_length()


def kaldi_fbank(wave: np.ndarray, fs: int = 16000, n_mels: int = 80,
                frame_length: float = 25.0, frame_shift: float = 10.0) -> np.ndarray:
    """torchaudio.compliance.kaldi.fbank 的 numpy 复刻(参数见模块 docstring)。

    ``wave`` 为 int16 幅度的波形(float32 值域约 [-32768, 32767])。
    返回 (帧数, n_mels) 的 log-mel fbank。
    """
    wave = np.asarray(wave, dtype=np.float64)
    n = wave.size
    window_size = int(fs * frame_length * 0.001)   # 400
    window_shift = int(fs * frame_shift * 0.001)    # 160
    padded = _next_pow2(window_size)                # 512
    if n < window_size:
        return np.zeros((0, n_mels), dtype=np.float32)
    m = 1 + (n - window_size) // window_shift

    # 分帧 (m, 400)
    idx = np.arange(window_size)[None, :] + window_shift * np.arange(m)[:, None]
    frames = wave[idx]

    # remove_dc_offset
    frames = frames - frames.mean(axis=1, keepdims=True)
    # preemphasis 0.97: x[j] -= 0.97*x[j-1], j=0 不减(左侧 replicate 补)
    frames = frames - 0.97 * np.pad(frames, ((0, 0), (1, 0)), mode="edge")[:, :-1]
    # hamming window, periodic=False (kaldi 语义, 分母 N-1)
    w = 0.54 - 0.46 * np.cos(
        2.0 * np.pi * np.arange(window_size) / (window_size - 1))
    frames = frames * w
    # 补零到 512 后 rfft -> power spectrum (m, 257)
    frames = np.pad(frames, ((0, 0), (0, padded - window_size)))
    spectrum = np.abs(np.fft.rfft(frames, axis=1)) ** 2

    # kaldi mel filterbank (n_mels, 256) -> pad 零列 -> (n_mels, 257)
    num_fft_bins = padded // 2                      # 256
    fft_bin_width = fs / padded                     # 31.25
    mel_low = _mel_scale(20.0)
    mel_high = _mel_scale(fs / 2.0)
    delta = (mel_high - mel_low) / (n_mels + 1)
    b = np.arange(n_mels)[:, None]
    left = mel_low + b * delta
    center = mel_low + (b + 1.0) * delta
    right = mel_low + (b + 2.0) * delta
    mel = _mel_scale(fft_bin_width * np.arange(num_fft_bins))[None, :]
    up = (mel - left) / (center - left)
    down = (right - mel) / (right - center)
    banks = np.maximum(0.0, np.minimum(up, down))
    banks = np.pad(banks, ((0, 0), (0, 1)))

    mel_e = spectrum @ banks.T                      # (m, n_mels)
    mel_e = np.log(np.maximum(mel_e, _EPS))
    return mel_e.astype(np.float32)


def apply_lfr(feat: np.ndarray, lfr_m: int = 7, lfr_n: int = 6) -> np.ndarray:
    """funasr wav_frontend.apply_lfr 的 numpy 复刻。

    首帧复制 (m-1)//2 次做左填充; 末帧复制补右; 行 i = 帧 [i*n, i*n+m) 展平。
    """
    feat = np.asarray(feat, dtype=np.float32)
    T = feat.shape[0]
    if T == 0:
        return feat
    T_lfr = int(np.ceil(T / lfr_n))
    feat_dim = feat.shape[-1]

    left = np.repeat(feat[0:1], (lfr_m - 1) // 2, axis=0)
    feat = np.vstack((left, feat))
    T = T + (lfr_m - 1) // 2

    last_idx = (T - lfr_m) // lfr_n + 1
    num_padding = lfr_m - (T - last_idx * lfr_n)
    if num_padding > 0:
        num_padding = int(
            (2 * lfr_m - 2 * T + (T_lfr - 1 + last_idx) * lfr_n) / 2
            * (T_lfr - last_idx))
        if num_padding > 0:
            feat = np.vstack([feat] + [feat[-1:]] * num_padding)

    out = np.lib.stride_tricks.as_strided(
        feat,
        shape=(T_lfr, lfr_m, feat_dim),
        strides=(lfr_n * feat.strides[0], feat.strides[0], feat.strides[1]),
    )
    return out.reshape(T_lfr, lfr_m * feat_dim).astype(np.float32)


def load_cmvn(cmvn_file):
    """读 kaldi am.mvn: <AddShift> 行(加)、<Rescale> 行(乘)。"""
    add_shift = rescale = None
    with open(cmvn_file, "r", encoding="utf-8") as f:
        lines = f.readlines()
    for i, line in enumerate(lines):
        head = line.split()
        if not head:
            continue
        if head[0] == "<AddShift>" and i + 1 < len(lines):
            nxt = lines[i + 1].split()
            if nxt and nxt[0] == "<LearnRateCoef>":
                add_shift = np.array(nxt[3:len(nxt) - 1], dtype=np.float32)
        elif head[0] == "<Rescale>" and i + 1 < len(lines):
            nxt = lines[i + 1].split()
            if nxt and nxt[0] == "<LearnRateCoef>":
                rescale = np.array(nxt[3:len(nxt) - 1], dtype=np.float32)
    if add_shift is None or rescale is None:
        raise ValueError("am.mvn 缺少 <AddShift>/<Rescale>: %s" % cmvn_file)
    return add_shift, rescale


class OnnxFrontend:
    """int16 幅度波形 -> [T, n_mels*lfr_m] 特征(B2/onnxruntime 输入)。"""

    def __init__(self, cmvn_file=None, lfr_m: int = 7, lfr_n: int = 6,
                 fs: int = 16000, n_mels: int = 80,
                 frame_length: float = 25.0, frame_shift: float = 10.0):
        self.fs = fs
        self.n_mels = n_mels
        self.frame_length = frame_length
        self.frame_shift = frame_shift
        self.lfr_m = lfr_m
        self.lfr_n = lfr_n
        self.add_shift, self.rescale = (
            load_cmvn(cmvn_file) if cmvn_file else (None, None))

    def output_size(self) -> int:
        return self.n_mels * self.lfr_m

    def __call__(self, wave: np.ndarray) -> np.ndarray:
        """wave: float32 波形, 值域 [-1, 1](乘 32768 后进入 fbank)。"""
        wave = np.asarray(wave, dtype=np.float32).reshape(-1)
        mat = kaldi_fbank(
            wave * 32768.0, fs=self.fs, n_mels=self.n_mels,
            frame_length=self.frame_length, frame_shift=self.frame_shift)
        if self.lfr_m != 1 or self.lfr_n != 1:
            mat = apply_lfr(mat, self.lfr_m, self.lfr_n)
        if self.add_shift is not None:
            dim = mat.shape[-1]
            mat = mat + self.add_shift[:dim]
            mat = mat * self.rescale[:dim]
        return mat.astype(np.float32)
