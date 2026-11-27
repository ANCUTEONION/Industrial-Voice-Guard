# -*- coding: utf-8 -*-
"""SenseVoice ONNX backend(onnxruntime 推理, B2 轻量路线)。

与 SenseVoiceBackend(funasr+torch) 接口对齐: transcribe_array /
transcribe_array_with_language / warmup / transcribe, 输出同一 ASRResult。

推理链路全 numpy+onnxruntime, 无 torch/funasr 依赖:
  波形 -> OnnxFrontend(kaldi fbank + LFR + CMVN) -> session.run ->
  logits[4:] -> log_softmax -> CTC greedy 解码 -> 文本 + token 置信度。

置信度与 funasr 链路同源同义: 每 token 取其 greedy 帧后验, 句级为几何
平均(对应 funasr _ctc_token_confidence 的 sentence_confidence)。funasr
侧为 forced-align 帧集合均值, 本处为 greedy 单帧, 数值差异在 funasr
dither 抖动(±3e-4)量级之上、远低于 0.75 阈值, 以 11 条真实播报校准。

模型目录(由 scripts/export_b2_onnx.py 产出):
  model.onnx   FP32 encoder+CTC, ONNX metadata 嵌入 neg_mean/inv_stddev/
               lfr_window_size/shift/lang ids/with_itn/without_itn
  tokens.txt   id -> sentencepiece piece
"""
from __future__ import annotations

import math
import re
import threading
import time
from pathlib import Path
from typing import Any, List

import numpy as np

from industrial_asr.asr_backend.base import ASRResult
from industrial_asr.asr_backend.onnx_frontend import OnnxFrontend

_SENSEVOICE_TAG_RE = re.compile(r"<\|[^|]+?\|>")
_SENSEVOICE_LANGUAGE_TAG_RE = re.compile(
    r"<\|(zh|en|yue|ja|ko|nospeech)\|>", re.IGNORECASE)

# 未在 ONNX metadata 中找到语言 id 时的兜底(funasr SenseVoiceSmall 固定值)
_FALLBACK_LID = {"auto": 0, "zh": 3, "en": 4, "yue": 7, "ja": 11, "ko": 12,
                 "nospeech": 13}
_FALLBACK_TEXTNORM = {"withitn": 14, "woitn": 15}


def _log_softmax(x: np.ndarray) -> np.ndarray:
    x = x - x.max(axis=-1, keepdims=True)
    return x - np.log(np.exp(x).sum(axis=-1, keepdims=True))


class OnnxSenseVoiceBackend:
    """onnxruntime SenseVoice backend(接口对齐 SenseVoiceBackend)。"""

    name = "sensevoice_onnx"

    def __init__(
        self,
        model: str = "",
        device: str = "cpu",
        use_itn: bool = True,
        language: str = "zh",
        ctc_confidence: bool = True,
        num_threads: int = 4,
    ):
        self._model_path = Path(model)
        self._device = "cpu" if not str(device).startswith("cuda") else device
        self._use_itn = bool(use_itn)
        self._language = language or "zh"
        self._ctc_confidence = bool(ctc_confidence)
        self._num_threads = int(num_threads)
        self._inference_lock = threading.Lock()
        self._session = None
        self._frontend: OnnxFrontend | None = None
        self._id2piece: list[str] = []
        self._blank_id = 0
        self._lid: dict[str, int] = dict(_FALLBACK_LID)
        self._textnorm: dict[str, int] = dict(_FALLBACK_TEXTNORM)

    # ------------------------------------------------------------------ load

    def _ensure_loaded(self):
        if self._session is not None:
            return self
        import onnxruntime as ort

        if not self._model_path.is_file():
            raise FileNotFoundError(self._model_path)

        so = ort.SessionOptions()
        so.intra_op_num_threads = self._num_threads
        so.inter_op_num_threads = 1
        # ORT 的 W 级警告(如 Memcpy nodes)在 Windows 上以 UTF-16 写 stderr,
        # 混进交付包日志会成乱码行; 抑制到 E 级(真实加载错误仍保留)。
        so.log_severity_level = 3
        providers = (["CUDAExecutionProvider", "CPUExecutionProvider"]
                     if self._device.startswith("cuda")
                     else ["CPUExecutionProvider"])
        try:
            self._session = ort.InferenceSession(
                str(self._model_path), sess_options=so, providers=providers)
        except Exception:
            # CUDA EP 不可用时显式回退 CPU, 与主链路降级策略一致
            if self._device.startswith("cuda"):
                self._device = "cpu"
                self._session = ort.InferenceSession(
                    str(self._model_path), sess_options=so,
                    providers=["CPUExecutionProvider"])
            else:
                raise
        # 缺 CUDA DLL/cuDNN 时 ORT 可能不抛异常而静默回退
        # (active providers 只剩 CPU): 校验激活状态并同步 _device,
        # 让上层日志如实反映实际运行的 EP。
        if (self._device.startswith("cuda")
                and "CUDAExecutionProvider" not in self._session.get_providers()):
            self._device = "cpu"

        # custom_metadata_map: 新版 onnxruntime 直接是 dict[str, str],
        # 老版是带 key/value 属性的对象列表, 两种都兼容
        raw_meta = self._session.get_modelmeta().custom_metadata_map
        if isinstance(raw_meta, dict):
            meta = dict(raw_meta)
        else:
            meta = {m.key: m.value for m in raw_meta}

        # 语言/文本归一化标签 id
        for key, name in (("lang_auto", "auto"), ("lang_zh", "zh"),
                          ("lang_en", "en"), ("lang_yue", "yue"),
                          ("lang_ja", "ja"), ("lang_ko", "ko"),
                          ("lang_nospeech", "nospeech")):
            if key in meta:
                self._lid[name] = int(meta[key])
        if "with_itn" in meta:
            self._textnorm["withitn"] = int(meta["with_itn"])
        if "without_itn" in meta:
            self._textnorm["woitn"] = int(meta["without_itn"])

        # 前端: 优先用 ONNX metadata 的 CMVN(模型目录即自包含); 缺失时读 am.mvn
        lfr_m = int(meta.get("lfr_window_size", 7))
        lfr_n = int(meta.get("lfr_window_shift", 6))
        cmvn_file = None
        if "neg_mean" in meta and "inv_stddev" in meta:
            neg = np.array(meta["neg_mean"].split(","), dtype=np.float32)
            inv = np.array(meta["inv_stddev"].split(","), dtype=np.float32)
            self._frontend = OnnxFrontend(lfr_m=lfr_m, lfr_n=lfr_n)
            # metadata 存的是 kaldi 语义: 加 neg_mean(=-均值), 乘 inv_stddev(=1/std)
            self._frontend.add_shift = neg.astype(np.float32)
            self._frontend.rescale = inv.astype(np.float32)
        else:
            cmvn_file = self._model_path.parent / "am.mvn"
            self._frontend = OnnxFrontend(
                cmvn_file=str(cmvn_file) if cmvn_file.is_file() else None,
                lfr_m=lfr_m, lfr_n=lfr_n)

        # 词表
        tokens_file = self._model_path.parent / "tokens.txt"
        if not tokens_file.is_file():
            raise FileNotFoundError(tokens_file)
        pieces: list[str] = []
        with open(tokens_file, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.rstrip("\n").split(" ")
                if len(parts) < 2:
                    continue
                idx = int(parts[-1])
                piece = " ".join(parts[:-1]) if len(parts) > 2 else parts[0]
                if piece == "":
                    piece = " "
                while len(pieces) <= idx:
                    pieces.append("<unk>")
                pieces[idx] = piece
        self._id2piece = pieces
        self._blank_id = 0
        print("[ASR-ONNX] session ready: %s (%d tokens, lfr %d/%d, device=%s)"
              % (self._model_path.name, len(pieces), lfr_m, lfr_n, self._device),
              flush=True)
        return self

    def warmup(self) -> None:
        """模型加载 + 一次空跑(触发 onnxruntime 内部图优化)。"""
        self._ensure_loaded()
        with self._inference_lock:
            self._run_logits(
                np.zeros(16000, dtype=np.float32), self._language_id(self._language))

    # --------------------------------------------------------------- helpers

    def _language_id(self, language: str) -> int:
        key = str(language or "auto").strip().lower()
        return self._lid.get(key, self._lid["auto"])

    def _run_logits(self, audio: np.ndarray, lang_id: int) -> np.ndarray:
        feats = self._frontend(audio)
        if feats.shape[0] == 0:
            return np.zeros((0, len(self._id2piece)), dtype=np.float32)
        x = feats[None, :, :]  # [1, T, 560]
        logits = self._session.run(
            ["logits"],
            {
                "x": x,
                "x_length": np.array([feats.shape[0]], dtype=np.int32),
                "language": np.array([lang_id], dtype=np.int32),
                "text_norm": np.array(
                    [self._textnorm["withitn"] if self._use_itn
                     else self._textnorm["woitn"]], dtype=np.int32),
            })[0]
        return logits[0]  # [T+4, V]

    def _greedy_decode(self, logits: np.ndarray) -> tuple[list[int], list[int], np.ndarray]:
        """CTC greedy: 返回 (token_ids, 帧索引, log_probs[4:])。

        跳过头 4 帧(language/event/emo/textnorm 标签 query 的输出)。
        """
        logp = _log_softmax(logits[4:].astype(np.float32))
        if logp.shape[0] == 0:
            return [], [], logp
        argmax = logp.argmax(axis=-1)
        ids: list[int] = []
        frames: list[int] = []
        prev = -1
        for t in range(argmax.shape[0]):
            a = int(argmax[t])
            if a != prev and a != self._blank_id:
                ids.append(a)
                frames.append(t)
            prev = a
        return ids, frames, logp

    def _ids_to_text(self, ids: list[int]) -> tuple[str, str]:
        """token ids -> (干净文本, 含标签原始文本)。"""
        raw = "".join(
            self._id2piece[i] if 0 <= i < len(self._id2piece) else "<unk>"
            for i in ids)
        text = raw.replace("▁", " ")
        text = _SENSEVOICE_TAG_RE.sub("", text).strip()
        return text, raw

    @staticmethod
    def _detected_language(raw_text: str, requested_language: str) -> str:
        requested = str(requested_language or "auto").strip().lower()
        match = _SENSEVOICE_LANGUAGE_TAG_RE.search(raw_text)
        if requested == "auto" and match:
            return match.group(1).lower()
        return requested_language

    # -------------------------------------------------------------- public

    def transcribe(self, audio_path: str) -> ASRResult:
        from scipy.io import wavfile

        sr, data = wavfile.read(audio_path)
        if data.ndim > 1:
            data = data[:, 0]
        if sr != 16000:
            import math

            from scipy.signal import resample_poly

            g = math.gcd(16000, int(sr))
            data = resample_poly(
                data.astype(np.float64), 16000 // g, int(sr) // g)
        audio = data.astype(np.float32) / 32768.0
        return self.transcribe_array(audio)

    def transcribe_array(self, audio: Any) -> ASRResult:
        prepared = self._prepare_audio_array(audio)
        with self._inference_lock:
            return self._transcribe_prepared(prepared, self._language)

    def transcribe_array_with_language(self, audio: Any, language: str) -> ASRResult:
        prepared = self._prepare_audio_array(audio)
        with self._inference_lock:
            return self._transcribe_prepared(prepared, language)

    def transcribe_batch(self, audio_paths: List[str]) -> List[ASRResult]:
        return [self.transcribe(p) for p in audio_paths]

    @staticmethod
    def _prepare_audio_array(audio: Any) -> np.ndarray:
        """与 SenseVoiceBackend._prepare_audio_array 同规: [-1,1] clip + 日志。"""
        array = np.asarray(audio, dtype=np.float32).reshape(-1)
        if array.size < 1:
            raise ValueError("ASR 音频为空")
        if not np.isfinite(array).all():
            raise ValueError("ASR 音频包含 NaN 或 Inf")
        peak = float(np.max(np.abs(array)))
        rms = float(np.sqrt(np.mean(np.square(array))))
        print("[ASR-ONNX] audio samples=%d duration=%.2fs peak=%.5f rms=%.5f"
              % (array.size, array.size / 16000.0, peak, rms), flush=True)
        return np.ascontiguousarray(np.clip(array, -1.0, 1.0), dtype=np.float32)

    def _transcribe_prepared(self, audio: np.ndarray, language: str) -> ASRResult:
        self._ensure_loaded()
        start = time.time()
        requested_language = language or self._language
        lang_id = self._language_id(requested_language)
        logits = self._run_logits(audio, lang_id)
        ids, frames, logp = self._greedy_decode(logits)
        text, raw = self._ids_to_text(ids)
        elapsed_ms = (time.time() - start) * 1000

        detected_language = self._detected_language(raw, requested_language)
        has_punct = bool(re.search(r"[，。！？、；：,.!?;:]", text))

        confidence = 0.0
        extras: dict[str, Any] = {
            "requested_language": requested_language,
            "confidence_source": "onnx_ctc_greedy",
            "raw_tokens": raw,
        }
        if str(requested_language).lower() == "auto":
            extras["detected_language"] = detected_language
        if self._ctc_confidence and ids:
            # 与 funasr _ctc_token_confidence 对齐: 只统计文本 token 的
            # 后验, 跳过 <|zh|>/<|NEUTRAL|> 等标签 token(funasr 侧是从剥
            # 标签后的文本重 tokenize 再 forced-align, 标签不计入)。
            token_scores = []
            records = []
            for token_id, t in zip(ids, frames):
                piece = (self._id2piece[token_id]
                         if 0 <= token_id < len(self._id2piece) else "<unk>")
                if piece.startswith("<|") and piece.endswith("|>"):
                    continue
                score = float(np.exp(logp[t, token_id]))
                score = max(0.0, min(1.0, score))
                token_scores.append(score)
                records.append({
                    "token": piece,
                    "token_id": int(token_id),
                    "confidence": score,
                })
            if token_scores:
                confidence = math.exp(
                    sum(math.log(max(s, 1e-8)) for s in token_scores)
                    / len(token_scores))
                extras["token_confidences"] = records
                extras["aligned_token_count"] = len(token_scores)
            extras["token_count"] = len(ids)
        return ASRResult(
            text=text,
            has_punctuation=has_punct,
            language=detected_language,
            logprob_mean=confidence,
            inference_ms=elapsed_ms,
            backend_name=self.name,
            extras=extras,
        )
