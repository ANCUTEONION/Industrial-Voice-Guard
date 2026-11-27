"""faster-whisper transcription with industrial term normalization."""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any

from industrial_asr.inference.postprocess import load_term_map, normalize_text


class FasterWhisperTranscriber:
    """Transcribe audio with faster-whisper and normalize industrial terms."""

    def __init__(
        self,
        model_path: str | Path,
        device: str,
        compute_type: str,
        language: str,
        terms_path: str | Path,
        beam_size: int,
        initial_prompt: str,
    ) -> None:
        from faster_whisper import WhisperModel

        self.model = WhisperModel(
            str(model_path),
            device=device,
            compute_type=compute_type,
        )
        self.language = language
        self.beam_size = beam_size
        self.initial_prompt = initial_prompt
        self.term_map = load_term_map(terms_path)

    def transcribe(self, audio_path: str | Path) -> dict[str, Any]:
        start = time.perf_counter()
        segments, info = self.model.transcribe(
            str(audio_path),
            language=self.language,
            beam_size=self.beam_size,
            initial_prompt=self.initial_prompt,
        )
        # segments 是生成器,只能遍历一次:在一次循环里收集文本与置信度信号
        texts: list[str] = []
        avg_logprobs: list[float] = []
        no_speech_probs: list[float] = []
        for segment in segments:
            texts.append(segment.text)
            avg_logprobs.append(segment.avg_logprob)
            no_speech_probs.append(segment.no_speech_prob)
        raw_prediction = "".join(texts).strip()
        process_seconds = time.perf_counter() - start

        prediction = normalize_text(raw_prediction, self.term_map)
        logprob_mean, no_speech_prob, confidence = self._aggregate_confidence(
            texts, avg_logprobs, no_speech_probs
        )

        return {
            "audio": str(audio_path),
            "raw_prediction": raw_prediction,
            "prediction": prediction,
            "process_seconds": process_seconds,
            "duration": info.duration,
            "logprob_mean": logprob_mean,
            "no_speech_prob": no_speech_prob,
            "confidence": confidence,
        }

    @staticmethod
    def _aggregate_confidence(
        texts: list[str],
        avg_logprobs: list[float],
        no_speech_probs: list[float],
    ) -> tuple[float | None, float | None, float]:
        """从 segment 级 avg_logprob/no_speech_prob 聚合句级置信度。

        - 权重 = 段文本字符数(近似 token 数),空段权重 1 避免除零
        - confidence = exp(logprob_mean)(平均 token 概率,0-1)
        - 无段时返回 (None, None, 0.0) -> 触发"重说"闸门

        avg_logprob 是 faster-whisper 的 token 平均对数概率(通常 -1~0,
        越接近 0 越确定);exp() 还原为概率,是社区常用置信度估计。
        阈值标定见 P4(安静/嘈杂各测一批)。
        """
        weights = [max(len(t.strip()), 1) for t in texts]
        total = sum(weights)
        if total == 0:
            return None, None, 0.0
        logprob_mean = sum(lp * w for lp, w in zip(avg_logprobs, weights)) / total
        no_speech = sum(p * w for p, w in zip(no_speech_probs, weights)) / total
        return logprob_mean, no_speech, math.exp(logprob_mean)

    def transcribe_to_text(self, audio_path: str | Path) -> str:
        """Return only the normalized prediction text for a single audio file.

        Lightweight public method for callers (e.g. ASR backend wrappers) that
        just need the post-processed string, not the full result dict.
        """
        result = self.transcribe(audio_path)
        return result["prediction"]
