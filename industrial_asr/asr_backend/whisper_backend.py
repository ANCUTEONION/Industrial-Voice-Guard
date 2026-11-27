"""Whisper backend wrapping faster-whisper + stage2 LoRA."""

from __future__ import annotations

import time
from typing import Any, List, Optional

from industrial_asr.asr_backend.base import ASRBackend, ASRResult
from industrial_asr.inference.transcribe_faster import FasterWhisperTranscriber


def load_lora_transcriber(**kwargs: Any) -> Any:
    """Lazy bridge to the HuggingFace Whisper LoRA transcriber."""
    from scripts.transcribe_lora import load_lora_transcriber as _load_lora_transcriber

    return _load_lora_transcriber(**kwargs)


class WhisperBackend:
    """Wrap a faster-whisper CTranslate2 model as an ASRBackend.

    Spec §1.7: reuses FasterWhisperTranscriber so the alias / term
    normalization applied by that wrapper is preserved when Whisper
    enters the four-stage pipeline.
    """

    name = "whisper-medium-stage2-lora"

    def __init__(
        self,
        model_path: str,
        compute_type: str = "float16",
        device: str = "cuda",
        beam_size: int = 5,
        vad_filter: bool = True,
        initial_prompt: Optional[str] = None,
        terms_path: str = "data/terms/industrial_terms.jsonl",
        adapter_path: str | None = None,
        language: str = "Chinese",
        task: str = "transcribe",
    ):
        self._model_path = model_path
        self._compute_type = compute_type
        self._device = device
        self._beam_size = beam_size
        self._vad_filter = vad_filter
        self._initial_prompt = initial_prompt
        self._terms_path = terms_path
        self._adapter_path = adapter_path
        self._language = language
        self._task = task
        if adapter_path:
            self.name = "whisper-medium-lora"
        self._transcriber = None  # lazy

    def _ensure_loaded(self):
        if self._transcriber is None:
            if self._adapter_path:
                self._transcriber = load_lora_transcriber(
                    base_model=self._model_path,
                    adapter=self._adapter_path,
                    device=self._device,
                    language=self._language,
                    task=self._task,
                    initial_prompt=self._initial_prompt,
                )
            else:
                self._transcriber = FasterWhisperTranscriber(
                    model_path=self._model_path,
                    device=self._device,
                    compute_type=self._compute_type,
                    language="zh",
                    terms_path=self._terms_path,
                    beam_size=self._beam_size,
                    initial_prompt=self._initial_prompt or "",
                )
        return self._transcriber

    def transcribe(self, audio_path: str) -> ASRResult:
        transcriber = self._ensure_loaded()
        start = time.time()
        if self._adapter_path:
            details = transcriber.transcribe_file_with_details(audio_path)
            text = str(details.get("prediction") or details.get("raw_prediction") or "")
            # LoRA 置信度由 output_scores 提供(见 transcribe_lora.py);暂为 0.0,任务 1.2 补
            confidence = float(details.get("confidence") or 0.0)
        else:
            # CT2 路径:FasterWhisperTranscriber.transcribe 返回带 confidence 的 dict
            result = transcriber.transcribe(audio_path)
            text = result["prediction"]
            confidence = float(result.get("confidence") or 0.0)
        elapsed_ms = (time.time() - start) * 1000

        return ASRResult(
            text=text,
            has_punctuation=False,  # Whisper 中文经常缺标点
            language="zh",
            logprob_mean=confidence,
            inference_ms=elapsed_ms,
            backend_name=self.name,
            extras={"confidence_source": "output_scores" if self._adapter_path else "avg_logprob"},
        )

    def transcribe_batch(self, audio_paths: List[str]) -> List[ASRResult]:
        return [self.transcribe(p) for p in audio_paths]
