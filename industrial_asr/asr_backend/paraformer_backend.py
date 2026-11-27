"""Paraformer-Large backend wrapping FunASR AutoModel."""

from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Any, List

from industrial_asr.asr_backend.base import ASRBackend, ASRResult
from industrial_asr.asr_backend.confidence_proxy import proxy_confidence


def _normalize_hotwords(hotwords: str | list[str] | None) -> str | list[str] | None:
    if hotwords is None:
        return None
    if isinstance(hotwords, list):
        return [str(word).strip() for word in hotwords if str(word).strip()]
    text = str(hotwords).strip()
    if not text:
        return None
    if "," in text:
        return [word.strip() for word in text.split(",") if word.strip()]
    return text


def _load_funasr(
    model_id: str = "paraformer-large",
    device: str = "cuda:0",
    checkpoint: str | None = None,
    batch_size: int = 1,
    ncpu: int = 4,
    disable_pbar: bool = True,
):
    """Lazy import + instantiate a Paraformer AutoModel.

    Returns a ready-to-use model instance whose ``.generate`` method mirrors
    FunASR's API. Exposed as a module-level helper so tests can patch it.
    """
    from funasr import AutoModel  # type: ignore

    kwargs: dict[str, Any] = {
        "model": model_id,
        "device": device,
        "disable_update": True,
        "disable_pbar": disable_pbar,
        "batch_size": batch_size,
        "ncpu": ncpu,
    }
    if checkpoint:
        kwargs["init_param"] = checkpoint
    return AutoModel(**kwargs)


class ParaformerBackend:
    """Wrap a Paraformer-Large ASR model from ModelScope."""

    name = "paraformer-large"

    def __init__(
        self,
        model: str = "paraformer-large",
        device: str = "cuda:0",
        checkpoint: str | None = None,
        batch_size: int = 1,
        ncpu: int = 4,
        hotwords: str | list[str] | None = None,
    ):
        self._model_id = model
        self._device = device
        self._checkpoint = checkpoint
        self._batch_size = batch_size
        self._ncpu = ncpu
        self._hotwords = _normalize_hotwords(hotwords)
        self._model = None  # lazy

    def _ensure_loaded(self):
        if self._model is None:
            self._model = _load_funasr(
                model_id=self._model_id,
                device=self._device,
                checkpoint=self._resolve_checkpoint(),
                batch_size=self._batch_size,
                ncpu=self._ncpu,
            )
        return self._model

    def transcribe(self, audio_path: str) -> ASRResult:
        return self._transcribe_input(audio_path)

    def transcribe_array(self, audio: Any) -> ASRResult:
        return self._transcribe_input(audio)

    def _transcribe_input(self, audio_input: Any) -> ASRResult:
        model = self._ensure_loaded()
        start = time.time()
        generate_kwargs: dict[str, Any] = {"input": audio_input}
        if self._hotwords:
            generate_kwargs["hotwords"] = self._hotwords
        res = model.generate(**generate_kwargs)
        elapsed_ms = (time.time() - start) * 1000

        if not res:
            raise RuntimeError("Paraformer returned empty result")

        text = res[0].get("text", "").strip()
        # Paraformer sometimes emits inter-character spaces ("你 好 小 贝")
        # that inflate CER. Collapse single spaces between non-space chars.
        text = re.sub(r"(?<=\S) (?=\S)", "", text)
        has_punct = bool(re.search(r"[，。！？、；：,.!?;:]", text))

        confidence, extras = proxy_confidence(text)
        return ASRResult(
            text=text,
            has_punctuation=has_punct,
            language="zh",
            logprob_mean=confidence,  # Paraformer 不返回 logprob,用文本侧替代置信度
            inference_ms=elapsed_ms,
            backend_name=self.name,
            extras=extras,
        )

    def transcribe_batch(self, audio_paths: List[str]) -> List[ASRResult]:
        return [self.transcribe(p) for p in audio_paths]

    def _resolve_checkpoint(self) -> str | None:
        if not self._checkpoint:
            return None
        checkpoint_path = Path(self._checkpoint)
        if not checkpoint_path.is_absolute():
            model_path = Path(self._model_id)
            if model_path.is_dir():
                checkpoint_path = model_path / checkpoint_path
        if not checkpoint_path.exists():
            raise FileNotFoundError(checkpoint_path)
        return str(checkpoint_path)
