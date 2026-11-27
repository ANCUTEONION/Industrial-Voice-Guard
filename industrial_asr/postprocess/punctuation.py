"""Punctuation restoration using FunASR ct-punc."""

from __future__ import annotations

import re
import time
from typing import List

_PUNCT_RE = re.compile(r"[，。！？、；：,.!?;:]")


def _load_funasr(
    model: str = "ct-punc",
    device: str = "cpu",
    disable_update: bool = True,
):
    from funasr import AutoModel  # type: ignore

    return AutoModel(
        model=model,
        device=device,
        disable_update=disable_update,
    )


class PunctuationRestorer:
    """Restore punctuation on text that lacks it (e.g. Whisper/Paraformer output)."""

    def __init__(self, model: str = "ct-punc", device: str = "cpu"):
        self._model_id = model
        self._device = device
        self._model = None  # lazy
        self.last_inference_ms = 0.0

    @property
    def name(self) -> str:
        return self._model_id

    def _ensure_loaded(self):
        if self._model is None:
            self._model = _load_funasr(
                model=self._model_id,
                device=self._device,
                disable_update=True,
            )
        return self._model

    def _looks_punctuated(self, text: str) -> bool:
        return bool(_PUNCT_RE.search(text))

    def restore(self, text: str) -> str:
        """Add punctuation; return original text if already punctuated or model unavailable."""
        if not text or self._looks_punctuated(text):
            return text

        try:
            model = self._ensure_loaded()
        except ImportError:
            return text  # graceful fallback

        start = time.time()
        try:
            res = model.generate(input=text)
        except Exception:
            return text
        self.last_inference_ms = (time.time() - start) * 1000

        if not res:
            return text
        return res[0].get("text", text).strip()

    def restore_batch(self, texts: List[str]) -> List[str]:
        return [self.restore(t) for t in texts]
