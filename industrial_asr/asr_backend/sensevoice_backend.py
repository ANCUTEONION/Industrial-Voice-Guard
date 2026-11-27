"""SenseVoice-Small backend wrapping FunASR AutoModel."""

from __future__ import annotations

import math
import re
import threading
import time
from pathlib import Path
from typing import Any, List

from industrial_asr.asr_backend.base import ASRBackend, ASRResult
from industrial_asr.asr_backend.confidence_proxy import proxy_confidence


_SENSEVOICE_TAG_RE = re.compile(r"<\|[^|]+?\|>")
_SENSEVOICE_LANGUAGE_TAG_RE = re.compile(r"<\|(zh|en|yue|ja|ko|nospeech)\|>", re.IGNORECASE)


def _strip_tags(text: str) -> str:
    """Remove SenseVoice special tags like <|zh|>, <|NEUTRAL|>, <|Speech|>."""
    return _SENSEVOICE_TAG_RE.sub("", text).strip()


def _detected_language(raw_text: str, requested_language: str) -> str:
    """Return SenseVoice's LID tag when the request used ``auto``.

    The public SenseVoice result contains a language special token such as
    ``<|zh|>``.  Keeping it separately is important when switching from a
    forced language to automatic LID; returning the literal string ``auto``
    would hide what the model actually detected from the downstream router.
    """
    requested = str(requested_language or "auto").strip().lower()
    match = _SENSEVOICE_LANGUAGE_TAG_RE.search(str(raw_text or ""))
    if requested == "auto" and match:
        return match.group(1).lower()
    return requested_language




def _ctc_token_confidence(model_wrapper: Any, raw_text: str, captured_logits: Any) -> dict[str, Any] | None:
    """Derive token and sentence confidence from SenseVoice CTC posteriors."""
    try:
        import torch
        from funasr.models.sense_voice.utils.ctc_alignment import ctc_forced_align

        tokenizer = (getattr(model_wrapper, "kwargs", {}) or {}).get("tokenizer")
        sense_model = getattr(model_wrapper, "model", None)
        if tokenizer is None or sense_model is None or captured_logits is None:
            return None
        if getattr(captured_logits, "ndim", 0) != 3:
            return None
        all_tokens = list(tokenizer.text2tokens(raw_text))
        if len(all_tokens) >= 4 and all(token.startswith("<|") for token in all_tokens[:4]):
            surface_tokens = all_tokens[4:]
        else:
            surface_tokens = all_tokens
        if not surface_tokens:
            return None
        token_groups = tokenizer.tokens2ids(surface_tokens)
        target_ids: list[int] = []
        expanded_tokens: list[str] = []
        for surface_token, group in zip(surface_tokens, token_groups):
            ids = list(group) if group else [124]
            target_ids.extend(int(token_id) for token_id in ids)
            expanded_tokens.extend([surface_token] * len(ids))
        if not target_ids:
            return None
        blank_id = int(getattr(sense_model, "blank_id", 0))
        logits = captured_logits[0].float()
        if logits.shape[0] <= 4:
            return None
        log_probs = torch.log_softmax(logits[4:], dim=-1)
        target = torch.tensor(target_ids, dtype=torch.long, device=log_probs.device).unsqueeze(0)
        input_lengths = torch.tensor([log_probs.shape[0]], dtype=torch.long, device=log_probs.device)
        target_lengths = torch.tensor([len(target_ids)], dtype=torch.long, device=log_probs.device)
        alignment = ctc_forced_align(
            log_probs.unsqueeze(0), target, input_lengths, target_lengths,
            blank=blank_id, ignore_id=int(getattr(sense_model, "ignore_id", -1)),
        )[0]
        token_scores: list[float] = []
        token_records: list[dict[str, Any]] = []
        frame_start = 0
        alignment_cpu = alignment.detach().cpu().tolist()
        for token_id, token_text in zip(target_ids, expanded_tokens):
            frame_indexes: list[int] = []
            while frame_start < len(alignment_cpu):
                value = int(alignment_cpu[frame_start])
                if value == blank_id:
                    frame_start += 1
                    continue
                if value == int(token_id):
                    frame_indexes.append(frame_start)
                    frame_start += 1
                    continue
                break
            if not frame_indexes:
                continue
            score = float(log_probs[frame_indexes, int(token_id)].exp().mean().detach().cpu())
            score = max(0.0, min(1.0, score))
            token_scores.append(score)
            token_records.append({"token": token_text, "token_id": int(token_id), "confidence": score})
        if not token_scores:
            return None
        sentence_confidence = math.exp(sum(math.log(max(score, 1e-8)) for score in token_scores) / len(token_scores))
        return {
            "confidence_source": "ctc_token_posterior",
            "sentence_confidence": float(sentence_confidence),
            "token_confidences": token_records,
            "aligned_token_count": len(token_scores),
            "token_count": len(target_ids),
        }
    except Exception as exc:
        return {"confidence_source": "proxy_text", "ctc_confidence_error": str(exc)}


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


try:
    from funasr import AutoModel  # type: ignore

    _FUNASR_AVAILABLE = True
except ImportError:  # pragma: no cover - funasr is optional at import time
    AutoModel = None  # type: ignore
    _FUNASR_AVAILABLE = False


def _load_funasr(
    model_id: str = "iic/SenseVoiceSmall",
    device: str = "cpu",
    checkpoint: str | None = None,
    batch_size: int = 1,
    ncpu: int = 1,
    disable_pbar: bool = True,
):
    """Lazy import + instantiate a SenseVoice AutoModel.

    Returns a ready-to-use model instance whose ``.generate`` method mirrors
    FunASR's API. Exposed as a module-level helper so tests can patch it.
    """
    global AutoModel  # noqa: PLW0603
    # The Windows torchaudio/Kaldi frontend is sensitive to repeated OpenMP
    # thread-pool reconfiguration.  Pin the frontend to one CPU worker once,
    # before constructing AutoModel, instead of letting FunASR change it on
    # every generate() call.  This does not change the CUDA model device.
    try:
        import torch

        torch.set_num_threads(max(1, int(ncpu)))
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            # PyTorch only permits this before parallel work starts.
            pass
    except Exception:
        pass

    # FunASR uses a runtime registry populated by import side effects.  Import
    # only the three components required by the local SenseVoice config.  This
    # also gives PyInstaller deterministic imports instead of collecting every
    # FunASR/ModelScope training and vision module.
    from funasr.frontends import wav_frontend as _wav_frontend  # noqa: F401
    from funasr.models.sense_voice import model as _sense_voice_model  # noqa: F401
    from funasr.tokenizer import sentencepiece_tokenizer as _sp_tokenizer  # noqa: F401

    if AutoModel is None:  # pragma: no cover - lazy fallback
        from funasr import AutoModel as _AutoModel

        AutoModel = _AutoModel  # type: ignore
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


class SenseVoiceBackend:
    """Wrap a SenseVoice-Small model from ModelScope / HuggingFace."""

    name = "sensevoice-small"

    def __init__(
        self,
        model: str = "iic/SenseVoiceSmall",
        device: str = "cuda:0",
        use_itn: bool = True,
        language: str = "auto",
        checkpoint: str | None = None,
        batch_size: int = 1,
        ncpu: int = 1,
        hotwords: str | list[str] | None = None,
        ctc_confidence: bool = False,
        ctc_max_elements: int = 8_000_000,
    ):
        self._model_id = model
        self._device = device
        self._use_itn = use_itn
        self._language = language
        self._checkpoint = checkpoint
        self._batch_size = batch_size
        self._ncpu = ncpu
        self._hotwords = _normalize_hotwords(hotwords)
        self._ctc_confidence = bool(ctc_confidence)
        self._ctc_max_elements = max(int(ctc_max_elements), 0)
        self._model = None  # lazy
        self._inference_lock = threading.Lock()
        self._runtime_reset_patched = False

    def _ensure_loaded(self):
        if self._model is None:
            self._model = _load_funasr(
                model_id=self._model_id,
                device=self._device,
                checkpoint=self._resolve_checkpoint(),
                batch_size=self._batch_size,
                ncpu=self._ncpu,
            )
            self._patch_fun_asr_runtime_reset(self._model)
        return self._model

    def _patch_fun_asr_runtime_reset(self, model: Any) -> None:
        """Prevent FunASR 1.3.x from rebuilding thread/config state per utterance.

        AutoModel.generate() calls _reset_runtime_configs() twice per request.
        In FunASR 1.3.29 that routine deep-copies several model dictionaries and
        calls torch.set_num_threads() on every request.  On Windows, repeated
        reconfiguration has been observed to corrupt the native heap; the
        faulthandler stack then points at either _reset_runtime_configs or the
        next torchaudio.fbank call.  This backend uses one fixed, non-streaming
        configuration, so resetting mutable runtime options is unnecessary.
        """
        reset = getattr(model, "_reset_runtime_configs", None)
        if not callable(reset):
            return

        def stable_runtime_reset() -> None:
            return None

        try:
            model._reset_runtime_configs = stable_runtime_reset
            self._runtime_reset_patched = True
            print("[ASR] FunASR runtime reset disabled; fixed single-thread frontend", flush=True)
        except Exception:
            # If a future FunASR wrapper disallows assignment, retain the
            # upstream behavior rather than failing model initialization.
            self._runtime_reset_patched = False

    def warmup(self) -> None:
        """Load model weights before enabling interactive recognition."""
        self._ensure_loaded()

    def transcribe(self, audio_path: str) -> ASRResult:
        with self._inference_lock:
            return self._transcribe_input(audio_path)

    def transcribe_array(self, audio: Any) -> ASRResult:
        prepared = self._prepare_audio_array(audio)
        with self._inference_lock:
            return self._transcribe_input(prepared)

    def transcribe_array_with_language(self, audio: Any, language: str) -> ASRResult:
        """Run the same loaded model with a per-request language hint.

        This is used for English-command fallback when the deployment default
        remains ``zh``. It does not create a second model or change the global
        configuration.
        """
        prepared = self._prepare_audio_array(audio)
        with self._inference_lock:
            return self._transcribe_input(prepared, language=language)

    @staticmethod
    def _prepare_audio_array(audio: Any) -> Any:
        """Normalize live microphone PCM before entering native FBank code."""
        import numpy as np

        array = np.asarray(audio, dtype=np.float32).reshape(-1)
        if array.size < 1:
            raise ValueError("ASR 音频为空")
        if not np.isfinite(array).all():
            raise ValueError("ASR 音频包含 NaN 或 Inf")
        # sounddevice float32 input should already be in [-1, 1]. Clipping here
        # prevents malformed device samples from reaching native FBank kernels.
        peak = float(np.max(np.abs(array)))
        rms = float(np.sqrt(np.mean(np.square(array))))
        print(f"[ASR] audio samples={array.size} duration={array.size / 16000.0:.2f}s peak={peak:.5f} rms={rms:.5f}", flush=True)
        return np.ascontiguousarray(np.clip(array, -1.0, 1.0), dtype=np.float32)

    def _transcribe_input(self, audio_input: Any, language: str | None = None) -> ASRResult:
        model = self._ensure_loaded()
        start = time.time()
        requested_language = language or self._language
        generate_kwargs: dict[str, Any] = {
            "input": audio_input,
            "use_itn": self._use_itn,
            "language": requested_language,
        }
        if self._hotwords:
            generate_kwargs["hotwords"] = self._hotwords
        captured_logits = []
        hook = None
        if self._ctc_confidence:
            try:
                ctc_layer = model.model.ctc.ctc_lo

                def capture_ctc_logits(_module, _inputs, output):
                    # A full CTC posterior can be enormous on SenseVoice
                    # (time x vocabulary). Copy it only when bounded; otherwise
                    # use the safe text/audio proxy instead of exhausting RAM
                    # or stalling the Windows CUDA worker.
                    elements = int(output.numel())
                    if self._ctc_max_elements and elements > self._ctc_max_elements:
                        print(
                            "[ASR] CTC confidence skipped: logits=%d elements > limit=%d"
                            % (elements, self._ctc_max_elements),
                            flush=True,
                        )
                        return
                    captured_logits.append(output.detach().float().cpu().clone())

                hook = ctc_layer.register_forward_hook(capture_ctc_logits)
            except Exception:
                hook = None
        try:
            # WARNING: do not wrap this call in torch.inference_mode().
            # With a running PySide6/Qt event loop in the same process,
            # entering CUDA inference mode on the ASR worker thread has been
            # observed to deadlock inside the first host-to-device copy
            # (speech.to(device) in funasr's sense_voice inference) while
            # holding the GIL, freezing the whole Qt UI (spinning cursor, no
            # crash).  FunASR already runs model.inference() under
            # torch.no_grad(), so gradients are disabled either way.
            print("[ASR] generate start", flush=True)
            res = model.generate(**generate_kwargs)
            print("[ASR] generate done", flush=True)
        finally:
            if hook is not None:
                hook.remove()
        elapsed_ms = (time.time() - start) * 1000

        if not res:
            raise RuntimeError("SenseVoice returned empty result")

        raw_text = res[0].get("text", "")
        clean_text = _strip_tags(raw_text)
        detected_language = _detected_language(raw_text, requested_language)

        # ITN 模式下 SenseVoice 输出自带标点
        has_punct = bool(re.search(r"[，。！？、；：,.!?;:]", clean_text))

        confidence, extras = proxy_confidence(clean_text)
        extras["requested_language"] = requested_language
        if str(requested_language).lower() == "auto":
            extras["detected_language"] = detected_language
        if captured_logits:
            print("[ASR] CTC alignment start", flush=True)
            ctc_details = _ctc_token_confidence(model, raw_text, captured_logits[-1])
            print("[ASR] CTC alignment done", flush=True)
            if ctc_details is not None:
                extras.update(ctc_details)
                if ctc_details.get("confidence_source") == "ctc_token_posterior":
                    confidence = float(ctc_details["sentence_confidence"])
        return ASRResult(
            text=clean_text,
            has_punctuation=has_punct,
            language=detected_language,
            logprob_mean=confidence,  # SenseVoice 不返回 logprob,用文本侧替代置信度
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
