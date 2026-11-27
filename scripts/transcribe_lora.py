#!/usr/bin/env python3
"""Transcribe audio with the trained Whisper LoRA adapter.
usage:

python scripts/transcribe_lora.py \
  --base-model models/openai/whisper-medium \
  --adapter outputs/models/whisper-medium-industrial-lora \
  --device cuda \
  --server --server-host 0.0.0.0 --server-port 8765


"""

from __future__ import annotations

import argparse
import inspect
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from industrial_asr.training.train_lora import _load_audio_array as load_audio_array
from industrial_asr.inference.term_corrector import IndustrialTermCorrector
from industrial_asr.asr_backend.confidence_proxy import proxy_confidence


# ═══════════════════════════════════════════════════════════════
# 工业术语后处理校正器
# ═══════════════════════════════════════════════════════════════


class TermCorrector(IndustrialTermCorrector):
    """加载工业术语知识库，对 Whisper 转录结果做规范化校正。

    将 Whisper 转录中可能被错误识别的工业术语别名（如 "阿柯波斯 trak"）
    替换为正确的 canonical form（如 "ACOPOStrak"）。
    """

    def __init__(self, terms: list[dict[str, Any]] | dict[str, list[str]] | None = None):
        if isinstance(terms, list):
            replacements = {
                str(term.get("canonical")): [str(alias) for alias in term.get("aliases", [])]
                for term in terms
                if term.get("canonical")
            }
        else:
            replacements = terms or {}
        super().__init__(replacements)

    @classmethod
    def load_jsonl(cls, path: str | Path) -> "TermCorrector":
        """从 JSONL 术语文件加载。每行格式：{"canonical": "...", "aliases": [...]}"""
        corrector = IndustrialTermCorrector.from_jsonl(path)
        instance = cls()
        instance._replacements = corrector._replacements
        return instance

    @classmethod
    def default(cls) -> "TermCorrector":
        """加载项目内置术语库（如存在）。"""
        corrector = IndustrialTermCorrector.default()
        instance = cls()
        instance._replacements = corrector._replacements
        return instance


@dataclass
class LoraWhisperTranscriber:
    model: Any
    processor: Any
    device: str
    language: str
    task: str
    term_corrector: IndustrialTermCorrector | None = None
    initial_prompt: str | None = None

    def transcribe_file_with_details(self, audio_path: str | Path) -> dict[str, str]:
        audio = load_audio_array(audio_path, sampling_rate=16000)
        return self.transcribe_array_with_details(audio)

    def transcribe_file(self, audio_path: str | Path) -> str:
        return self.transcribe_file_with_details(audio_path)["prediction"]

    def transcribe_array_with_details(self, audio: np.ndarray) -> dict[str, Any]:
        raw_prediction = self.transcribe_array(audio)
        prediction = self._post_process(raw_prediction)
        confidence, extras = proxy_confidence(prediction)
        return {
            "raw_prediction": raw_prediction,
            "prediction": prediction,
            "confidence": confidence,
            "logprob_mean": confidence,
            "extras": extras,
        }

    def transcribe_array(self, audio: np.ndarray) -> str:
        try:
            inputs = self.processor.feature_extractor(
                audio,
                sampling_rate=16000,
                return_tensors="pt",
                return_attention_mask=True,
            )
        except TypeError:
            inputs = self.processor.feature_extractor(
                audio,
                sampling_rate=16000,
                return_tensors="pt",
            )
        input_features = inputs.input_features.to(self.device)
        attention_mask = getattr(inputs, "attention_mask", None)
        if attention_mask is not None:
            attention_mask = attention_mask.to(self.device)
        prompt_ids = self._initial_prompt_ids()
        prompt_token_count = self._token_count(prompt_ids)
        # 短音频（<10s）用 beam search，长音频用 greedy 防超时
        audio_seconds = len(audio) / 16000
        if audio_seconds < 10.0:
            generate_kwargs = {
                "language": self.language.lower(),
                "task": self.task,
                "max_new_tokens": self._safe_max_new_tokens(
                    255,
                    prompt_token_count=prompt_token_count,
                ),
                "num_beams": 5,
                "no_repeat_ngram_size": 3,
                "early_stopping": True,
            }
        else:
            generate_kwargs = {
                "language": self.language.lower(),
                "task": self.task,
                "max_new_tokens": self._safe_max_new_tokens(
                    445,
                    prompt_token_count=prompt_token_count,
                ),
                "num_beams": 1,
                "no_repeat_ngram_size": 3,
            }
        accepted_generate_kwargs = dict(generate_kwargs)
        if attention_mask is not None:
            accepted_generate_kwargs["attention_mask"] = attention_mask
        if prompt_ids is not None:
            accepted_generate_kwargs["prompt_ids"] = prompt_ids
        if self._model_generate_accepts(accepted_generate_kwargs):
            generated_ids = self.model.generate(
                input_features=input_features,
                **accepted_generate_kwargs,
            )
        else:
            generated_ids = self.model.generate(
                input_features=input_features,
                forced_decoder_ids=self.processor.get_decoder_prompt_ids(
                    language=self.language,
                    task=self.task,
                ),
            )
        text = self.processor.tokenizer.batch_decode(
            generated_ids,
            skip_special_tokens=True,
        )[0]
        return str(text).strip()

    def _initial_prompt_ids(self) -> Any | None:
        if not self.initial_prompt:
            return None
        tokenizer = getattr(self.processor, "tokenizer", None)
        get_prompt_ids = getattr(tokenizer, "get_prompt_ids", None)
        if not callable(get_prompt_ids):
            return None
        try:
            prompt_ids = get_prompt_ids(self.initial_prompt, return_tensors="pt")
        except TypeError:
            prompt_ids = get_prompt_ids(self.initial_prompt)
        if hasattr(prompt_ids, "to"):
            prompt_ids = prompt_ids.to(self.device)
        return prompt_ids

    def _safe_max_new_tokens(
        self,
        requested_tokens: int,
        prompt_token_count: int = 0,
    ) -> int:
        max_target_positions = getattr(
            getattr(self.model, "config", None),
            "max_target_positions",
            None,
        )
        if not isinstance(max_target_positions, int) or max_target_positions <= 0:
            return requested_tokens
        decoder_prefix_tokens = 4
        get_prompt_ids = getattr(self.processor, "get_decoder_prompt_ids", None)
        if callable(get_prompt_ids):
            try:
                prompt_ids = get_prompt_ids(language=self.language, task=self.task)
                decoder_prefix_tokens = max(decoder_prefix_tokens, len(prompt_ids) + 1)
            except Exception:
                pass
        usable_tokens = max_target_positions - decoder_prefix_tokens - prompt_token_count
        return max(1, min(requested_tokens, usable_tokens))

    def _token_count(self, token_ids: Any | None) -> int:
        if token_ids is None:
            return 0
        numel = getattr(token_ids, "numel", None)
        if callable(numel):
            return int(numel())
        shape = getattr(token_ids, "shape", None)
        if shape:
            count = 1
            for dimension in shape:
                count *= int(dimension)
            return count
        try:
            first = token_ids[0]
            if isinstance(first, (list, tuple)):
                return len(first)
        except Exception:
            pass
        try:
            return len(token_ids)
        except TypeError:
            return 0

    def _model_generate_accepts(self, kwargs: dict[str, Any]) -> bool:
        try:
            signature = inspect.signature(self.model.generate)
        except (TypeError, ValueError):
            return True
        parameters = signature.parameters.values()
        if any(param.kind == inspect.Parameter.VAR_KEYWORD for param in parameters):
            return True
        return all(name in signature.parameters for name in kwargs)

    def _post_process(self, text: str) -> str:
        """后处理：数字转换 → 术语校正。"""
        text = convert_chinese_numerals(text)
        if self.term_corrector:
            text = self.term_corrector.correct(text)
        return text


# ═══════════════════════════════════════════════════════════════
# 中文数字 → 阿拉伯数字转换
# ═══════════════════════════════════════════════════════════════

_CN_NUM_MAP = {
    "零": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4,
    "五": 5, "六": 6, "七": 7, "八": 8, "九": 9,
    "十": 10, "百": 100, "千": 1000, "万": 10000, "亿": 100000000,
}
_CN_DIGITS = set("零一二两三四五六七八九")
_CN_UNITS = {"十": 10, "百": 100, "千": 1000, "万": 10000, "亿": 100000000}


def _parse_cn_number(segment: str) -> int | None:
    """将纯中文数字片段转换为整数，失败返回 None。"""
    if not segment or all(c not in _CN_DIGITS and c not in _CN_UNITS for c in segment):
        return None

    # 先处理"P 三"这种单位+数字组合 → P 3
    total = 0
    current = 0
    has_digit = False

    for ch in segment:
        if ch in _CN_DIGITS:
            current = _CN_NUM_MAP[ch]
            has_digit = True
        elif ch in _CN_UNITS:
            unit = _CN_UNITS[ch]
            if ch == "万" or ch == "亿":
                total = (total + current) * unit
                current = 0
                has_digit = True
            else:
                if current == 0:
                    current = 1  # "十" → 10
                current = current * unit
                total += current
                current = 0
                has_digit = True
        else:
            return None  # 非数字字符，不是纯数字段

    total += current
    return total if has_digit else None


def convert_chinese_numerals(text: str) -> str:
    """将中文文本中的中文数字转换为阿拉伯数字。

    "报警号四千零七" → "报警号4007"
    "三十二号小车" → "32号小车"
    """
    if not text:
        return text

    result = []
    i = 0
    while i < len(text):
        ch = text[i]
        if ch in _CN_DIGITS or ch in _CN_UNITS:
            # 找到数字片段的边界
            j = i
            while j < len(text) and (text[j] in _CN_DIGITS or text[j] in _CN_UNITS):
                j += 1
            segment = text[i:j]
            num = _parse_cn_number(segment)
            if num is not None:
                result.append(str(num))
            else:
                result.append(segment)
            i = j
        else:
            result.append(ch)
            i += 1

    return "".join(result)


def load_lora_transcriber(
    base_model: str | Path,
    adapter: str | Path,
    device: str,
    language: str = "Chinese",
    task: str = "transcribe",
    initial_prompt: str | None = None,
) -> LoraWhisperTranscriber:
    from peft import PeftModel
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    processor = WhisperProcessor.from_pretrained(
        str(base_model),
        language=language,
        task=task,
    )
    model = WhisperForConditionalGeneration.from_pretrained(str(base_model))
    model = PeftModel.from_pretrained(model, str(adapter))
    model.to(device)
    model.eval()
    corrector = IndustrialTermCorrector.default()
    return LoraWhisperTranscriber(
        model=model,
        processor=processor,
        device=device,
        language=language,
        task=task,
        term_corrector=corrector,
        initial_prompt=initial_prompt,
    )


def record_microphone_chunk(
    seconds: float,
    sampling_rate: int = 16000,
    device: int | str | None = None,
) -> np.ndarray:
    try:
        import sounddevice as sd

        frames = int(seconds * sampling_rate)
        audio = sd.rec(
            frames,
            samplerate=sampling_rate,
            channels=1,
            dtype="float32",
            device=device,
        )
        sd.wait()
    except Exception as exc:
        raise RuntimeError(
            "microphone is not available from this Python process. "
            "If you are connected to Ubuntu through VS Code Remote from Windows, "
            "run this script on Windows or provide audio files to the remote server."
        ) from exc

    return np.asarray(audio, dtype=np.float32).reshape(-1)


def run_microphone_loop(
    transcriber: LoraWhisperTranscriber,
    seconds: float,
    sampling_rate: int = 16000,
    device: int | str | None = None,
) -> None:
    print("Press Ctrl+C to stop.")
    while True:
        audio = record_microphone_chunk(
            seconds=seconds, sampling_rate=sampling_rate, device=device
        )
        text = transcriber.transcribe_array_with_details(audio)["prediction"]
        if text:
            print(text, flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Transcribe with Whisper LoRA adapter.")
    parser.add_argument("--base-model", default="models/openai/whisper-medium")
    parser.add_argument("--adapter", default="outputs/models/whisper-medium-industrial-lora")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--language", default="Chinese")
    parser.add_argument("--task", default="transcribe")
    parser.add_argument("--audio", help="Audio file to transcribe.")
    parser.add_argument("--microphone", action="store_true", help="Record from local microphone.")
    parser.add_argument("--server", action="store_true",
                        help="Start TCP server mode (Linux) — Windows client connects via remote_transcribe_client.py")
    parser.add_argument("--server-host", default="0.0.0.0", help="Server bind address")
    parser.add_argument("--server-port", type=int, default=8765, help="Server port")
    parser.add_argument("--chunk-seconds", type=float, default=5.0)
    parser.add_argument(
        "--input-device",
        default=None,
        help="sounddevice input device index or name, e.g. 2 or '英特尔'",
    )
    parser.add_argument(
        "--list-devices",
        action="store_true",
        help="List available sounddevice input devices and exit",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.list_devices:
        import sounddevice as sd

        devs = sd.query_devices()
        for i, dev in enumerate(devs):
            if dev["max_input_channels"] > 0:
                print(f"  [{i}] {dev['name']}")
        return

    transcriber = load_lora_transcriber(
        base_model=args.base_model,
        adapter=args.adapter,
        device=args.device,
        language=args.language,
        task=args.task,
    )

    if args.server:
        from scripts.remote_transcribe_server import run_server
        run_server(transcriber, host=args.server_host, port=args.server_port)
        return

    if args.audio:
        print(transcriber.transcribe_file(args.audio))
        return
    if args.microphone:
        mic_device = args.input_device
        if mic_device is not None:
            try:
                mic_device = int(mic_device)
            except ValueError:
                pass  # treat as device name substring
        run_microphone_loop(
            transcriber, seconds=args.chunk_seconds, device=mic_device
        )
        return
    raise SystemExit("Please pass --audio <file>, --microphone, or --server.")


if __name__ == "__main__":
    main()
