"""Tests for transcription quality improvements:
1. punctuation restoration  2. beam search coherence
3. VAD tunable latency  4. industrial term correction
"""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


# ── Test 1: industrial term post-processing ──────────────────────

_MOCK_TERMS = [
    {"canonical": "ACOPOStrak", "aliases": ["AcOPOstrak", "ACOPOS trak", "阿柯波斯 trak"]},
    {"canonical": "ACOPOS P3", "aliases": ["AcOPOs P3", "ACOPOS P 三"]},
    {"canonical": "ParID", "aliases": ["Par ID", "参数 ID", "Parld"]},
    {"canonical": "mcTCs", "aliases": ["MC_TC", "mcTCs 坐标系"]},
    {"canonical": "Automation Studio", "aliases": ["automation studio", "自动画 studio"]},
]


def test_term_corrector_normalizes_known_aliases():
    """Industrial term corrector should replace aliases with canonical form."""
    from scripts.transcribe_lora import TermCorrector

    corrector = TermCorrector(_MOCK_TERMS)
    result = corrector.correct("检查 AcOPOstrak 小车和 Par ID 381 的状态")
    assert "ACOPOStrak" in result, f"Expected ACOPOStrak, got: {result}"
    assert "ParID" in result, f"Expected ParID, got: {result}"
    assert "AcOPOstrak" not in result  # alias replaced


def test_term_corrector_preserves_normal_text():
    """Non-term text should pass through unchanged."""
    from scripts.transcribe_lora import TermCorrector

    corrector = TermCorrector(_MOCK_TERMS)
    result = corrector.correct("你好世界，今天天气很好")
    assert result == "你好世界，今天天气很好"


def test_term_corrector_loads_from_jsonl(tmp_path):
    """TermCorrector should load from a JSONL file."""
    from scripts.transcribe_lora import TermCorrector

    terms_file = tmp_path / "terms.jsonl"
    with open(terms_file, "w", encoding="utf-8") as f:
        for term in _MOCK_TERMS:
            f.write(json.dumps(term, ensure_ascii=False) + "\n")

    corrector = TermCorrector.load_jsonl(terms_file)
    result = corrector.correct("AcOPOstrak 故障排查")
    assert "ACOPOStrak" in result


# ── Test 2: generate() uses beam search ─────────────────────────


def test_transcriber_generate_uses_beam_search():
    """LoraWhisperTranscriber should use num_beams > 1 for coherence."""
    from unittest.mock import MagicMock
    from scripts.transcribe_lora import LoraWhisperTranscriber
    import numpy as np

    fake_model = MagicMock()
    fake_model.generate.return_value = [[50258, 100, 200, 50257]]
    fake_processor = MagicMock()
    fake_processor.feature_extractor.return_value.input_features = MagicMock()
    fake_processor.feature_extractor.return_value.input_features.to.return_value = MagicMock()
    fake_processor.tokenizer.batch_decode.return_value = ["测试转录"]

    transcriber = LoraWhisperTranscriber(
        model=fake_model, processor=fake_processor,
        device="cpu", language="Chinese", task="transcribe",
    )

    transcriber.transcribe_array(np.zeros(16000, dtype=np.float32))

    # Verify generate was called with beam search params
    call_kwargs = fake_model.generate.call_args.kwargs
    assert call_kwargs.get("num_beams", 1) >= 3, (
        f"Expected num_beams >= 3 for beam search, got {call_kwargs.get('num_beams')}"
    )
    assert "no_repeat_ngram_size" in call_kwargs


# ── Test 3: VAD latency is configurable ─────────────────────────


def test_vad_silence_threshold_is_configurable():
    """run_vad_loop should accept and use configurable silence_seconds."""
    from scripts.remote_transcribe_client import run_vad_loop
    import inspect

    sig = inspect.signature(run_vad_loop)
    params = list(sig.parameters.keys())
    assert "silence_seconds" in params, (
        f"silence_seconds parameter missing, got: {params}"
    )
    assert "energy_threshold" in params
    assert "max_utterance_seconds" in params


# ── Test 4: no_repeat_ngram_size prevents garbage ───────────────


def test_transcriber_has_garbage_prevention():
    """generate() should include no_repeat_ngram_size to prevent '噗噗噗' garbage."""
    from unittest.mock import MagicMock
    from scripts.transcribe_lora import LoraWhisperTranscriber
    import numpy as np

    fake_model = MagicMock()
    fake_model.generate.return_value = [[50258, 100, 50257]]
    fake_processor = MagicMock()
    fake_processor.feature_extractor.return_value.input_features = MagicMock()
    fake_processor.feature_extractor.return_value.input_features.to.return_value = MagicMock()
    fake_processor.tokenizer.batch_decode.return_value = ["短"]

    transcriber = LoraWhisperTranscriber(
        model=fake_model, processor=fake_processor,
        device="cpu", language="Chinese", task="transcribe",
    )

    transcriber.transcribe_array(np.zeros(16000, dtype=np.float32))
    call_kwargs = fake_model.generate.call_args.kwargs

    assert "max_new_tokens" in call_kwargs, "max_new_tokens not set — risk of runaway generation"
    assert call_kwargs["max_new_tokens"] <= 512, (
        f"max_new_tokens too high: {call_kwargs['max_new_tokens']}"
    )


def test_transcriber_caps_long_audio_tokens_to_whisper_target_limit():
    """Long audio generation should leave room for Whisper decoder start tokens."""
    from unittest.mock import MagicMock
    from scripts.transcribe_lora import LoraWhisperTranscriber
    import numpy as np

    fake_model = MagicMock()
    fake_model.config.max_target_positions = 448
    fake_model.generate.return_value = [[50258, 100, 50257]]
    fake_processor = MagicMock()
    fake_processor.feature_extractor.return_value.input_features = MagicMock()
    fake_processor.feature_extractor.return_value.input_features.to.return_value = MagicMock()
    fake_processor.feature_extractor.return_value.attention_mask = MagicMock()
    fake_processor.feature_extractor.return_value.attention_mask.to.return_value = MagicMock()
    fake_processor.tokenizer.batch_decode.return_value = ["长音频"]

    transcriber = LoraWhisperTranscriber(
        model=fake_model, processor=fake_processor,
        device="cpu", language="Chinese", task="transcribe",
    )

    transcriber.transcribe_array(np.zeros(11 * 16000, dtype=np.float32))

    call_kwargs = fake_model.generate.call_args.kwargs
    assert call_kwargs["max_new_tokens"] <= 444


def test_transcriber_passes_attention_mask_to_generate():
    """Whisper generate should receive attention_mask to avoid pad/eos ambiguity."""
    from unittest.mock import MagicMock
    from scripts.transcribe_lora import LoraWhisperTranscriber
    import numpy as np

    fake_model = MagicMock()
    fake_model.generate.return_value = [[50258, 100, 50257]]
    fake_processor = MagicMock()
    fake_processor.feature_extractor.return_value.input_features = MagicMock()
    fake_processor.feature_extractor.return_value.input_features.to.return_value = "features"
    fake_processor.feature_extractor.return_value.attention_mask = MagicMock()
    fake_processor.feature_extractor.return_value.attention_mask.to.return_value = "mask"
    fake_processor.tokenizer.batch_decode.return_value = ["短音频"]

    transcriber = LoraWhisperTranscriber(
        model=fake_model, processor=fake_processor,
        device="cpu", language="Chinese", task="transcribe",
    )

    transcriber.transcribe_array(np.zeros(16000, dtype=np.float32))

    assert fake_model.generate.call_args.kwargs["attention_mask"] == "mask"

# ── Test 5: Chinese numeral → Arabic conversion ──────────────────

def test_convert_simple_chinese_numbers():
    """一→1, 十→10, 一百二十三→123"""
    from scripts.transcribe_lora import convert_chinese_numerals

    assert convert_chinese_numerals("一") == "1"
    assert convert_chinese_numerals("十") == "10"
    assert convert_chinese_numerals("二十三") == "23"
    assert convert_chinese_numerals("一百二十三") == "123"


def test_convert_industrial_quantities():
    """工业场景常见数量表达"""
    from scripts.transcribe_lora import convert_chinese_numerals

    assert convert_chinese_numerals("报警号四千零七") == "报警号4007"
    assert convert_chinese_numerals("三十二号小车") == "32号小车"
    assert convert_chinese_numerals("温度四十度") == "温度40度"


def test_preserves_non_number_text():
    """不包含中文数字的文本保持不变"""
    from scripts.transcribe_lora import convert_chinese_numerals

    assert convert_chinese_numerals("ACOPOStrak 小车从 A 工位移动到 B 工位") == \
           "ACOPOStrak 小车从 A 工位移动到 B 工位"


def test_convert_mixed_industrial_text():
    """中文数字 + 英文工业术语混合"""
    from scripts.transcribe_lora import convert_chinese_numerals

    assert convert_chinese_numerals("ParID 三百八十一超出范围") == "ParID 381超出范围"
    assert convert_chinese_numerals("ACOPOS P 三报警四千零七") == "ACOPOS P 3报警4007"


def test_microphone_loop_prints_postprocessed_text(monkeypatch, capsys):
    """Microphone loop should print numeral and term-corrected text."""
    import numpy as np
    from industrial_asr.inference.term_corrector import IndustrialTermCorrector
    from scripts import transcribe_lora
    from scripts.transcribe_lora import LoraWhisperTranscriber

    class FakeTranscriber(LoraWhisperTranscriber):
        calls = 0

        def transcribe_array(self, audio: np.ndarray) -> str:
            self.calls += 1
            if self.calls > 1:
                raise KeyboardInterrupt
            return "功料学 一"

    transcriber = FakeTranscriber(
        model=None,
        processor=None,
        device="cpu",
        language="Chinese",
        task="transcribe",
        term_corrector=IndustrialTermCorrector({"供料靴": ["功料学"]}),
    )
    monkeypatch.setattr(
        transcribe_lora,
        "record_microphone_chunk",
        lambda seconds, sampling_rate, device=None: np.zeros(16000, dtype=np.float32),
    )

    with pytest.raises(KeyboardInterrupt):
        transcribe_lora.run_microphone_loop(transcriber, seconds=1.0)

    captured = capsys.readouterr()
    assert "供料靴 1" in captured.out
    assert "功料学 一" not in captured.out
