"""WhisperBackend wraps existing faster-whisper / stage2 LoRA inference."""

from unittest.mock import MagicMock, patch

from industrial_asr.asr_backend.base import ASRResult
from industrial_asr.asr_backend.whisper_backend import WhisperBackend


def test_whisper_backend_name():
    backend = WhisperBackend(model_path="dummy", compute_type="float16")
    assert backend.name == "whisper-medium-stage2-lora"


def test_whisper_transcribe_returns_asr_result(tmp_path):
    audio = tmp_path / "test.wav"
    audio.write_bytes(b"RIFF\x00\x00\x00\x00WAVE")

    fake_transcriber = MagicMock()
    # CT2 路径:transcribe 返回含 prediction + confidence 的 dict
    fake_transcriber.transcribe.return_value = {
        "prediction": "你好",
        "confidence": 0.9,
    }

    with patch(
        "industrial_asr.asr_backend.whisper_backend.FasterWhisperTranscriber"
    ) as FakeT:
        FakeT.return_value = fake_transcriber
        backend = WhisperBackend(
            model_path="models/whisper-medium", compute_type="float16"
        )
        result = backend.transcribe(str(audio))

    assert isinstance(result, ASRResult)
    assert result.text == "你好"
    assert result.has_punctuation is False
    assert result.language == "zh"
    assert result.backend_name == "whisper-medium-stage2-lora"
    assert result.logprob_mean == 0.9  # 置信度透传
    # The text returned by the wrapper was delegated to FasterWhisperTranscriber
    fake_transcriber.transcribe.assert_called_once_with(str(audio))


def test_whisper_batch_uses_transcribe_loop(tmp_path):
    backend = WhisperBackend(model_path="x", compute_type="float16")
    backend.transcribe = MagicMock(return_value=ASRResult(text="t", has_punctuation=False))

    results = backend.transcribe_batch([str(tmp_path / f"a{i}.wav") for i in range(3)])

    assert len(results) == 3
    assert backend.transcribe.call_count == 3


def test_whisper_uses_faster_whisper_transcriber(tmp_path):
    """WhisperBackend must wrap FasterWhisperTranscriber (spec §1.7)."""
    audio = tmp_path / "test.wav"
    audio.write_bytes(b"RIFF\x00\x00\x00\x00WAVE")

    fake_transcriber = MagicMock()
    fake_transcriber.transcribe.return_value = {
        "prediction": "normalized text",
        "confidence": 0.85,
    }

    with patch(
        "industrial_asr.asr_backend.whisper_backend.FasterWhisperTranscriber"
    ) as FakeT:
        FakeT.return_value = fake_transcriber
        backend = WhisperBackend(
            model_path="models/whisper-medium", compute_type="float16"
        )
        result = backend.transcribe(str(audio))

    assert result.text == "normalized text"
    assert FakeT.called


def test_whisper_backend_uses_lora_adapter_when_configured(tmp_path):
    audio = tmp_path / "test.wav"
    audio.write_bytes(b"RIFF\x00\x00\x00\x00WAVE")

    fake_transcriber = MagicMock()
    fake_transcriber.transcribe_file_with_details.return_value = {
        "raw_prediction": "范位",
        "prediction": "范围",
    }

    with patch(
        "industrial_asr.asr_backend.whisper_backend.load_lora_transcriber"
    ) as fake_load_lora:
        fake_load_lora.return_value = fake_transcriber
        backend = WhisperBackend(
            model_path="models/openai/whisper-medium",
            adapter_path="outputs/models/whisper-medium-funasr-lora",
            device="cuda",
            language="Chinese",
            task="transcribe",
            initial_prompt="工业提示词",
        )
        result = backend.transcribe(str(audio))

    fake_load_lora.assert_called_once_with(
        base_model="models/openai/whisper-medium",
        adapter="outputs/models/whisper-medium-funasr-lora",
        device="cuda",
        language="Chinese",
        task="transcribe",
        initial_prompt="工业提示词",
    )
    fake_transcriber.transcribe_file_with_details.assert_called_once_with(str(audio))
    assert result.text == "范围"
    assert result.backend_name == "whisper-medium-lora"
