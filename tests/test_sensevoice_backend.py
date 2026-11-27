"""SenseVoice backend wraps FunASR AutoModel for SenseVoice-Small."""

from unittest.mock import MagicMock, patch

import pytest

from industrial_asr.asr_backend.sensevoice_backend import SenseVoiceBackend


def test_sensevoice_backend_name():
    backend = SenseVoiceBackend(model="iic/SenseVoiceSmall")
    assert backend.name == "sensevoice-small"


def test_sensevoice_transcribe_extracts_text_and_punctuation(tmp_path):
    audio = tmp_path / "test.wav"
    audio.write_bytes(b"RIFF\x00\x00\x00\x00WAVE")

    fake_res = [{"text": "<|zh|><|NEUTRAL|><|Speech|><|withitn|>你好，小贝。", "key": "x"}]

    with patch("industrial_asr.asr_backend.sensevoice_backend._load_funasr") as load:
        load.return_value = MagicMock(generate=MagicMock(return_value=fake_res))
        backend = SenseVoiceBackend(model="iic/SenseVoiceSmall", use_itn=True)
        result = backend.transcribe(str(audio))

    assert "你好" in result.text
    assert result.has_punctuation is True
    assert result.language == "zh"
    assert result.backend_name == "sensevoice-small"


def test_sensevoice_backend_passes_checkpoint_and_transcribes_array(tmp_path):
    checkpoint = tmp_path / "model.pt.best"
    checkpoint.write_bytes(b"checkpoint")

    fake_res = [{"text": "<|zh|><|NEUTRAL|><|Speech|><|withitn|>范围。"}]

    with patch("industrial_asr.asr_backend.sensevoice_backend._load_funasr") as load:
        load.return_value = MagicMock(generate=MagicMock(return_value=fake_res))
        backend = SenseVoiceBackend(
            model="outputs/models/funasr/sensevoice-industrial-finetune",
            checkpoint=str(checkpoint),
            device="cuda:0",
            use_itn=True,
            language="zh",
        )
        result = backend.transcribe_array([0.0, 0.1, -0.1])

    load.assert_called_once()
    assert load.call_args.kwargs["checkpoint"] == str(checkpoint)
    assert load.call_args.kwargs["device"] == "cuda:0"
    assert result.text == "范围。"
    assert result.has_punctuation is True


def test_sensevoice_backend_passes_hotwords_to_generate(tmp_path):
    audio = tmp_path / "test.wav"
    audio.write_bytes(b"RIFF\x00\x00\x00\x00WAVE")
    fake_model = MagicMock(
        generate=MagicMock(return_value=[{"text": "<|zh|><|Speech|>ACOPOSD1驱动器"}])
    )

    with patch("industrial_asr.asr_backend.sensevoice_backend._load_funasr") as load:
        load.return_value = fake_model
        backend = SenseVoiceBackend(
            model="iic/SenseVoiceSmall",
            hotwords=["ACOPOS D1", "ACOPOSD1", "mcTCs坐标系"],
        )
        result = backend.transcribe(str(audio))

    assert result.text == "ACOPOSD1驱动器"
    assert fake_model.generate.call_args.kwargs["hotwords"] == [
        "ACOPOS D1",
        "ACOPOSD1",
        "mcTCs坐标系",
    ]


def test_sensevoice_backend_rejects_missing_checkpoint(tmp_path):
    backend = SenseVoiceBackend(
        model="outputs/models/funasr/sensevoice-industrial-finetune",
        checkpoint=str(tmp_path / "missing.pt"),
    )

    with pytest.raises(FileNotFoundError, match="missing.pt"):
        backend.transcribe_array([0.0])


def test_sensevoice_handles_missing_funasr_gracefully(tmp_path):
    audio = tmp_path / "test.wav"
    audio.write_bytes(b"RIFF\x00\x00\x00\x00WAVE")

    with patch(
        "industrial_asr.asr_backend.sensevoice_backend._load_funasr",
        side_effect=ImportError("funasr not installed"),
    ):
        backend = SenseVoiceBackend(model="iic/SenseVoiceSmall")
        with pytest.raises(ImportError, match="funasr"):
            backend.transcribe(str(audio))
