"""Paraformer backend wraps FunASR AutoModel for Paraformer-Large."""

from unittest.mock import MagicMock, patch

from industrial_asr.asr_backend.paraformer_backend import ParaformerBackend


def test_paraformer_backend_name():
    backend = ParaformerBackend(model="paraformer-large")
    assert backend.name == "paraformer-large"


def test_paraformer_transcribe_has_no_punctuation(tmp_path):
    audio = tmp_path / "test.wav"
    audio.write_bytes(b"RIFF\x00\x00\x00\x00WAVE")

    fake_res = [{"text": "你好小贝现在进风量实际值是多少"}]

    with patch("industrial_asr.asr_backend.paraformer_backend._load_funasr") as load:
        load.return_value = MagicMock(generate=MagicMock(return_value=fake_res))
        backend = ParaformerBackend(model="paraformer-large")
        result = backend.transcribe(str(audio))

    assert result.text == "你好小贝现在进风量实际值是多少"
    assert result.has_punctuation is False  # Paraformer 不带标点
    assert result.backend_name == "paraformer-large"


def test_paraformer_strips_inter_character_spaces(tmp_path):
    """Paraformer occasionally outputs '你 好 小 贝'; collapse to '你好小贝'."""
    audio = tmp_path / "test.wav"
    audio.write_bytes(b"RIFF\x00\x00\x00\x00WAVE")

    fake_res = [{"text": "你 好 小 贝"}]

    with patch("industrial_asr.asr_backend.paraformer_backend._load_funasr") as load:
        load.return_value = MagicMock(generate=MagicMock(return_value=fake_res))
        backend = ParaformerBackend(model="paraformer-large")
        result = backend.transcribe(str(audio))

    assert result.text == "你好小贝"


def test_paraformer_backend_passes_checkpoint_and_transcribes_array(tmp_path):
    checkpoint = tmp_path / "model.pt.best"
    checkpoint.write_bytes(b"checkpoint")

    with patch("industrial_asr.asr_backend.paraformer_backend._load_funasr") as load:
        load.return_value = MagicMock(generate=MagicMock(return_value=[{"text": "范 围"}]))
        backend = ParaformerBackend(
            model="outputs/models/funasr/paraformer-industrial-lora",
            checkpoint=str(checkpoint),
            device="cuda:1",
        )
        result = backend.transcribe_array([0.0, 0.1])

    load.assert_called_once()
    assert load.call_args.kwargs["checkpoint"] == str(checkpoint)
    assert load.call_args.kwargs["device"] == "cuda:1"
    assert result.text == "范围"
    # No internal spaces should remain
    assert " " not in result.text


def test_paraformer_backend_passes_hotwords_to_generate(tmp_path):
    audio = tmp_path / "test.wav"
    audio.write_bytes(b"RIFF\x00\x00\x00\x00WAVE")
    fake_model = MagicMock(generate=MagicMock(return_value=[{"text": "ACOPOSD1驱动器"}]))

    with patch("industrial_asr.asr_backend.paraformer_backend._load_funasr") as load:
        load.return_value = fake_model
        backend = ParaformerBackend(
            model="paraformer-large",
            hotwords=["ACOPOS D1", "ACOPOSD1", "mcTCs坐标系"],
        )
        result = backend.transcribe(str(audio))

    assert result.text == "ACOPOSD1驱动器"
    assert fake_model.generate.call_args.kwargs["hotwords"] == [
        "ACOPOS D1",
        "ACOPOSD1",
        "mcTCs坐标系",
    ]
