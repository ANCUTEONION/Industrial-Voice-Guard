"""Factory creates ASR backend from config dict."""

from industrial_asr.asr_backend.factory import create_backend
from industrial_asr.asr_backend.sensevoice_backend import SenseVoiceBackend
from industrial_asr.asr_backend.whisper_backend import WhisperBackend


def test_factory_creates_whisper_backend():
    config = {
        "asr_backend": "whisper",
        "whisper": {
            "model_path": "models/whisper-medium",
            "compute_type": "float16",
            "device": "cuda",
        },
    }
    backend = create_backend(config)
    assert isinstance(backend, WhisperBackend)


def test_factory_creates_sensevoice_backend():
    config = {
        "asr_backend": "sensevoice",
        "sensevoice": {
            "model": "iic/SenseVoiceSmall",
            "device": "cuda:0",
            "use_itn": True,
        },
    }
    backend = create_backend(config)
    assert isinstance(backend, SenseVoiceBackend)


def test_factory_raises_on_unknown_backend():
    import pytest

    with pytest.raises(ValueError, match="Unknown ASR backend"):
        create_backend({"asr_backend": "nonexistent"})


def test_factory_raises_on_missing_section():
    import pytest

    with pytest.raises(ValueError, match="Missing config section"):
        create_backend({"asr_backend": "whisper"})