"""PunctuationRestorer adds commas/periods to ASR output."""

import sys
import types
from unittest.mock import MagicMock, patch

from industrial_asr.postprocess.punctuation import PunctuationRestorer


def test_punctuation_restorer_skips_when_already_punctuated():
    restorer = PunctuationRestorer(model="ct-punc")
    text = "你好，小贝。"
    assert restorer.restore(text) == text


def test_punctuation_restorer_adds_punctuation(tmp_path):
    restorer = PunctuationRestorer(model="ct-punc")

    with patch(
        "industrial_asr.postprocess.punctuation._load_funasr"
    ) as load:
        load.return_value = MagicMock(generate=MagicMock(return_value=[{"text": "你好，小贝。"}]))
        result = restorer.restore("你好小贝")

    assert result == "你好，小贝。"
    assert restorer.last_inference_ms >= 0


def test_punctuation_restorer_instantiates_funasr_model_with_config(monkeypatch):
    calls = {}

    class FakeAutoModel:
        def __init__(self, **kwargs):
            calls.update(kwargs)

        def generate(self, input):
            assert input == "你好小贝"
            return [{"text": "你好，小贝。"}]

    fake_funasr = types.ModuleType("funasr")
    fake_funasr.AutoModel = FakeAutoModel
    monkeypatch.setitem(sys.modules, "funasr", fake_funasr)

    restorer = PunctuationRestorer(model="ct-punc", device="cpu")
    result = restorer.restore("你好小贝")

    assert result == "你好，小贝。"
    assert calls["model"] == "ct-punc"
    assert calls["device"] == "cpu"
    assert calls["disable_update"] is True


def test_punctuation_restorer_falls_back_on_import_error():
    restorer = PunctuationRestorer(model="ct-punc")

    with patch(
        "industrial_asr.postprocess.punctuation._load_funasr",
        side_effect=ImportError("funasr missing"),
    ):
        # Should NOT raise; falls back to original text
        assert restorer.restore("你好小贝") == "你好小贝"


def test_punctuation_restorer_name():
    restorer = PunctuationRestorer(model="ct-punc")
    assert restorer.name == "ct-punc"
