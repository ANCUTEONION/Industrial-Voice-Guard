import sys
import types
from pathlib import Path

import numpy as np
import pytest

from scripts import transcribe_lora


def test_load_lora_transcriber_loads_base_model_and_adapter(monkeypatch):
    calls = {}

    class FakeProcessor:
        @classmethod
        def from_pretrained(cls, path, language, task):
            calls["processor"] = {
                "path": path,
                "language": language,
                "task": task,
            }
            return cls()

    class FakeModel:
        @classmethod
        def from_pretrained(cls, path):
            calls["base_model"] = path
            return cls()

        def to(self, device):
            calls["device"] = device
            return self

        def eval(self):
            calls["eval"] = True
            return self

    class FakePeftModel:
        @classmethod
        def from_pretrained(cls, model, adapter_path):
            calls["adapter"] = {
                "model": model,
                "adapter_path": adapter_path,
            }
            return model

    fake_transformers = types.ModuleType("transformers")
    fake_transformers.WhisperProcessor = FakeProcessor
    fake_transformers.WhisperForConditionalGeneration = FakeModel
    fake_peft = types.ModuleType("peft")
    fake_peft.PeftModel = FakePeftModel
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
    monkeypatch.setitem(sys.modules, "peft", fake_peft)

    transcriber = transcribe_lora.load_lora_transcriber(
        base_model="models/openai/whisper-medium",
        adapter="outputs/models/whisper-medium-industrial-lora",
        device="cpu",
        language="Chinese",
        task="transcribe",
    )

    assert isinstance(transcriber, transcribe_lora.LoraWhisperTranscriber)
    assert calls["processor"] == {
        "path": "models/openai/whisper-medium",
        "language": "Chinese",
        "task": "transcribe",
    }
    assert calls["base_model"] == "models/openai/whisper-medium"
    assert calls["adapter"]["adapter_path"] == "outputs/models/whisper-medium-industrial-lora"
    assert calls["device"] == "cpu"
    assert calls["eval"] is True


def test_lora_transcriber_transcribes_audio_path(monkeypatch, tmp_path):
    calls = {}

    class FakeFeatureExtractor:
        def __call__(self, audio, sampling_rate, return_tensors):
            calls["feature_extractor"] = {
                "audio_shape": audio.shape,
                "sampling_rate": sampling_rate,
                "return_tensors": return_tensors,
            }
            return types.SimpleNamespace(input_features=FakeTensor("features"))

    class FakeTokenizer:
        def batch_decode(self, generated_ids, skip_special_tokens):
            calls["decode"] = {
                "generated_ids": generated_ids,
                "skip_special_tokens": skip_special_tokens,
            }
            return ["  你好 小贝  "]

    class FakeProcessor:
        feature_extractor = FakeFeatureExtractor()
        tokenizer = FakeTokenizer()

        def get_decoder_prompt_ids(self, language, task):
            calls["prompt_ids"] = {"language": language, "task": task}
            return [[1, 2]]

    class FakeTensor:
        def __init__(self, value):
            self.value = value

        def to(self, device):
            calls["tensor_device"] = device
            return self

    class FakeModel:
        def generate(self, input_features, forced_decoder_ids):
            calls["generate"] = {
                "input_features": input_features,
                "forced_decoder_ids": forced_decoder_ids,
            }
            return [[101, 102]]

    audio_path = tmp_path / "sample.wav"
    audio_path.write_bytes(b"fake")
    monkeypatch.setattr(
        transcribe_lora,
        "load_audio_array",
        lambda path, sampling_rate=16000: np.zeros(16000, dtype=np.float32),
    )

    transcriber = transcribe_lora.LoraWhisperTranscriber(
        model=FakeModel(),
        processor=FakeProcessor(),
        device="cuda",
        language="Chinese",
        task="transcribe",
    )

    result = transcriber.transcribe_file(audio_path)

    assert result == "你好 小贝"
    assert calls["feature_extractor"]["sampling_rate"] == 16000
    assert calls["tensor_device"] == "cuda"
    assert calls["prompt_ids"] == {"language": "Chinese", "task": "transcribe"}


def test_lora_transcriber_passes_initial_prompt_ids_to_generate(monkeypatch):
    calls = {}

    class FakeFeatureExtractor:
        def __call__(
            self,
            audio,
            sampling_rate,
            return_tensors,
            return_attention_mask=None,
        ):
            return types.SimpleNamespace(
                input_features=FakeTensor("features"),
                attention_mask=FakeTensor("mask"),
            )

    class FakeTokenizer:
        def get_prompt_ids(self, prompt, return_tensors=None):
            calls["prompt_text"] = prompt
            calls["prompt_return_tensors"] = return_tensors
            return FakeTensor("prompt_ids")

        def batch_decode(self, generated_ids, skip_special_tokens):
            calls["decode"] = {
                "generated_ids": generated_ids,
                "skip_special_tokens": skip_special_tokens,
            }
            return ["ACOPOSD1驱动器"]

    class FakeProcessor:
        feature_extractor = FakeFeatureExtractor()
        tokenizer = FakeTokenizer()

        def get_decoder_prompt_ids(self, language, task):
            return [[1, 2], [3, 4]]

    class FakeTensor:
        def __init__(self, value):
            self.value = value

        def to(self, device):
            calls.setdefault("to", []).append((self.value, device))
            return self

    class FakeModel:
        config = types.SimpleNamespace(max_target_positions=448)

        def generate(self, **kwargs):
            calls["generate"] = kwargs
            return [[101, 102]]

    transcriber = transcribe_lora.LoraWhisperTranscriber(
        model=FakeModel(),
        processor=FakeProcessor(),
        device="cuda",
        language="Chinese",
        task="transcribe",
        initial_prompt="以下是工业术语：ACOPOSD1",
    )

    result = transcriber.transcribe_array(np.zeros(16000, dtype=np.float32))

    assert result == "ACOPOSD1驱动器"
    assert calls["prompt_text"] == "以下是工业术语：ACOPOSD1"
    assert calls["prompt_return_tensors"] == "pt"
    assert calls["generate"]["prompt_ids"].value == "prompt_ids"
    assert calls["decode"]["skip_special_tokens"] is True


def test_record_microphone_chunk_returns_mono_float32(monkeypatch):
    calls = {}

    def fake_rec(frames, samplerate, channels, dtype, device):
        calls["rec"] = {
            "frames": frames,
            "samplerate": samplerate,
            "channels": channels,
            "dtype": dtype,
            "device": device,
        }
        return np.ones((frames, channels), dtype=np.float32)

    fake_sounddevice = types.ModuleType("sounddevice")
    fake_sounddevice.rec = fake_rec
    fake_sounddevice.wait = lambda: calls.setdefault("wait", True)
    monkeypatch.setitem(sys.modules, "sounddevice", fake_sounddevice)

    audio = transcribe_lora.record_microphone_chunk(seconds=0.5, sampling_rate=16000)

    assert calls["rec"] == {
        "frames": 8000,
        "samplerate": 16000,
        "channels": 1,
        "dtype": "float32",
        "device": None,
    }
    assert calls["wait"] is True
    assert audio.shape == (8000,)
    assert audio.dtype == np.float32


def test_record_microphone_chunk_explains_remote_microphone_failure(monkeypatch):
    def fail_rec(*args, **kwargs):
        raise OSError("no input device")

    fake_sounddevice = types.ModuleType("sounddevice")
    fake_sounddevice.rec = fail_rec
    fake_sounddevice.wait = lambda: None
    monkeypatch.setitem(sys.modules, "sounddevice", fake_sounddevice)

    with pytest.raises(RuntimeError, match="microphone is not available"):
        transcribe_lora.record_microphone_chunk(seconds=0.5, sampling_rate=16000)
