import sys
import types

from industrial_asr.inference.transcribe_openai import OpenAIWhisperTranscriber


def test_openai_transcriber_loads_model_lazily_and_normalizes_output(monkeypatch, tmp_path):
    calls = {}

    class FakeModel:
        def transcribe(self, audio_path, language, initial_prompt):
            calls["transcribe"] = {
                "audio_path": audio_path,
                "language": language,
                "initial_prompt": initial_prompt,
            }
            return {"text": "  Akphos shock，导轨  "}

    def load_model(model_name, device):
        calls["load_model"] = {"model_name": model_name, "device": device}
        return FakeModel()

    fake_whisper = types.ModuleType("whisper")
    fake_whisper.load_model = load_model
    monkeypatch.setitem(sys.modules, "whisper", fake_whisper)

    terms_path = tmp_path / "terms.json"
    terms_path.write_text('{"ACOPOStrak": ["Akphos shock"]}', encoding="utf-8")
    audio_path = tmp_path / "sample.wav"

    transcriber = OpenAIWhisperTranscriber(
        model_name="tiny",
        device="cpu",
        language="zh",
        initial_prompt="工业术语",
        terms_path=terms_path,
    )
    result = transcriber.transcribe(audio_path)

    assert calls["load_model"] == {"model_name": "tiny", "device": "cpu"}
    assert calls["transcribe"] == {
        "audio_path": str(audio_path),
        "language": "zh",
        "initial_prompt": "工业术语",
    }
    assert result["audio"] == str(audio_path)
    assert result["raw_prediction"] == "Akphos shock，导轨"
    assert result["prediction"] == "ACOPOStrak 导轨"
    assert result["process_seconds"] >= 0
