import json

from scripts import transcribe_batch


def test_transcribe_batch_writes_predictions_with_reference_and_audio_seconds(
    monkeypatch,
    tmp_path,
):
    created = {}

    class FakeTranscriber:
        def __init__(self, **kwargs):
            created.update(kwargs)

        def transcribe(self, audio_path):
            return {
                "audio": str(audio_path),
                "raw_prediction": "原始",
                "prediction": "规范",
                "process_seconds": 0.5,
            }

    monkeypatch.setattr(transcribe_batch, "OpenAIWhisperTranscriber", FakeTranscriber)
    monkeypatch.setattr(transcribe_batch, "probe_audio_seconds", lambda audio_path: 2.0)

    terms_path = tmp_path / "terms.json"
    terms_path.write_text("{}", encoding="utf-8")
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "\n".join(
            [
                "model_name: tiny",
                "language: zh",
                "device: cpu",
                'initial_prompt: "工业术语"',
                f"terms_path: {terms_path}",
            ]
        ),
        encoding="utf-8",
    )
    audio_path = tmp_path / "sample.wav"
    audio_path.write_bytes(b"audio")
    manifest_path = tmp_path / "manifest.jsonl"
    manifest_path.write_text(
        json.dumps(
            {
                "audio": str(audio_path),
                "text": "参考",
                "speaker": "speaker-1",
                "domain": "industrial",
                "noise_level": "clean",
                "source": "unit-test",
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    output_path = tmp_path / "predictions.jsonl"

    transcribe_batch.transcribe_batch(config_path, manifest_path, output_path)

    assert created == {
        "model_name": "tiny",
        "device": "cpu",
        "language": "zh",
        "initial_prompt": "工业术语",
        "terms_path": str(terms_path),
    }
    rows = [
        json.loads(line)
        for line in output_path.read_text(encoding="utf-8").splitlines()
    ]
    assert rows == [
        {
            "audio": str(audio_path),
            "raw_prediction": "原始",
            "prediction": "规范",
            "process_seconds": 0.5,
            "reference": "参考",
            "audio_seconds": 2.0,
        }
    ]
