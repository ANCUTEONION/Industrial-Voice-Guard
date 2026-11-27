import json

from scripts import transcribe_lora_batch


def test_transcribe_lora_batch_writes_shared_prediction_schema(monkeypatch, tmp_path):
    created = {}
    calls = []

    class FakeTranscriber:
        def transcribe_file_with_details(self, audio_path):
            calls.append(str(audio_path))
            return {
                "raw_prediction": "原始 一",
                "prediction": "原始 1",
            }

    def fake_load_lora_transcriber(**kwargs):
        created.update(kwargs)
        return FakeTranscriber()

    monkeypatch.setattr(
        transcribe_lora_batch,
        "load_lora_transcriber",
        fake_load_lora_transcriber,
    )
    monkeypatch.setattr(
        transcribe_lora_batch,
        "probe_audio_seconds",
        lambda audio_path: 3.25,
    )
    monkeypatch.setattr(
        transcribe_lora_batch.time,
        "perf_counter",
        iter([10.0, 10.75]).__next__,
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

    transcribe_lora_batch.transcribe_batch(
        base_model="models/openai/whisper-medium",
        adapter="outputs/models/whisper-medium-industrial-lora",
        device="cpu",
        manifest=manifest_path,
        output=output_path,
        model_name="whisper-medium-lora-industrial",
        language="Chinese",
        task="transcribe",
        postprocess=True,
    )

    assert created == {
        "base_model": "models/openai/whisper-medium",
        "adapter": "outputs/models/whisper-medium-industrial-lora",
        "device": "cpu",
        "language": "Chinese",
        "task": "transcribe",
    }
    assert calls == [str(audio_path)]
    rows = [
        json.loads(line)
        for line in output_path.read_text(encoding="utf-8").splitlines()
    ]
    assert rows == [
        {
            "audio": str(audio_path),
            "reference": "参考",
            "raw_prediction": "原始 一",
            "prediction": "原始 1",
            "source": "unit-test",
            "domain": "industrial",
            "speaker": "speaker-1",
            "noise_level": "clean",
            "model_name": "whisper-medium-lora-industrial",
            "postprocess": True,
            "audio_seconds": 3.25,
            "process_seconds": 0.75,
        }
    ]


def test_transcribe_lora_batch_without_postprocess_uses_raw_prediction(
    monkeypatch,
    tmp_path,
):
    class FakeTranscriber:
        def transcribe_file_with_details(self, audio_path):
            return {
                "raw_prediction": "原始 一",
                "prediction": "原始 1",
            }

    monkeypatch.setattr(
        transcribe_lora_batch,
        "load_lora_transcriber",
        lambda **kwargs: FakeTranscriber(),
    )
    monkeypatch.setattr(
        transcribe_lora_batch,
        "probe_audio_seconds",
        lambda audio_path: 1.0,
    )
    monkeypatch.setattr(
        transcribe_lora_batch.time,
        "perf_counter",
        iter([1.0, 1.2]).__next__,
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

    transcribe_lora_batch.transcribe_batch(
        base_model="models/openai/whisper-medium",
        adapter="outputs/models/whisper-medium-industrial-lora",
        device="cpu",
        manifest=manifest_path,
        output=output_path,
        model_name="whisper-medium-lora-industrial",
        language="Chinese",
        task="transcribe",
        postprocess=False,
    )

    rows = [
        json.loads(line)
        for line in output_path.read_text(encoding="utf-8").splitlines()
    ]
    assert rows[0]["raw_prediction"] == "原始 一"
    assert rows[0]["prediction"] == "原始 一"
    assert rows[0]["postprocess"] is False
