import json
from dataclasses import dataclass

from scripts.export_faster_whisper import export
from scripts import export_faster_whisper
from scripts.transcribe_faster_batch import run_batch
from scripts import transcribe_faster_batch


def test_export_faster_whisper_builds_ct2_command(monkeypatch, tmp_path):
    calls = []

    def fake_run(command, check):
        calls.append({"command": command, "check": check})

    monkeypatch.setattr(export_faster_whisper.subprocess, "run", fake_run)

    config_path = tmp_path / "quantize.yaml"
    config_path.write_text(
        "\n".join(
            [
                "input_model: outputs/models/whisper-medium-industrial-merged",
                "output_model: outputs/models/whisper-medium-industrial-ct2",
                "quantization: int8_float16",
            ]
        ),
        encoding="utf-8",
    )

    export(config_path)

    assert calls == [
        {
            "command": [
                "ct2-transformers-converter",
                "--model",
                "outputs/models/whisper-medium-industrial-merged",
                "--output_dir",
                "outputs/models/whisper-medium-industrial-ct2",
                "--quantization",
                "int8_float16",
                "--copy_files",
                "tokenizer.json",
                "preprocessor_config.json",
            ],
            "check": True,
        }
    ]


def test_export_faster_whisper_direct_args_build_ct2_command(monkeypatch):
    calls = []

    def fake_run(command, check):
        calls.append({"command": command, "check": check})

    monkeypatch.setattr(export_faster_whisper.subprocess, "run", fake_run)

    export_faster_whisper.main(
        [
            "--model",
            "outputs/models/whisper-medium-industrial-merged",
            "--output",
            "outputs/models/whisper-medium-industrial-ct2",
            "--quantization",
            "int8",
        ]
    )

    assert calls == [
        {
            "command": [
                "ct2-transformers-converter",
                "--model",
                "outputs/models/whisper-medium-industrial-merged",
                "--output_dir",
                "outputs/models/whisper-medium-industrial-ct2",
                "--quantization",
                "int8",
                "--copy_files",
                "tokenizer.json",
                "preprocessor_config.json",
            ],
            "check": True,
        }
    ]


def test_benchmark_faster_whisper_parser_has_required_arguments():
    from scripts.benchmark_faster_whisper import parse_args

    args = parse_args(
        [
            "--model-dir",
            "outputs/models/whisper-medium-industrial-ct2",
            "--manifest",
            "data/test.jsonl",
            "--output",
            "outputs/predictions/faster.jsonl",
            "--model-name",
            "whisper-medium-industrial-ct2",
        ]
    )

    assert args.model_dir == "outputs/models/whisper-medium-industrial-ct2"
    assert args.manifest == "data/test.jsonl"
    assert args.output == "outputs/predictions/faster.jsonl"
    assert args.model_name == "whisper-medium-industrial-ct2"
    assert args.device == "cuda"
    assert args.compute_type == "int8"
    assert args.beam_size == 5
    assert args.no_postprocess is False


def test_benchmark_faster_whisper_writes_prediction_schema(monkeypatch, tmp_path):
    from scripts import benchmark_faster_whisper

    @dataclass(frozen=True)
    class Row:
        audio: str
        text: str
        speaker: str
        domain: str
        noise_level: str
        source: str

    class Segment:
        def __init__(self, text):
            self.text = text

    iterated = {"value": False}

    class FakeWhisperModel:
        def __init__(self, model_dir, device, compute_type):
            self.model_dir = model_dir
            self.device = device
            self.compute_type = compute_type

        def transcribe(self, audio, language, beam_size):
            assert audio == "sample.wav"
            assert language == "zh"
            assert beam_size == 3

            def lazy_segments():
                iterated["value"] = True
                yield Segment("功料学")
                yield Segment("测试")

            return lazy_segments(), {"language": "zh"}

    class FakeCorrector:
        def correct(self, text):
            return text.replace("功料学", "供料靴")

    monkeypatch.setattr(benchmark_faster_whisper, "WhisperModel", FakeWhisperModel)
    monkeypatch.setattr(
        benchmark_faster_whisper,
        "read_manifest",
        lambda manifest: [
            Row(
                audio="sample.wav",
                text="供料靴测试",
                speaker="speaker-1",
                domain="industrial",
                noise_level="clean",
                source="unit-test",
            )
        ],
    )
    monkeypatch.setattr(
        benchmark_faster_whisper,
        "probe_audio_seconds",
        lambda audio: 12.5,
    )
    monkeypatch.setattr(
        benchmark_faster_whisper.IndustrialTermCorrector,
        "default",
        lambda: FakeCorrector(),
    )
    monkeypatch.setattr(
        benchmark_faster_whisper.time,
        "perf_counter",
        lambda: 12.0 if iterated["value"] else 10.0,
    )

    output_path = tmp_path / "nested" / "predictions.jsonl"

    benchmark_faster_whisper.main(
        [
            "--model-dir",
            "model-dir",
            "--manifest",
            "manifest.jsonl",
            "--output",
            str(output_path),
            "--model-name",
            "industrial-ct2",
            "--compute-type",
            "int8_float16",
            "--beam-size",
            "3",
        ]
    )

    rows = [
        json.loads(line)
        for line in output_path.read_text(encoding="utf-8").splitlines()
    ]

    assert len(rows) == 1
    assert rows[0]["audio"] == "sample.wav"
    assert rows[0]["reference"] == "供料靴测试"
    assert rows[0]["raw_prediction"] == "功料学测试"
    assert rows[0]["prediction"] == "供料靴测试"
    assert rows[0]["audio_seconds"] == 12.5
    assert rows[0]["speaker"] == "speaker-1"
    assert rows[0]["domain"] == "industrial"
    assert rows[0]["noise_level"] == "clean"
    assert rows[0]["source"] == "unit-test"
    assert rows[0]["model_name"] == "industrial-ct2"
    assert rows[0]["postprocess"] is True
    assert rows[0]["process_seconds"] == 2.0


def test_transcribe_faster_batch_writes_predictions_with_reference_and_audio_seconds(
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
                "duration": 3.25,
            }

    monkeypatch.setattr(
        transcribe_faster_batch,
        "FasterWhisperTranscriber",
        FakeTranscriber,
    )
    monkeypatch.setattr(
        transcribe_faster_batch,
        "probe_audio_seconds",
        lambda audio_path: 9.0,
    )

    terms_path = tmp_path / "terms.json"
    terms_path.write_text("{}", encoding="utf-8")
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "\n".join(
            [
                "model_path: outputs/models/whisper-medium-industrial-ct2",
                "device: cuda",
                "compute_type: int8_float16",
                "language: zh",
                f"terms_path: {terms_path}",
                "beam_size: '5'",
                'initial_prompt: "工业术语"',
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

    run_batch(config_path, manifest_path, output_path)

    assert created == {
        "model_path": "outputs/models/whisper-medium-industrial-ct2",
        "device": "cuda",
        "compute_type": "int8_float16",
        "language": "zh",
        "terms_path": str(terms_path),
        "beam_size": 5,
        "initial_prompt": "工业术语",
    }
    assert isinstance(created["beam_size"], int)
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
            "duration": 3.25,
            "reference": "参考",
            "audio_seconds": 3.25,
        }
    ]
