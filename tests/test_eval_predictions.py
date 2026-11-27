import json

import pytest

from scripts.eval_predictions import _read_jsonl, main


def test_read_jsonl_requires_prediction_fields(tmp_path):
    predictions = tmp_path / "predictions.jsonl"
    predictions.write_text(
        '{"audio": "sample.wav", "reference": "实际值", "prediction": "实际值", "process_seconds": 1.2}\n',
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match=r"row 1.*audio_seconds"):
        _read_jsonl(predictions)


def test_read_jsonl_invalid_json_includes_path_and_line_number(tmp_path):
    predictions = tmp_path / "predictions.jsonl"
    predictions.write_text(
        '{"audio": "first.wav", "reference": "ok", "prediction": "ok", "process_seconds": 1, "audio_seconds": 2}\n'
        '{"audio": "broken.wav",\n',
        encoding="utf-8",
    )

    with pytest.raises(ValueError) as exc_info:
        _read_jsonl(predictions)

    message = str(exc_info.value)
    assert str(predictions) in message
    assert "line 2" in message


def test_eval_predictions_includes_model_size_fields_when_model_path_is_provided(
    tmp_path,
    monkeypatch,
):
    predictions = tmp_path / "predictions.jsonl"
    predictions.write_text(
        '{"audio": "sample.wav", "reference": "压力阀", "prediction": "压力阀", "process_seconds": 1, "audio_seconds": 2}\n',
        encoding="utf-8",
    )
    keywords = tmp_path / "keywords.json"
    keywords.write_text('["压力阀"]\n', encoding="utf-8")
    model_path = tmp_path / "model"
    model_path.mkdir()
    (model_path / "weights.bin").write_bytes(b"x" * 1024 * 1024)
    output = tmp_path / "metrics.json"

    monkeypatch.setattr(
        "sys.argv",
        [
            "eval_predictions.py",
            "--predictions",
            str(predictions),
            "--keywords",
            str(keywords),
            "--output",
            str(output),
            "--model-path",
            str(model_path),
            "--model-name",
            "faster-whisper-int8-fp16",
        ],
    )

    main()

    assert output.read_text(encoding="utf-8").startswith("[")
    metrics = json.loads(output.read_text(encoding="utf-8"))
    assert metrics[0]["model_name"] == "faster-whisper-int8-fp16"
    assert metrics[0]["model_size_mb"] == 1.0


def test_eval_predictions_writes_grouped_summary_when_requested(tmp_path, monkeypatch):
    predictions = tmp_path / "predictions.jsonl"
    predictions.write_text(
        '{"audio": "raw.wav", "reference": "压力阀", "prediction": "压力", "process_seconds": 5, "audio_seconds": 10, "source": "baseline", "domain": "hydraulic", "postprocess": "raw"}\n'
        '{"audio": "corrected.wav", "reference": "压力阀", "prediction": "压力阀", "process_seconds": 10, "audio_seconds": 10, "source": "baseline", "domain": "hydraulic", "postprocess": "corrected"}\n',
        encoding="utf-8",
    )
    keywords = tmp_path / "keywords.json"
    keywords.write_text('["压力阀"]\n', encoding="utf-8")
    output = tmp_path / "metrics.json"
    summary_output = tmp_path / "summary.json"

    monkeypatch.setattr(
        "sys.argv",
        [
            "eval_predictions.py",
            "--predictions",
            str(predictions),
            "--keywords",
            str(keywords),
            "--output",
            str(output),
            "--summary-output",
            str(summary_output),
        ],
    )

    main()

    metrics = json.loads(output.read_text(encoding="utf-8"))
    summary = json.loads(summary_output.read_text(encoding="utf-8"))
    group_key = "source=baseline|domain=hydraulic|postprocess=corrected"

    assert len(metrics) == 2
    assert summary["overall"]["count"] == 2
    assert summary["groups"][group_key]["keyword_recall"] == {
        "reference_keywords": 1,
        "matched_keywords": 1,
        "recall": 1.0,
    }
