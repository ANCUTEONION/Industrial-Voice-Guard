import pytest

from industrial_asr.eval.summarize_predictions import summarize_prediction_rows


def test_summarize_prediction_rows_aggregates_overall_and_groups():
    rows = [
        {
            "audio": "raw-hydraulic.wav",
            "reference": "压力阀",
            "prediction": "压力",
            "audio_seconds": 10,
            "process_seconds": 5,
            "source": "baseline",
            "domain": "hydraulic",
            "postprocess": "raw",
        },
        {
            "audio": "fixed-hydraulic.wav",
            "reference": "压力阀",
            "prediction": "压力阀",
            "audio_seconds": 10,
            "process_seconds": 10,
            "source": "baseline",
            "domain": "hydraulic",
            "postprocess": "corrected",
        },
        {
            "audio": "raw-conveyor.wav",
            "reference": "供料靴",
            "prediction": "供料靴",
            "audio_seconds": 4,
            "process_seconds": 1,
            "source": "lora",
            "domain": "conveyor",
            "postprocess": "raw",
        },
    ]

    summary = summarize_prediction_rows(rows, ["压力阀", "供料靴"])

    assert summary["overall"] == {
        "count": 3,
        "mean_cer": pytest.approx(1 / 9),
        "mean_wer": pytest.approx(1 / 9),
        "mean_rtf": pytest.approx(7 / 12),
        "keyword_recall": {
            "reference_keywords": 3,
            "matched_keywords": 2,
            "recall": pytest.approx(2 / 3),
        },
    }
    assert summary["groups"] == {
        "source=baseline|domain=hydraulic|postprocess=corrected": {
            "count": 1,
            "mean_cer": 0.0,
            "mean_wer": 0.0,
            "mean_rtf": 1.0,
            "keyword_recall": {
                "reference_keywords": 1,
                "matched_keywords": 1,
                "recall": 1.0,
            },
        },
        "source=lora|domain=conveyor|postprocess=raw": {
            "count": 1,
            "mean_cer": 0.0,
            "mean_wer": 0.0,
            "mean_rtf": 0.25,
            "keyword_recall": {
                "reference_keywords": 1,
                "matched_keywords": 1,
                "recall": 1.0,
            },
        },
        "source=baseline|domain=hydraulic|postprocess=raw": {
            "count": 1,
            "mean_cer": pytest.approx(1 / 3),
            "mean_wer": pytest.approx(1 / 3),
            "mean_rtf": pytest.approx(0.5),
            "keyword_recall": {
                "reference_keywords": 1,
                "matched_keywords": 0,
                "recall": 0.0,
            },
        },
    }


def test_summarize_prediction_rows_does_not_crash_when_audio_seconds_missing():
    rows = [
        {
            "audio": "sample.wav",
            "reference": "供料靴",
            "prediction": "供料靴",
            "audio_seconds": 0,
            "process_seconds": 3,
            "source": "sensevoice",
            "domain": "industrial",
            "postprocess": "full_pipeline",
        },
    ]

    summary = summarize_prediction_rows(rows, ["供料靴"])

    assert summary["overall"]["mean_rtf"] is None
    assert summary["groups"]["source=sensevoice|domain=industrial|postprocess=full_pipeline"]["mean_rtf"] is None
