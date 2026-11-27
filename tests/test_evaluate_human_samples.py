import json
from pathlib import Path


def test_load_numbered_references_parses_numbered_lines(tmp_path):
    from scripts.evaluate_human_samples import load_numbered_references

    reference_path = tmp_path / "references.txt"
    reference_path.write_text(
        "1.如何检查ACOPOStrak轨道?\n"
        "2.压片机的供料靴底板调整时怎么办?\n",
        encoding="utf-8",
    )

    assert load_numbered_references(reference_path) == {
        1: "如何检查ACOPOStrak轨道?",
        2: "压片机的供料靴底板调整时怎么办?",
    }


def test_build_manifest_rows_maps_audio_suffix_to_reference(tmp_path):
    from scripts.evaluate_human_samples import build_manifest_rows

    sample_root = tmp_path / "人声样本"
    speaker_dir = sample_root / "人声样本1"
    speaker_dir.mkdir(parents=True)
    audio_1 = speaker_dir / "YQL-1-1.mp3"
    audio_2 = speaker_dir / "YQL-2-10.mp3"
    audio_1.write_bytes(b"audio")
    audio_2.write_bytes(b"audio")

    rows = build_manifest_rows(
        sample_root,
        {
            1: "第一条参考文本",
            10: "第十条参考文本",
        },
    )

    assert [row.audio for row in rows] == [str(audio_1), str(audio_2)]
    assert [row.text for row in rows] == ["第一条参考文本", "第十条参考文本"]
    assert [row.speaker for row in rows] == ["人声样本1/YQL-1", "人声样本1/YQL-2"]
    assert {row.domain for row in rows} == {"human_sample"}
    assert {row.source for row in rows} == {"sample_programs"}


def test_run_evaluation_writes_manifest_predictions_metrics_and_summary(tmp_path, monkeypatch):
    from scripts import evaluate_human_samples

    sample_root = tmp_path / "人声样本"
    speaker_dir = sample_root / "人声样本1"
    speaker_dir.mkdir(parents=True)
    audio_path = speaker_dir / "YQL-1-1.mp3"
    audio_path.write_bytes(b"audio")
    reference_path = sample_root / "测试语音文本原稿.txt"
    reference_path.write_text("1.供料靴底板\n", encoding="utf-8")
    output_dir = tmp_path / "eval"

    def fake_transcribe_batch(**kwargs):
        manifest_rows = [
            json.loads(line)
            for line in Path(kwargs["manifest"]).read_text(encoding="utf-8").splitlines()
        ]
        output_path = Path(kwargs["output"])
        output_path.write_text(
            json.dumps(
                {
                    "audio": manifest_rows[0]["audio"],
                    "reference": manifest_rows[0]["text"],
                    "raw_prediction": "供料学底板",
                    "prediction": "供料靴底板",
                    "source": manifest_rows[0]["source"],
                    "domain": manifest_rows[0]["domain"],
                    "speaker": manifest_rows[0]["speaker"],
                    "noise_level": manifest_rows[0]["noise_level"],
                    "model_name": kwargs["model_name"],
                    "postprocess": True,
                    "audio_seconds": 2.0,
                    "process_seconds": 1.0,
                },
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )

    monkeypatch.setattr(evaluate_human_samples, "transcribe_batch", fake_transcribe_batch)

    result = evaluate_human_samples.run_evaluation(
        sample_root=sample_root,
        reference_path=reference_path,
        output_dir=output_dir,
        base_model="base",
        adapter="adapter",
        device="cpu",
        model_name="stage2",
        postprocess=True,
    )

    assert result["manifest"] == output_dir / "human_samples_manifest.jsonl"
    assert result["predictions"] == output_dir / "predictions.jsonl"
    assert result["metrics"] == output_dir / "metrics.json"
    assert result["summary"] == output_dir / "summary.json"
    assert result["manifest"].exists()
    assert result["predictions"].exists()
    metrics = json.loads(result["metrics"].read_text(encoding="utf-8"))
    assert metrics[0]["cer"] == 0.0
    summary = json.loads(result["summary"].read_text(encoding="utf-8"))
    assert summary["overall"]["mean_cer"] == 0.0
