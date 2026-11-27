from pathlib import Path

from industrial_asr.data.dataset_builders import DatasetItem
from industrial_asr.data.preprocess import clean_text, filter_items


def test_clean_text_strips_spaces_and_keeps_industrial_english():
    assert clean_text("  ACOPOStrak   当前  速度  ") == "ACOPOStrak 当前 速度"


def test_filter_items_rejects_missing_audio_and_empty_text(tmp_path: Path):
    wav = tmp_path / "ok.wav"
    wav.write_bytes(b"fake")
    report = tmp_path / "rejected.jsonl"
    items = [
        DatasetItem(str(wav), "有效文本", "s1", "general", "clean", "unit"),
        DatasetItem(str(tmp_path / "missing.wav"), "文本", "s2", "general", "clean", "unit"),
        DatasetItem(str(wav), "   ", "s3", "general", "clean", "unit"),
    ]

    kept = filter_items(
        items,
        require_audio_exists=True,
        probe_audio=False,
        min_audio_seconds=0.0,
        max_audio_seconds=30.0,
        min_text_chars=1,
        max_text_chars=180,
        reject_report=report,
    )

    assert len(kept) == 1
    assert kept[0].text == "有效文本"
    assert report.read_text(encoding="utf-8").count("\n") == 2