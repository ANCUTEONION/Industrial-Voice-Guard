from industrial_asr.eval.metrics import cer, keyword_recall, model_size_mb, rtf, wer


def test_exact_cer_match_is_zero():
    assert cer("ACOPOStrak 实际值", "ACOPOStrak 实际值") == 0


def test_cer_detects_substitution():
    assert cer("实际值", "十亿值") > 0


def test_keyword_recall_counts_reference_and_prediction_matches():
    result = keyword_recall(
        "ACOPOStrak 实际值",
        "ACOPOStrak 十亿值",
        ["ACOPOStrak", "实际值", "供料靴"],
    )

    assert result["reference_keywords"] == 2
    assert result["matched_keywords"] == 1
    assert result["recall"] == 0.5


def test_rtf_divides_process_seconds_by_audio_seconds():
    assert rtf(5, 10) == 0.5


def test_wer_uses_character_fallback_for_unspaced_text():
    assert wer("实际值", "实际值") == 0
    assert wer("实际值", "十亿值") > 0


def test_wer_uses_character_fallback_per_text_for_mixed_spacing():
    assert wer("实际值", "实 际 值") == 0


def test_wer_ignores_spacing_between_latin_and_cjk_tokens():
    assert wer("ACOPOStrak 实际值", "ACOPOStrak实际值") == 0
    assert wer("供料靴 A区", "供料靴A区") == 0


def test_model_size_mb_sums_nested_files(tmp_path):
    first = tmp_path / "first.bin"
    nested_dir = tmp_path / "nested"
    nested_dir.mkdir()
    second = nested_dir / "second.bin"

    first.write_bytes(b"0" * 1024 * 1024)
    second.write_bytes(b"1" * 1024 * 1024)

    assert model_size_mb(tmp_path) == 2.0
