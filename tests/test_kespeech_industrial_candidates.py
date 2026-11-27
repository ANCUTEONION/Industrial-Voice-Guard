import json
from pathlib import Path

import pytest

from industrial_asr.data.dataset_builders import read_kaldi_mapping
from scripts.build_kespeech_industrial_candidates import (
    CandidateItem,
    CandidateRuleSet,
    DEFAULT_EXCLUDE_KEYWORDS,
    DEFAULT_INCLUDE_KEYWORDS,
    filter_kaldi_text_rows,
    read_kaldi_text,
    resolve_wav_paths,
    write_candidates,
)


def test_default_rule_keywords_cover_required_industrial_terms():
    assert {
        "工业",
        "制造",
        "设备",
        "电气",
        "回路",
        "传感器",
        "变频器",
        "生产线",
        "控制器",
        "电机",
        "轴承",
        "故障",
        "报警",
        "温度",
        "压力",
    }.issubset(DEFAULT_INCLUDE_KEYWORDS)
    assert {
        "互联网平台",
        "教育教学平台",
        "证券公司",
        "金融系统",
        "医疗系统",
        "游戏平台",
    }.issubset(DEFAULT_EXCLUDE_KEYWORDS)


def test_candidate_dataclasses_store_rule_and_item_fields():
    rules = CandidateRuleSet(
        include_keywords=("设备", "报警"),
        exclude_keywords=("医疗系统",),
        min_include_hits=2,
    )
    item = CandidateItem(
        utt_id="utt1",
        text="设备报警",
        matched_keywords=["设备", "报警"],
    )

    assert rules.include_keywords == ("设备", "报警")
    assert rules.exclude_keywords == ("医疗系统",)
    assert rules.min_include_hits == 2
    assert item.utt_id == "utt1"
    assert item.text == "设备报警"
    assert item.matched_keywords == ["设备", "报警"]


def test_candidate_rule_set_rejects_non_positive_min_include_hits():
    with pytest.raises(ValueError, match="min_include_hits"):
        CandidateRuleSet(
            include_keywords=("设备",),
            exclude_keywords=(),
            min_include_hits=0,
        )


def test_read_kaldi_text_returns_ordered_mapping_items(tmp_path: Path):
    text_path = tmp_path / "text"
    text_path.write_text("utt1 设备报警\nutt2 生产线温度高\n\n", encoding="utf-8")

    assert read_kaldi_text(text_path) == [
        ("utt1", "设备报警"),
        ("utt2", "生产线温度高"),
    ]


def test_filter_kaldi_text_rows_keeps_includes_in_keyword_order_and_excludes_noise():
    rules = CandidateRuleSet(
        include_keywords=("设备", "报警", "温度"),
        exclude_keywords=("医疗系统",),
        min_include_hits=2,
    )
    rows = [
        ("utt1", "设备出现报警"),
        ("utt2", "设备温度报警"),
        ("utt3", "医疗系统设备报警"),
        ("utt4", "今天去公园"),
    ]

    candidates = filter_kaldi_text_rows(rows, rules)

    assert candidates == [
        CandidateItem(
            utt_id="utt1",
            text="设备出现报警",
            matched_keywords=["设备", "报警"],
        ),
        CandidateItem(
            utt_id="utt2",
            text="设备温度报警",
            matched_keywords=["设备", "报警", "温度"],
        )
    ]


def test_resolve_wav_paths_uses_kespeech_root_for_task_relative_paths(tmp_path: Path):
    wav_scp = tmp_path / "KeSpeech" / "Tasks" / "ASR" / "train_phase1" / "wav.scp"
    wav_scp.parent.mkdir(parents=True)
    wav_scp.write_text("utt1 Audio/a.wav\nutt2 /abs/b.wav\n", encoding="utf-8")

    resolved = resolve_wav_paths(read_kaldi_mapping(wav_scp), wav_scp)

    assert resolved == {
        "utt1": str(tmp_path / "KeSpeech" / "Audio" / "a.wav"),
        "utt2": "/abs/b.wav",
    }


def test_write_candidates_writes_jsonl_with_metadata_and_skips_missing_audio(tmp_path: Path):
    output = tmp_path / "candidates.jsonl"
    candidates = [
        CandidateItem("utt1", "设备报警", ["设备", "报警"]),
        CandidateItem("utt2", "生产线温度", ["生产线", "温度"]),
        CandidateItem("utt3", "压力故障", ["压力", "故障"]),
    ]

    write_candidates(
        output,
        candidates,
        wav_by_utt={"utt1": "/audio/utt1.wav", "utt3": "/audio/utt3.wav"},
        speaker_by_utt={"utt1": "spk1", "utt2": "spk2"},
    )

    rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    assert rows == [
        {
            "audio": "/audio/utt1.wav",
            "text": "设备报警",
            "speaker": "spk1",
            "domain": "industrial_keyword_candidate",
            "noise_level": "unknown",
            "source": "kespeech_keyword_candidate",
            "matched_keywords": ["设备", "报警"],
        },
        {
            "audio": "/audio/utt3.wav",
            "text": "压力故障",
            "speaker": "unknown",
            "domain": "industrial_keyword_candidate",
            "noise_level": "unknown",
            "source": "kespeech_keyword_candidate",
            "matched_keywords": ["压力", "故障"],
        }
    ]
