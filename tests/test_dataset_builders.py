from pathlib import Path

import pytest

from industrial_asr.data.dataset_builders import (
    DatasetItem,
    build_aishell1_items,
    build_kespeech_items,
    dataset_summary,
    quota_sample_by_label,
    read_kaldi_mapping,
    sample_items,
    split_items,
    split_items_three_way,
)


def test_read_kaldi_mapping_reads_two_column_file(tmp_path: Path):
    path = tmp_path / "utt2spk"
    path.write_text("utt1 spk1\nutt2 spk2 extra\n\n", encoding="utf-8")

    assert read_kaldi_mapping(path) == {
        "utt1": "spk1",
        "utt2": "spk2 extra",
    }


def test_quota_sample_by_label_uses_exact_quotas():
    items = [
        DatasetItem(f"a{i}.wav", "文本", f"s{i}", "accent", "accent_clean", "kespeech", accent_label="A")
        for i in range(5)
    ] + [
        DatasetItem(f"b{i}.wav", "文本", f"s{i}", "accent", "accent_clean", "kespeech", accent_label="B")
        for i in range(3)
    ]

    sampled = quota_sample_by_label(items, label_attr="accent_label", quotas={"A": 2, "B": 3}, seed=7)

    assert len(sampled) == 5
    assert sum(item.accent_label == "A" for item in sampled) == 2
    assert sum(item.accent_label == "B" for item in sampled) == 3


def test_sample_items_uses_fraction_deterministically():
    items = [
        DatasetItem(f"{index}.wav", "文本", f"s{index}", "general", "clean", "aishell1")
        for index in range(10)
    ]

    sampled_a = sample_items(items, fraction=0.5, seed=2026)
    sampled_b = sample_items(items, fraction=0.5, seed=2026)

    assert [item.audio for item in sampled_a] == [item.audio for item in sampled_b]
    assert len(sampled_a) == 5

def test_build_kespeech_items_resolves_relative_wav_scp_paths(tmp_path: Path):
    metadata = tmp_path / "Metadata"
    metadata.mkdir()
    wav = tmp_path / "Audio" / "utt1.wav"
    wav.parent.mkdir()
    wav.write_bytes(b"fake")

    (metadata / "phase1.wav.scp").write_text("utt1 Audio/utt1.wav\n", encoding="utf-8")
    (metadata / "phase1.text").write_text("utt1 你好小贝\n", encoding="utf-8")
    (metadata / "utt2spk").write_text("utt1 spk1\n", encoding="utf-8")
    (metadata / "phase1.utt2subdialect").write_text("utt1 Southwestern\n", encoding="utf-8")

    items = build_kespeech_items(metadata, source="kespeech", domain="accent")

    assert len(items) == 1
    assert items[0].audio == str(wav)
    assert items[0].text == "你好小贝"
    assert items[0].speaker == "spk1"
    assert items[0].accent_label == "Southwestern"

def test_build_aishell1_items_reads_transcript_and_split(tmp_path: Path):
    root = tmp_path / "data_aishell"
    wav = root / "wav" / "train" / "S0001" / "BAC009S0001W0001.wav"
    wav.parent.mkdir(parents=True)
    wav.write_bytes(b"fake")
    transcript = root / "transcript" / "aishell_transcript_v0.8.txt"
    transcript.parent.mkdir(parents=True)
    transcript.write_text("BAC009S0001W0001 今天天气很好\n", encoding="utf-8")

    items = build_aishell1_items(
        wav_root=root / "wav",
        transcript_path=transcript,
        split="train",
        source="aishell1",
        domain="general",
    )

    assert len(items) == 1
    assert items[0].audio == str(wav)
    assert items[0].text == "今天天气很好"
    assert items[0].speaker == "S0001"


def test_split_items_is_deterministic():
    items = [
        DatasetItem(f"{index}.wav", f"文本{index}", f"spk{index}", "general", "clean", "unit")
        for index in range(10)
    ]

    train_a, valid_a = split_items(items, valid_fraction=0.2, seed=2026)
    train_b, valid_b = split_items(items, valid_fraction=0.2, seed=2026)

    assert [item.audio for item in train_a] == [item.audio for item in train_b]
    assert [item.audio for item in valid_a] == [item.audio for item in valid_b]
    assert len(train_a) == 8
    assert len(valid_a) == 2


def test_split_items_three_way_is_disjoint_and_deterministic():
    items = [
        DatasetItem(f"{index}.wav", f"文本{index}", f"spk{index}", "industrial", "clean", "unit")
        for index in range(20)
    ]

    train_a, valid_a, test_a = split_items_three_way(
        items,
        valid_fraction=0.1,
        test_fraction=0.2,
        seed=2026,
    )
    train_b, valid_b, test_b = split_items_three_way(
        items,
        valid_fraction=0.1,
        test_fraction=0.2,
        seed=2026,
    )

    assert [item.audio for item in train_a] == [item.audio for item in train_b]
    assert [item.audio for item in valid_a] == [item.audio for item in valid_b]
    assert [item.audio for item in test_a] == [item.audio for item in test_b]
    assert len(train_a) == 14
    assert len(valid_a) == 2
    assert len(test_a) == 4
    assert not ({item.audio for item in train_a} & {item.audio for item in valid_a})
    assert not ({item.audio for item in train_a} & {item.audio for item in test_a})
    assert not ({item.audio for item in valid_a} & {item.audio for item in test_a})


def test_split_items_three_way_rejects_invalid_total_fraction():
    with pytest.raises(ValueError, match="must be < 1"):
        split_items_three_way([], valid_fraction=0.5, test_fraction=0.5, seed=2026)


def test_dataset_summary_counts_source_domain_and_accent():
    items = [
        DatasetItem("a.wav", "一", "s1", "accent", "accent_clean", "kespeech", accent_label="Southwestern"),
        DatasetItem("b.wav", "二", "s2", "industrial", "synthetic_clean", "industrial_tts"),
    ]

    summary = dataset_summary(items)

    assert summary["total"] == 2
    assert summary["source"]["kespeech"] == 1
    assert summary["domain"]["industrial"] == 1
    assert summary["accent_label"]["Southwestern"] == 1
