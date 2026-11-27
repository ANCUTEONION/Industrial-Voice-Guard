import json
import subprocess
import sys
from pathlib import Path

from scripts.build_funasr_manifests import (
    FunASRItem,
    _canonical_text_id,
    _estimate_source_len,
    _sample_phase2_by_quota_and_noise_ratio,
    allocate_industrial_text_disjoint,
    build_batch_mix_plan,
    build_kespeech_candidates_from_metadata,
    split_speakers_by_ratio,
    to_funasr_record,
    write_funasr_manifests,
)


def test_to_funasr_record_uses_native_schema_and_keeps_debug_fields():
    item = FunASRItem(
        audio="audio/a.wav",
        text="查询 ACOPOS D1 的使用方法",
        speaker="spk1",
        domain="industrial",
        noise_level="clean",
        source_dataset="industrial_tts",
        accent_label="",
        subset="unit",
        canonical_text_id="q001",
        sample_weight=8.0,
    )

    record = to_funasr_record(item, sensevoice=True)

    assert record["key"] == "industrial_tts:unit:spk1:q001:a.wav"
    assert record["source"] == "audio/a.wav"
    assert record["target"] == "查询 ACOPOS D1 的使用方法"
    assert record["source_len"] > 0
    assert record["target_len"] == len("查询ACOPOSD1的使用方法")
    assert record["prompt"] == "<|ASR|>"
    assert record["text_language"] == "<|zh|>"
    assert record["with_or_wo_itn"] == "<|withitn|>"
    assert record["speaker"] == "spk1"
    assert record["canonical_text_id"] == "q001"
    assert record["sample_weight"] == 8.0
    assert "text" not in record
    assert record["reference_text"] == "查询 ACOPOS D1 的使用方法"


def test_to_funasr_record_strips_leading_sentence_numbering_from_target():
    item = FunASRItem(
        audio="audio/a.wav",
        text="10.自定义机械系统下点动为什么不能用mcTCs坐标系?",
        speaker="spk1",
        domain="industrial",
        noise_level="clean",
        source_dataset="sample_augmented",
        canonical_text_id="q010",
    )

    record = to_funasr_record(item, sensevoice=True)

    assert record["target"] == "自定义机械系统下点动为什么不能用mcTCs坐标系?"
    assert record["reference_text"] == "自定义机械系统下点动为什么不能用mcTCs坐标系?"
    assert record["target_len"] == len("自定义机械系统下点动为什么不能用mcTCs坐标系?")


def test_canonical_text_id_is_stable_and_space_insensitive():
    assert _canonical_text_id("查询 ACOPOS D1 的使用方法") == _canonical_text_id("查询ACOPOSD1的使用方法")
    assert _canonical_text_id("查询 ACOPOS D1 的使用方法") == "industrial:743f39d19fbf"


def test_canonical_text_id_ignores_leading_sentence_numbering():
    assert _canonical_text_id("1.如何检查AcOPOstrak轨道上的导轨是否正确安装?") == _canonical_text_id(
        "如何检查AcOPOstrak轨道上的导轨是否正确安装?"
    )


def test_estimate_source_len_uses_file_size_when_audio_metadata_is_unavailable(tmp_path: Path):
    small = tmp_path / "small.mp3"
    large = tmp_path / "large.mp3"
    small.write_bytes(b"0" * 4000)
    large.write_bytes(b"0" * 40000)

    assert _estimate_source_len(large) > _estimate_source_len(small) >= 1


def test_sample_phase2_by_quota_and_noise_ratio_honors_label_quotas():
    items = [
        FunASRItem(f"a-clean-{i}.wav", "文本", f"sa{i}", "accent", "accent_clean", "kespeech", accent_label="A")
        for i in range(2)
    ] + [
        FunASRItem(f"a-noisy-{i}.wav", "文本", f"san{i}", "accent", "accent_noisy", "kespeech", accent_label="A")
        for i in range(4)
    ] + [
        FunASRItem(f"b-clean-{i}.wav", "文本", f"sb{i}", "accent", "accent_clean", "kespeech", accent_label="B")
        for i in range(4)
    ] + [
        FunASRItem(f"b-noisy-{i}.wav", "文本", f"sbn{i}", "accent", "accent_noisy", "kespeech", accent_label="B")
        for i in range(2)
    ]

    sampled = _sample_phase2_by_quota_and_noise_ratio(
        items,
        quotas={"A": 4, "B": 4},
        clean_ratio=0.5,
        seed=2026,
    )

    assert len(sampled) == 8
    assert sum(item.accent_label == "A" for item in sampled) == 4
    assert sum(item.accent_label == "B" for item in sampled) == 4
    assert sum(item.noise_level == "accent_clean" for item in sampled) == 4


def test_build_kespeech_candidates_from_metadata_preserves_phase_subdialect_and_noise(tmp_path: Path):
    metadata = tmp_path / "Metadata"
    metadata.mkdir()
    audio = tmp_path / "Audio"
    (audio / "1001" / "phase1").mkdir(parents=True)
    (audio / "1002" / "phase2").mkdir(parents=True)

    p1_wav = audio / "1001" / "phase1" / "utt1.wav"
    p2_wav = audio / "1002" / "phase2" / "utt2.wav"
    p1_wav.write_bytes(b"fake")
    p2_wav.write_bytes(b"fake")

    (metadata / "phase1.wav.scp").write_text(f"utt1 {p1_wav}\n", encoding="utf-8")
    (metadata / "phase1.text").write_text("utt1 你好小贝\n", encoding="utf-8")
    (metadata / "phase1.utt2subdialect").write_text("utt1 Mandarin\n", encoding="utf-8")
    (metadata / "phase2.wav.scp").write_text(f"utt2 {p2_wav}\n", encoding="utf-8")
    (metadata / "phase2.text").write_text("utt2 方言测试\n", encoding="utf-8")
    (metadata / "phase2.utt2env").write_text("utt2 noisy\n", encoding="utf-8")
    (metadata / "utt2spk").write_text("utt1 1001\nutt2 1002\n", encoding="utf-8")
    (metadata / "spk2city").write_text("1002 cityA\n", encoding="utf-8")
    (metadata / "city2subdialect").write_text("cityA Southwestern\n", encoding="utf-8")

    phase1, phase2 = build_kespeech_candidates_from_metadata(metadata)

    assert phase1 == [
        FunASRItem(
            audio=str(p1_wav),
            text="你好小贝",
            speaker="kespeech:1001",
            domain="accent",
            noise_level="accent_clean",
            source_dataset="kespeech",
            accent_label="Mandarin",
            subset="kespeech_phase1",
            canonical_text_id="utt1",
        )
    ]
    assert phase2[0].audio == str(p2_wav)
    assert phase2[0].speaker == "kespeech:1002"
    assert phase2[0].noise_level == "accent_noisy"
    assert phase2[0].accent_label == "Southwestern"
    assert phase2[0].subset == "kespeech_phase2"


def test_allocate_industrial_text_disjoint_keeps_main_test_canonical_text_unseen():
    items = [
        FunASRItem(f"a{i}.wav", f"句子{i}", "industrial_real:spkA", "industrial", "clean", "sample_augmented", subset="real", canonical_text_id=f"q{i}")
        for i in range(6)
    ] + [
        FunASRItem(f"b{i}.wav", f"句子{i}", "industrial_real:spkB", "industrial", "clean", "sample_augmented", subset="real", canonical_text_id=f"q{i}")
        for i in range(6)
    ] + [
        FunASRItem(f"t{i}.wav", f"句子{i}", "tts:voice1", "industrial", "synthetic_clean", "tts_500", subset="tts", canonical_text_id=f"q{i}")
        for i in range(6)
    ]

    train, valid, test = allocate_industrial_text_disjoint(items, test_fraction=0.25, valid_fraction=0.25, seed=2026)

    train_valid_texts = {item.canonical_text_id for item in train + valid}
    test_texts = {item.canonical_text_id for item in test}
    assert test_texts
    assert not (train_valid_texts & test_texts)


def test_split_speakers_by_ratio_keeps_speakers_disjoint_and_approaches_targets():
    items = [
        FunASRItem(f"{speaker}-{idx}.wav", "文本", speaker, "general", "clean", "unit")
        for speaker in ["s1", "s2", "s3", "s4", "s5"]
        for idx in range(10)
    ]

    train, valid, test = split_speakers_by_ratio(items, ratios=(0.6, 0.2, 0.2), seed=7)

    speaker_sets = [{item.speaker for item in split} for split in [train, valid, test]]
    assert not (speaker_sets[0] & speaker_sets[1])
    assert not (speaker_sets[0] & speaker_sets[2])
    assert not (speaker_sets[1] & speaker_sets[2])
    assert [len(train), len(valid), len(test)] == [30, 10, 10]


def test_build_batch_mix_plan_rounds_batch_size_32_to_13_13_3_3():
    plan = build_batch_mix_plan(batch_size=32)

    assert plan == {
        "general": 13,
        "accent": 13,
        "industrial_tts": 3,
        "industrial_real_augmented": 3,
    }


def test_write_funasr_manifests_writes_sensevoice_and_paraformer_jsonl(tmp_path: Path):
    item = FunASRItem("a.wav", "文本", "s1", "general", "clean", "aishell1")

    outputs = write_funasr_manifests(tmp_path, {"train": [item], "valid": [], "test": []})

    assert outputs["sensevoice_train"].exists()
    assert outputs["paraformer_train"].exists()
    sensevoice_record = json.loads(outputs["sensevoice_train"].read_text(encoding="utf-8").splitlines()[0])
    paraformer_record = json.loads(outputs["paraformer_train"].read_text(encoding="utf-8").splitlines()[0])
    assert "prompt" in sensevoice_record
    assert "with_or_wo_itn" in sensevoice_record
    assert "prompt" not in paraformer_record
    assert paraformer_record["source"] == "a.wav"


def test_cli_help_runs_without_pythonpath():
    result = subprocess.run(
        [sys.executable, "scripts/build_funasr_manifests.py", "--help"],
        cwd=Path(__file__).resolve().parents[1],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "Build FunASR-native ASR manifests" in result.stdout
