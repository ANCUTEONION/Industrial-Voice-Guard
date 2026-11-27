"""Dataset-specific manifest builders for public and industrial ASR data."""

from __future__ import annotations

import csv
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from industrial_asr.data.manifest import ManifestRow, write_manifest


@dataclass(frozen=True)
class DatasetItem:
    audio: str
    text: str
    speaker: str
    domain: str
    noise_level: str
    source: str
    subset: str = ""
    accent_label: str = ""


def read_kaldi_mapping(path: str | Path) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        parts = stripped.split(maxsplit=1)
        if len(parts) == 2:
            mapping[parts[0]] = parts[1]
        # 跳过不含分隔符的畸形行（不崩溃）
    return mapping


def sample_items(items: list[DatasetItem], fraction: float, seed: int) -> list[DatasetItem]:
    if not 0 < fraction <= 1:
        raise ValueError("fraction must be in (0, 1]")
    count = int(round(len(items) * fraction))
    shuffled = list(items)
    random.Random(seed).shuffle(shuffled)
    return sorted(shuffled[:count], key=lambda item: item.audio)


def quota_sample_by_label(
    items: list[DatasetItem],
    label_attr: str,
    quotas: dict[str, int],
    seed: int,
) -> list[DatasetItem]:
    grouped: dict[str, list[DatasetItem]] = {}
    for item in items:
        label = str(getattr(item, label_attr))
        grouped.setdefault(label, []).append(item)

    rng = random.Random(seed)
    sampled: list[DatasetItem] = []
    for label, quota in sorted(quotas.items()):
        group = list(grouped.get(label, []))
        if len(group) < quota:
            raise ValueError(f"not enough samples for {label}: need {quota}, got {len(group)}")
        rng.shuffle(group)
        sampled.extend(group[:quota])

    return sorted(sampled, key=lambda item: (str(getattr(item, label_attr)), item.speaker, item.audio))


def split_items(
    items: list[DatasetItem],
    valid_fraction: float,
    seed: int,
) -> tuple[list[DatasetItem], list[DatasetItem]]:
    """随机切分为 train/valid 两个集合（非分层）。"""
    if not 0 <= valid_fraction < 1:
        raise ValueError("valid_fraction must be in [0, 1)")
    shuffled = list(items)
    random.Random(seed).shuffle(shuffled)
    valid_count = int(round(len(shuffled) * valid_fraction))
    valid = sorted(shuffled[:valid_count], key=lambda item: item.audio)
    train = sorted(shuffled[valid_count:], key=lambda item: item.audio)
    return train, valid


def split_items_three_way(
    items: list[DatasetItem],
    valid_fraction: float,
    test_fraction: float,
    seed: int,
) -> tuple[list[DatasetItem], list[DatasetItem], list[DatasetItem]]:
    if not 0 <= valid_fraction < 1:
        raise ValueError("valid_fraction must be in [0, 1)")
    if not 0 <= test_fraction < 1:
        raise ValueError("test_fraction must be in [0, 1)")
    if valid_fraction + test_fraction >= 1:
        raise ValueError("valid_fraction + test_fraction must be < 1")

    shuffled = list(items)
    random.Random(seed).shuffle(shuffled)
    valid_count = int(round(len(shuffled) * valid_fraction))
    test_count = int(round(len(shuffled) * test_fraction))
    valid = sorted(shuffled[:valid_count], key=lambda item: item.audio)
    test = sorted(shuffled[valid_count:valid_count + test_count], key=lambda item: item.audio)
    train = sorted(shuffled[valid_count + test_count:], key=lambda item: item.audio)
    return train, valid, test


def to_manifest_rows(items: Iterable[DatasetItem]) -> list[ManifestRow]:
    return [
        ManifestRow(
            audio=item.audio,
            text=item.text,
            speaker=item.speaker,
            domain=item.domain,
            noise_level=item.noise_level,
            source=item.source,
        )
        for item in items
    ]


def dataset_summary(items: list[DatasetItem]) -> dict[str, object]:
    def count_by(attr: str) -> dict[str, int]:
        counts: dict[str, int] = {}
        for item in items:
            key = str(getattr(item, attr))
            counts[key] = counts.get(key, 0) + 1
        return dict(sorted(counts.items()))

    return {
        "total": len(items),
        "source": count_by("source"),
        "domain": count_by("domain"),
        "noise_level": count_by("noise_level"),
        "accent_label": count_by("accent_label"),
    }


def write_items_manifest(path: str | Path, items: list[DatasetItem]) -> None:
    write_manifest(path, to_manifest_rows(items))


def write_summary(path: str | Path, items: list[DatasetItem]) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(dataset_summary(items), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


# ═══════════════════════════════════════════════════════════════
# 子方言推导工具 (B2 fix)
# ═══════════════════════════════════════════════════════════════

def derive_subdialect_from_utt(
    utt_id: str,
    utt2spk: dict[str, str],
    spk2city: dict[str, str],
    city2subdialect: dict[str, str],
) -> str:
    """通过 utt→spk→city→subdialect 链条推导子方言标签。

    用于 Phase2 或官方 test 中缺少直接 subdialect 标签的语音。
    """
    spk = utt2spk.get(utt_id, "")
    if not spk:
        return "unknown"
    city = spk2city.get(spk, "")
    if not city:
        return "unknown"
    return city2subdialect.get(city, "unknown")


# ═══════════════════════════════════════════════════════════════
# AISHELL-1 builder
# ═══════════════════════════════════════════════════════════════

def build_aishell1_items(
    wav_root: str | Path,
    transcript_path: str | Path,
    split: str,
    source: str = "aishell1",
    domain: str = "general",
) -> list[DatasetItem]:
    transcripts = read_kaldi_mapping(transcript_path)
    split_root = Path(wav_root) / split
    items: list[DatasetItem] = []
    for wav_path in sorted(split_root.rglob("*.wav")):
        utt_id = wav_path.stem
        if utt_id not in transcripts:
            continue
        speaker = wav_path.parent.name
        items.append(
            DatasetItem(
                audio=str(wav_path),
                text=transcripts[utt_id],
                speaker=speaker,
                domain=domain,
                noise_level="clean",
                source=source,
                subset=split,
            )
        )
    return items


# ═══════════════════════════════════════════════════════════════
# KeSpeech Phase 1 builder (subdialect 直读)
# ═══════════════════════════════════════════════════════════════

def build_kespeech_items(
    metadata_dir: str | Path,
    source: str = "kespeech",
    domain: str = "accent",
) -> list[DatasetItem]:
    root = Path(metadata_dir)
    dataset_root = root.parent
    wav_scp = read_kaldi_mapping(root / "phase1.wav.scp")
    texts = read_kaldi_mapping(root / "phase1.text")
    utt2spk = read_kaldi_mapping(root / "utt2spk")
    utt2subdialect = read_kaldi_mapping(root / "phase1.utt2subdialect")

    items: list[DatasetItem] = []
    for utt_id, audio_path in sorted(wav_scp.items()):
        if utt_id not in texts:
            continue
        resolved_audio = Path(audio_path)
        if not resolved_audio.is_absolute():
            resolved_audio = dataset_root / resolved_audio
        items.append(
            DatasetItem(
                audio=str(resolved_audio),
                text=texts[utt_id],
                speaker=utt2spk.get(utt_id, "unknown"),
                domain=domain,
                noise_level="accent_clean",
                source=source,
                subset="kespeech_phase1",
                accent_label=utt2subdialect.get(utt_id, "unknown"),
            )
        )
    return items


# ═══════════════════════════════════════════════════════════════
# KeSpeech Phase 2 builder (B1 fix — 子方言通过 spk→city 推导)
# ═══════════════════════════════════════════════════════════════

def build_kespeech_phase2_items(
    metadata_dir: str | Path,
    source: str = "kespeech",
    domain: str = "accent",
    noise_only: bool = True,
) -> list[DatasetItem]:
    """从 Phase 2 元数据构建 DatasetItem 列表。

    子方言通过 utt→spk→city→subdialect 推导（无直接标签文件）。
    环境标签来自 phase2.utt2env，映射为 noise_level。
    """
    root = Path(metadata_dir)
    dataset_root = root.parent
    wav_scp = read_kaldi_mapping(root / "phase2.wav.scp")
    texts = read_kaldi_mapping(root / "phase2.text")
    utt2spk = read_kaldi_mapping(root / "utt2spk")
    utt2env = read_kaldi_mapping(root / "phase2.utt2env")
    spk2city = read_kaldi_mapping(root / "spk2city")
    city2sub = read_kaldi_mapping(root / "city2subdialect")

    items: list[DatasetItem] = []
    for utt_id, audio_path in sorted(wav_scp.items()):
        if utt_id not in texts:
            continue

        # 噪声过滤
        env = utt2env.get(utt_id, "clean")
        if noise_only and env != "noisy":
            continue

        resolved_audio = Path(audio_path)
        if not resolved_audio.is_absolute():
            resolved_audio = dataset_root / resolved_audio

        noise_level = "accent_noisy" if env == "noisy" else "accent_clean"
        sub = derive_subdialect_from_utt(utt_id, utt2spk, spk2city, city2sub)

        items.append(
            DatasetItem(
                audio=str(resolved_audio),
                text=texts[utt_id],
                speaker=utt2spk.get(utt_id, "unknown"),
                domain=domain,
                noise_level=noise_level,
                source=source,
                subset="kespeech_phase2",
                accent_label=sub,
            )
        )
    return items


# ═══════════════════════════════════════════════════════════════
# KeSpeech 官方 ASR 任务划分 builder (F1 fix)
# ═══════════════════════════════════════════════════════════════

def build_kespeech_task_split_items(
    task_asr_dir: str | Path,
    split_name: str,
    metadata_dir: str | Path,
    source: str = "kespeech",
    domain: str = "accent",
) -> list[DatasetItem]:
    """从 KeSpeech 官方 ASR 任务划分读取 dev 或 test 集。

    官方划分内置 utt2subdialect 文件，可直接读取子方言标签。
    音频路径相对 dataset_root 解析。
    """
    split_dir = Path(task_asr_dir) / split_name
    if not split_dir.is_dir():
        raise FileNotFoundError(f"Official KeSpeech split not found: {split_dir}")

    dataset_root = Path(metadata_dir).parent
    wav_scp = read_kaldi_mapping(split_dir / "wav.scp")
    texts = read_kaldi_mapping(split_dir / "text")
    utt2spk = read_kaldi_mapping(split_dir / "utt2spk")
    utt2sub = read_kaldi_mapping(split_dir / "utt2subdialect")

    # 推导 Phase2 语音的环境标签（phase2.utt2env 不存在于官方划分中，
    # 但全局 Metadata/phase2.utt2env 包含所有 Phase2 语音）
    utt2env: dict[str, str] = {}
    phase2_env_path = Path(metadata_dir) / "phase2.utt2env"
    if phase2_env_path.exists():
        utt2env = read_kaldi_mapping(phase2_env_path)

    items: list[DatasetItem] = []
    for utt_id, audio_path in sorted(wav_scp.items()):
        if utt_id not in texts:
            continue
        resolved_audio = Path(audio_path)
        if not resolved_audio.is_absolute():
            resolved_audio = dataset_root / resolved_audio

        # Phase2 语音使用环境标签，Phase1 标记为 accent_clean
        env = utt2env.get(utt_id, "")
        if env == "noisy":
            noise_level = "accent_noisy"
        elif env == "clean":
            noise_level = "accent_clean"
        else:
            noise_level = "accent_clean"  # Phase1 或者无标签

        items.append(
            DatasetItem(
                audio=str(resolved_audio),
                text=texts[utt_id],
                speaker=utt2spk.get(utt_id, "unknown"),
                domain=domain,
                noise_level=noise_level,
                source=source,
                subset=f"kespeech_{split_name}",
                accent_label=utt2sub.get(utt_id, "unknown"),
            )
        )
    return items


# ═══════════════════════════════════════════════════════════════
# 工业 TTS builder (E1 fix — 适配 industrial_voice/metadata.csv)
# ═══════════════════════════════════════════════════════════════

def build_industrial_tts_items(
    root: str | Path,
    metadata_csv: str | Path,
    audio_dir: str | Path,
    source: str = "industrial_tts",
    domain: str = "industrial",
) -> list[DatasetItem]:
    """从 MiniMax 生成的工业 TTS metadata.csv 构建 DatasetItem。

    适配格式: file_id, text, voice_id, speed, pitch, intensity, timbre, ...
    实际音频: {audio_dir}/{file_id}.mp3
    """
    root_path = Path(root)
    audio_path_base = Path(audio_dir)
    items: list[DatasetItem] = []
    with Path(metadata_csv).open("r", encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        for row in reader:
            file_id = row.get("file_id", "").strip()
            text = row.get("text", "").strip()
            voice_id = row.get("voice_id", "").strip() or "minimax_unknown"
            if not text or not file_id:
                continue
            # 推断扩展名（mp3 或 wav）
            audio_path = audio_path_base / f"{file_id}.mp3"
            if not audio_path.exists():
                audio_path = audio_path_base / f"{file_id}.wav"
            if not audio_path.exists():
                continue  # 跳过缺失音频的条目

            items.append(
                DatasetItem(
                    audio=str(audio_path),
                    text=text,
                    speaker=f"minimax_{voice_id}",
                    domain=domain,
                    noise_level="synthetic_clean",
                    source=source,
                    subset="industrial_tts",
                )
            )
    return items
