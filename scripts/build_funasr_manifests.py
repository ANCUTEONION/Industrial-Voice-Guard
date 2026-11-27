"""Build FunASR-native manifests for SenseVoice and Paraformer training."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
import sys
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from industrial_asr.data.dataset_builders import (
    DatasetItem,
    build_kespeech_items,
    build_kespeech_phase2_items,
    quota_sample_by_label,
)
from industrial_asr.data.manifest import read_manifest


@dataclass(frozen=True)
class FunASRItem:
    audio: str
    text: str
    speaker: str
    domain: str
    noise_level: str
    source_dataset: str
    accent_label: str = ""
    subset: str = ""
    canonical_text_id: str = ""
    sample_weight: float = 1.0
    source_len: int = 1


def _resolve_path(path: str | Path) -> Path:
    path = Path(path)
    if path.is_absolute():
        return path
    return REPO_ROOT / path


def _clean_text(text: str) -> str:
    normalized = re.sub(r"\s+", " ", text.strip())
    return re.sub(r"^[（(]?\d+[）).．、:：]\s*", "", normalized)


def _target_len(text: str) -> int:
    return len(re.sub(r"\s+", "", text))


def _canonical_text_id(text: str) -> str:
    normalized = text.strip()
    normalized = re.sub(r"^[（(]?\d+[）).．、:：]\s*", "", normalized)
    normalized = re.sub(r"\s+", "", normalized)
    digest = hashlib.sha1(normalized.encode("utf-8")).hexdigest()[:12]
    return f"industrial:{digest}"


def _estimate_source_len(audio: str | Path) -> int:
    path = Path(audio)
    try:
        # FunASR uses source_len for filtering and batch sampling. File-size based
        # buckets are cheap and deterministic for both wav and mp3 manifests.
        return max(1, path.stat().st_size // 3200)
    except OSError:
        return 1


def _item_from_dataset_item(item: DatasetItem, source_dataset: str | None = None) -> FunASRItem:
    subset = item.subset or source_dataset or item.source
    return FunASRItem(
        audio=item.audio,
        text=_clean_text(item.text),
        speaker=f"{item.source}:{item.speaker}",
        domain=item.domain,
        noise_level=item.noise_level,
        source_dataset=source_dataset or item.source,
        accent_label=item.accent_label,
        subset=subset,
        canonical_text_id=Path(item.audio).stem,
        sample_weight=1.0,
        source_len=_estimate_source_len(item.audio),
    )


def to_funasr_record(item: FunASRItem, sensevoice: bool = True) -> dict[str, object]:
    target = _clean_text(item.text)
    basename = Path(item.audio).name
    key_parts = [
        item.source_dataset,
        item.subset or "default",
        item.speaker,
        item.canonical_text_id or _canonical_text_id(item.text),
        basename,
    ]
    record: dict[str, object] = {
        "key": ":".join(str(part) for part in key_parts if str(part)),
        "source": item.audio,
        "target": target,
        "source_len": item.source_len,
        "target_len": _target_len(target),
        "speaker": item.speaker,
        "domain": item.domain,
        "noise_level": item.noise_level,
        "source_dataset": item.source_dataset,
        "accent_label": item.accent_label,
        "subset": item.subset,
        "canonical_text_id": item.canonical_text_id,
        "sample_weight": item.sample_weight,
        "audio": item.audio,
        "reference_text": target,
    }
    if sensevoice:
        record.update(
            {
                "prompt": "<|ASR|>",
                "text_language": "<|zh|>",
                "with_or_wo_itn": "<|withitn|>",
            }
        )
    return record


def build_kespeech_candidates_from_metadata(metadata_dir: str | Path) -> tuple[list[FunASRItem], list[FunASRItem]]:
    phase1 = [
        _item_from_dataset_item(item, "kespeech")
        for item in build_kespeech_items(metadata_dir=metadata_dir, source="kespeech", domain="accent")
    ]
    phase2 = [
        _item_from_dataset_item(item, "kespeech")
        for item in build_kespeech_phase2_items(
            metadata_dir=metadata_dir,
            source="kespeech",
            domain="accent",
            noise_only=False,
        )
    ]
    return phase1, phase2


def _sample_quota(items: list[FunASRItem], quotas: dict[str, int], seed: int) -> list[FunASRItem]:
    as_dataset_items = [
        DatasetItem(
            audio=item.audio,
            text=item.text,
            speaker=item.speaker,
            domain=item.domain,
            noise_level=item.noise_level,
            source=item.source_dataset,
            subset=item.subset,
            accent_label=item.accent_label,
        )
        for item in items
    ]
    sampled = quota_sample_by_label(as_dataset_items, "accent_label", quotas, seed)
    sampled_audio = {item.audio for item in sampled}
    return [item for item in items if item.audio in sampled_audio]


def _sample_count(items: list[FunASRItem], count: int, seed: int) -> list[FunASRItem]:
    if count >= len(items):
        return sorted(items, key=lambda item: item.audio)
    shuffled = list(items)
    random.Random(seed).shuffle(shuffled)
    return sorted(shuffled[:count], key=lambda item: item.audio)


def _sample_phase2_ratio(items: list[FunASRItem], count: int, clean_ratio: float, seed: int) -> list[FunASRItem]:
    clean = [item for item in items if item.noise_level == "accent_clean"]
    noisy = [item for item in items if item.noise_level != "accent_clean"]
    clean_count = min(round(count * clean_ratio), len(clean))
    noisy_count = min(count - clean_count, len(noisy))
    selected = _sample_count(clean, clean_count, seed) + _sample_count(noisy, noisy_count, seed + 1)
    if len(selected) < count:
        remaining = [item for item in items if item not in selected]
        selected.extend(_sample_count(remaining, count - len(selected), seed + 2))
    return sorted(selected, key=lambda item: item.audio)


def _sample_phase2_by_quota_and_noise_ratio(
    items: list[FunASRItem],
    quotas: dict[str, int],
    clean_ratio: float,
    seed: int,
) -> list[FunASRItem]:
    grouped: dict[str, list[FunASRItem]] = defaultdict(list)
    for item in items:
        grouped[item.accent_label].append(item)

    sampled: list[FunASRItem] = []
    for offset, (label, quota) in enumerate(sorted(quotas.items())):
        group = grouped.get(label, [])
        if len(group) < quota:
            raise ValueError(f"not enough Phase2 samples for {label}: need {quota}, got {len(group)}")
        clean = [item for item in group if item.noise_level == "accent_clean"]
        noisy = [item for item in group if item.noise_level != "accent_clean"]
        clean_count = min(round(quota * clean_ratio), len(clean))
        noisy_count = min(quota - clean_count, len(noisy))
        selected = _sample_count(clean, clean_count, seed + offset * 3)
        selected += _sample_count(noisy, noisy_count, seed + offset * 3 + 1)
        if len(selected) < quota:
            selected_audio = {item.audio for item in selected}
            remaining = [item for item in group if item.audio not in selected_audio]
            selected += _sample_count(remaining, quota - len(selected), seed + offset * 3 + 2)
        sampled.extend(selected)
    return sorted(sampled, key=lambda item: item.audio)


def split_speakers_by_ratio(
    items: list[FunASRItem],
    ratios: tuple[float, float, float] = (0.7, 0.2, 0.1),
    seed: int = 2026,
) -> tuple[list[FunASRItem], list[FunASRItem], list[FunASRItem]]:
    if not items:
        return [], [], []
    names = ["train", "valid", "test"]
    total = len(items)
    targets = {name: round(total * ratio) for name, ratio in zip(names, ratios)}
    targets["train"] += total - sum(targets.values())
    groups: dict[str, list[FunASRItem]] = defaultdict(list)
    for item in items:
        groups[item.speaker].append(item)
    speakers = list(groups)
    random.Random(seed).shuffle(speakers)
    splits = {name: [] for name in names}
    for speaker in speakers:
        group = groups[speaker]
        best = max(names, key=lambda name: (targets[name] - len(splits[name])) / max(targets[name], 1))
        splits[best].extend(group)
    return (
        sorted(splits["train"], key=lambda item: item.audio),
        sorted(splits["valid"], key=lambda item: item.audio),
        sorted(splits["test"], key=lambda item: item.audio),
    )


def allocate_industrial_text_disjoint(
    items: list[FunASRItem],
    test_fraction: float,
    valid_fraction: float,
    seed: int,
) -> tuple[list[FunASRItem], list[FunASRItem], list[FunASRItem]]:
    groups: dict[str, list[FunASRItem]] = defaultdict(list)
    for item in items:
        groups[item.canonical_text_id or _canonical_text_id(item.text)].append(item)
    text_ids = sorted(groups)
    random.Random(seed).shuffle(text_ids)
    test_count = max(1, round(len(text_ids) * test_fraction)) if text_ids else 0
    valid_count = max(1, round(len(text_ids) * valid_fraction)) if len(text_ids) - test_count > 0 else 0
    test_ids = set(text_ids[:test_count])
    valid_ids = set(text_ids[test_count:test_count + valid_count])
    train_ids = set(text_ids[test_count + valid_count:])
    train = [item for text_id in train_ids for item in groups[text_id]]
    valid = [item for text_id in valid_ids for item in groups[text_id]]
    test = [item for text_id in test_ids for item in groups[text_id]]
    return (
        sorted(train, key=lambda item: item.audio),
        sorted(valid, key=lambda item: item.audio),
        sorted(test, key=lambda item: item.audio),
    )


def build_batch_mix_plan(
    batch_size: int,
    mix: dict[str, float] | None = None,
) -> dict[str, int]:
    mix = mix or {
        "general": 0.40,
        "accent": 0.40,
        "industrial_tts": 0.10,
        "industrial_real_augmented": 0.10,
    }
    raw = {key: batch_size * value for key, value in mix.items()}
    plan = {key: int(value) for key, value in raw.items()}
    remainder = batch_size - sum(plan.values())
    for key, _ in sorted(raw.items(), key=lambda pair: pair[1] - int(pair[1]), reverse=True):
        if remainder <= 0:
            break
        plan[key] += 1
        remainder -= 1
    return plan


def _load_aishell_items(manifest: str | Path, count: int, seed: int) -> list[FunASRItem]:
    rows = read_manifest(manifest, validate_audio=False)
    items = [
        FunASRItem(
            audio=row.audio,
            text=_clean_text(row.text),
            speaker=f"aishell1:{row.speaker}",
            domain="general",
            noise_level=row.noise_level,
            source_dataset="aishell1",
            subset="aishell_train",
            canonical_text_id=Path(row.audio).stem,
            source_len=_estimate_source_len(row.audio),
        )
        for row in rows
    ]
    return _sample_count(items, count, seed)


def _load_minimax_items(metadata_csv: str | Path, audio_dir: str | Path) -> list[FunASRItem]:
    items: list[FunASRItem] = []
    with Path(metadata_csv).open(encoding="utf-8") as file:
        for row in csv.DictReader(file):
            if row.get("status") != "ok":
                continue
            audio = Path(audio_dir) / f"{row['file_id']}.mp3"
            voice = row.get("voice_id") or row.get("voice_label") or "unknown"
            text = _clean_text(row["text"])
            items.append(
                FunASRItem(
                    audio=str(audio),
                    text=text,
                    speaker=f"tts:{voice}",
                    domain="industrial",
                    noise_level=row.get("tag") or "synthetic",
                    source_dataset="industrial_tts",
                    accent_label="",
                    subset="minimax",
                    canonical_text_id=_canonical_text_id(text),
                    sample_weight=8.0,
                    source_len=_estimate_source_len(audio),
                )
            )
    return sorted(items, key=lambda item: item.audio)


def _load_tts_500_items(metadata_csv: str | Path, audio_dir: str | Path) -> list[FunASRItem]:
    items: list[FunASRItem] = []
    with Path(metadata_csv).open(encoding="utf-8") as file:
        for row in csv.DictReader(file):
            if row.get("status") != "ok":
                continue
            audio = Path(audio_dir) / f"{row['file_id']}.wav"
            if not audio.exists():
                audio = Path(audio_dir) / f"{row['file_id']}.mp3"
            text = _clean_text(row["text"])
            voice = row.get("voice_id") or row.get("voice_label") or "unknown"
            items.append(
                FunASRItem(
                    audio=str(audio),
                    text=text,
                    speaker=f"tts:{voice}",
                    domain="industrial",
                    noise_level=row.get("tag") or "synthetic",
                    source_dataset="tts_500",
                    subset="tts_500",
                    canonical_text_id=_canonical_text_id(text),
                    sample_weight=8.0,
                    source_len=_estimate_source_len(audio),
                )
            )
    return sorted(items, key=lambda item: item.audio)


def _load_augmented_items(metadata_jsonl: str | Path) -> tuple[list[FunASRItem], list[FunASRItem]]:
    human: list[FunASRItem] = []
    clean_ref: list[FunASRItem] = []
    with Path(metadata_jsonl).open(encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue
            row = json.loads(line)
            speaker = str(row["speaker"])
            text = _clean_text(row["text"])
            item = FunASRItem(
                audio=row["audio"],
                text=text,
                speaker=f"industrial_real:{speaker}",
                domain="industrial",
                noise_level=row.get("noise_level", "unknown"),
                source_dataset="sample_augmented",
                subset="clean_ref" if speaker.startswith("clean_") else "human_augmented",
                canonical_text_id=_canonical_text_id(text),
                sample_weight=12.0,
                source_len=_estimate_source_len(row["audio"]),
            )
            if speaker.startswith("clean_"):
                clean_ref.append(item)
            else:
                human.append(item)
    return sorted(human, key=lambda item: item.audio), sorted(clean_ref, key=lambda item: item.audio)


def write_funasr_manifests(
    output_dir: str | Path,
    splits: dict[str, list[FunASRItem]],
) -> dict[str, Path]:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    for split_name, items in splits.items():
        for model_name, sensevoice in [("sensevoice", True), ("paraformer", False)]:
            path = output / f"{model_name}_{split_name}.jsonl"
            with path.open("w", encoding="utf-8") as file:
                for item in items:
                    file.write(json.dumps(to_funasr_record(item, sensevoice=sensevoice), ensure_ascii=False))
                    file.write("\n")
            paths[f"{model_name}_{split_name}"] = path
    return paths


def _summary(splits: dict[str, list[FunASRItem]], batch_plan: dict[str, int]) -> dict[str, object]:
    output: dict[str, object] = {"batch_mix_plan": batch_plan, "splits": {}}
    for split_name, items in splits.items():
        output["splits"][split_name] = {
            "count": len(items),
            "source_dataset": dict(Counter(item.source_dataset for item in items)),
            "domain": dict(Counter(item.domain for item in items)),
            "noise_level": dict(Counter(item.noise_level for item in items)),
            "accent_label": dict(Counter(item.accent_label for item in items if item.accent_label)),
            "canonical_text_count": len({item.canonical_text_id for item in items}),
            "speaker_count": len({item.speaker for item in items}),
        }
    return output


def _write_reports(output_dir: str | Path, splits: dict[str, list[FunASRItem]], batch_plan: dict[str, int]) -> None:
    report_dir = Path(output_dir) / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "split_summary.json").write_text(
        json.dumps(_summary(splits, batch_plan), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    speaker_allocation = {
        split: sorted({item.speaker for item in items})
        for split, items in splits.items()
    }
    (report_dir / "speaker_allocation.json").write_text(
        json.dumps(speaker_allocation, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    industrial = {
        split: [asdict(item) for item in items if item.domain == "industrial"]
        for split, items in splits.items()
    }
    (report_dir / "industrial_allocation.json").write_text(
        json.dumps(industrial, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def build_from_config(config_path: str | Path) -> dict[str, Path]:
    config = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    seed = int(config.get("seed", 2026))
    output_dir = _resolve_path(config["paths"]["output_dir"])

    aishell = _load_aishell_items(
        _resolve_path(config["aishell1"]["manifest"]),
        int(config["aishell1"]["target_count"]),
        seed,
    )
    aishell_train, aishell_valid, aishell_test = split_speakers_by_ratio(aishell, seed=seed)

    phase1, phase2 = build_kespeech_candidates_from_metadata(_resolve_path(config["kespeech"]["metadata_dir"]))
    phase1_sampled = _sample_quota(
        phase1,
        {key: int(value) for key, value in config["kespeech"]["phase1_quotas"].items()},
        seed,
    )
    phase2_sampled = _sample_phase2_by_quota_and_noise_ratio(
        phase2,
        {key: int(value) for key, value in config["kespeech"]["phase2_quotas"].items()},
        float(config["kespeech"].get("phase2_clean_ratio", 0.3)),
        seed,
    )
    kespeech = phase1_sampled + phase2_sampled
    kespeech_train, kespeech_valid, kespeech_test = split_speakers_by_ratio(kespeech, seed=seed)

    industrial_config = config["industrial"]
    minimax = _load_minimax_items(
        _resolve_path(industrial_config["minimax_metadata"]),
        _resolve_path(industrial_config["minimax_audio_dir"]),
    )
    tts_500 = _load_tts_500_items(
        _resolve_path(industrial_config["tts_500_metadata"]),
        _resolve_path(industrial_config["tts_500_audio_dir"]),
    )
    human, clean_ref = _load_augmented_items(_resolve_path(industrial_config["augmented_metadata"]))
    industrial_train, industrial_valid, industrial_test = allocate_industrial_text_disjoint(
        minimax + tts_500 + human + clean_ref,
        test_fraction=float(industrial_config.get("text_disjoint_test_fraction", 0.2)),
        valid_fraction=float(industrial_config.get("text_disjoint_valid_fraction", 0.2)),
        seed=seed,
    )

    splits = {
        "train": aishell_train + kespeech_train + industrial_train,
        "valid": aishell_valid + kespeech_valid + industrial_valid,
        "test": aishell_test + kespeech_test + industrial_test,
    }
    batch_plan = build_batch_mix_plan(
        int(config["training_sampling"].get("batch_size", 32)),
        {key: float(value) for key, value in config["training_sampling"]["domain_mix"].items()},
    )
    outputs = write_funasr_manifests(output_dir, splits)
    _write_reports(output_dir, splits, batch_plan)
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(description="Build FunASR-native ASR manifests.")
    parser.add_argument("--config", default="configs/datasets_funasr.yaml")
    args = parser.parse_args()
    outputs = build_from_config(args.config)
    for name, path in sorted(outputs.items()):
        print(f"{name}: {path}")


if __name__ == "__main__":
    main()
