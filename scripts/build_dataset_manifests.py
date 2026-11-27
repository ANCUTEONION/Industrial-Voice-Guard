#!/usr/bin/env python3
"""Build ASR dataset manifests from configured dataset roots.

用法:
  python scripts/build_dataset_manifests.py --config configs/datasets.yaml

输出:
  - voice_datasets/manifests/train.jsonl, valid.jsonl, test.jsonl
  - voice_datasets/manifests/kespeech_120k_train.jsonl 等分源 manifest
  - voice_datasets/reports/dataset_summary.json
  - voice_datasets/reports/rejected_items.jsonl
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from industrial_asr.data.dataset_builders import (
    DatasetItem,
    build_aishell1_items,
    build_industrial_tts_items,
    build_kespeech_items,
    build_kespeech_phase2_items,
    build_kespeech_task_split_items,
    quota_sample_by_label,
    sample_items,
    split_items_three_way,
    split_items,
    write_items_manifest,
    write_summary,
)
from industrial_asr.data.preprocess import filter_items


REPO_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build unified ASR training manifests.")
    parser.add_argument("--config", default="configs/datasets.yaml")
    return parser.parse_args()


def _preprocess_config(cfg: dict) -> dict:
    """返回预处理参数字典（YAML safe_load 已返回正确类型）。"""
    pp = cfg["preprocess"]
    return {
        "require_audio_exists": pp["require_audio_exists"],
        "probe_audio": pp["probe_audio"],
        "min_audio_seconds": pp["min_audio_seconds"],
        "max_audio_seconds": pp["max_audio_seconds"],
        "min_text_chars": pp["min_text_chars"],
        "max_text_chars": pp["max_text_chars"],
    }


def _resolve_path(value: str | Path, base_dir: Path = REPO_ROOT) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    return base_dir / path


def _resolve_config_paths(config: dict) -> dict:
    path_keys = {
        "paths": ["root", "manifests", "reports", "processed_audio"],
        "preprocess": ["reject_report"],
        "aishell1": ["archive_path", "extract_dir", "root", "transcript", "wav_root"],
        "kespeech": [
            "root",
            "metadata",
            "phase1_wav_scp",
            "phase1_text",
            "phase1_utt2subdialect",
            "phase2_wav_scp",
            "phase2_text",
            "phase2_utt2env",
            "utt2spk",
            "spk2city",
            "city2subdialect",
            "task_asr_dir",
        ],
        "industrial_tts": ["root", "audio_dir", "metadata_csv"],
        "combined": [
            "train_output",
            "valid_output",
            "test_output",
            "valid_accent_output",
            "valid_industrial_output",
            "test_accent_output",
            "test_industrial_output",
        ],
    }
    for section, keys in path_keys.items():
        values = config.get(section, {})
        for key in keys:
            if key in values and values[key]:
                values[key] = str(_resolve_path(values[key]))
    return config


def _require_path(path: str | Path, description: str) -> Path:
    resolved = Path(path)
    if not resolved.exists():
        raise FileNotFoundError(f"{description} not found: {resolved}")
    return resolved


def _validate_quota_sum(name: str, quotas: dict, target_count: int) -> None:
    quota_sum = sum(int(v) for v in quotas.values())
    if quota_sum != target_count:
        raise ValueError(f"{name} quotas sum ({quota_sum}) != target_count ({target_count})")


def _exclude_audio(items: list[DatasetItem], excluded_audio: set[str]) -> list[DatasetItem]:
    return [item for item in items if item.audio not in excluded_audio]


def _rebalance_quotas_by_availability(
    items: list[DatasetItem],
    label_attr: str,
    quotas: dict[str, int],
    target_count: int,
) -> dict[str, int]:
    availability = Counter(str(getattr(item, label_attr)) for item in items)
    adjusted = {label: min(int(quota), availability.get(label, 0)) for label, quota in quotas.items()}
    deficit = target_count - sum(adjusted.values())
    if deficit < 0:
        raise ValueError(f"quotas exceed target_count by {-deficit}")

    labels_with_surplus = [
        label for label in sorted(quotas) if availability.get(label, 0) > adjusted[label]
    ]
    while deficit > 0 and labels_with_surplus:
        progressed = False
        for label in list(labels_with_surplus):
            if availability[label] <= adjusted[label]:
                labels_with_surplus.remove(label)
                continue
            adjusted[label] += 1
            deficit -= 1
            progressed = True
            if deficit == 0:
                break
        if not progressed:
            break

    if deficit > 0:
        raise ValueError(
            f"not enough samples to satisfy target_count {target_count}; "
            f"short by {deficit}"
        )
    return adjusted


def _assert_disjoint_splits(
    train_items: list[DatasetItem],
    valid_items: list[DatasetItem],
    test_items: list[DatasetItem],
) -> None:
    split_audio = {
        "train": {item.audio for item in train_items},
        "valid": {item.audio for item in valid_items},
        "test": {item.audio for item in test_items},
    }
    for left, right in [("train", "valid"), ("train", "test"), ("valid", "test")]:
        overlap = split_audio[left] & split_audio[right]
        if overlap:
            sample = sorted(overlap)[:3]
            raise ValueError(
                f"manifest split overlap between {left} and {right}: "
                f"{len(overlap)} duplicated audio files, examples={sample}"
            )


def main() -> None:
    args = parse_args()
    config = yaml.safe_load(_resolve_path(args.config).read_text(encoding="utf-8"))
    config = _resolve_config_paths(config)
    seed = int(config["seed"])
    manifest_dir = Path(config["paths"]["manifests"])
    report_dir = Path(config["paths"]["reports"])
    manifest_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    pp = _preprocess_config(config)

    train_items: list[DatasetItem] = []
    valid_items: list[DatasetItem] = []
    test_items: list[DatasetItem] = []

    # ═══════════════════════════════════════════════════════════
    # AISHELL-1
    # ═══════════════════════════════════════════════════════════
    aishell = config["aishell1"]
    if aishell.get("enabled", False):
        _require_path(aishell["wav_root"], "AISHELL-1 wav root")
        _require_path(aishell["transcript"], "AISHELL-1 transcript")
        print("[AISHELL-1] 构建中...")
        # train: 50% 抽样
        aishell_train_all = build_aishell1_items(
            wav_root=aishell["wav_root"],
            transcript_path=aishell["transcript"],
            split=aishell["train_split"],
            source=aishell["source"],
            domain=aishell["domain"],
        )
        aishell_train = sample_items(
            aishell_train_all,
            fraction=float(aishell["train_sample_fraction"]),
            seed=seed,
        )
        # dev: 全量
        aishell_valid = build_aishell1_items(
            wav_root=aishell["wav_root"],
            transcript_path=aishell["transcript"],
            split=aishell["valid_split"],
            source=aishell["source"],
            domain=aishell["domain"],
        )
        # test: 全量 (A2 fix)
        aishell_test = build_aishell1_items(
            wav_root=aishell["wav_root"],
            transcript_path=aishell["transcript"],
            split=aishell.get("test_split", "test"),
            source=aishell["source"],
            domain=aishell["domain"],
        )
        train_items.extend(aishell_train)
        valid_items.extend(aishell_valid)
        test_items.extend(aishell_test)
        print(f"  train: {len(aishell_train)} (全量 {len(aishell_train_all)} 的 {float(aishell['train_sample_fraction'])*100:.0f}%)")
        print(f"  valid: {len(aishell_valid)}")
        print(f"  test:  {len(aishell_test)}")

    # ═══════════════════════════════════════════════════════════
    # KeSpeech
    # ═══════════════════════════════════════════════════════════
    kespeech = config["kespeech"]
    if kespeech.get("enabled", False):
        metadata_dir = kespeech["metadata"]
        _require_path(metadata_dir, "KeSpeech metadata directory")
        print("[KeSpeech] 构建中...")

        _validate_quota_sum(
            "Phase1",
            kespeech["quotas"],
            int(kespeech["phase1_target_count"]),
        )
        p2_quotas = kespeech.get("phase2_quotas", {})
        if p2_quotas:
            _validate_quota_sum(
                "Phase2",
                p2_quotas,
                int(kespeech["phase2_target_count"]),
            )

        # ── 官方 dev/test (F1 fix) ──
        task_asr = kespeech.get("task_asr_dir", "")
        kespeech_valid: list[DatasetItem] = []
        kespeech_test: list[DatasetItem] = []
        if task_asr:
            _require_path(task_asr, "KeSpeech official ASR task directory")
            for split_name in ["dev_phase1", "dev_phase2"]:
                split_items_dev = build_kespeech_task_split_items(
                    task_asr_dir=task_asr,
                    split_name=split_name,
                    metadata_dir=metadata_dir,
                    source=kespeech["source"],
                    domain=kespeech["domain"],
                )
                kespeech_valid.extend(split_items_dev)
            kespeech_test = build_kespeech_task_split_items(
                task_asr_dir=task_asr,
                split_name="test",
                metadata_dir=metadata_dir,
                source=kespeech["source"],
                domain=kespeech["domain"],
            )
            valid_items.extend(kespeech_valid)
            test_items.extend(kespeech_test)
            print(f"  official dev: {len(kespeech_valid)}")
            print(f"  official test: {len(kespeech_test)}")

        kespeech_eval_audio = {item.audio for item in kespeech_valid + kespeech_test}

        # ── Phase 1: 定额抽样 120K ──
        all_phase1 = build_kespeech_items(
            metadata_dir=metadata_dir,
            source=kespeech["source"],
            domain=kespeech["domain"],
        )
        all_phase1 = _exclude_audio(all_phase1, kespeech_eval_audio)
        phase1_sampled = quota_sample_by_label(
            all_phase1,
            label_attr="accent_label",
            quotas=_rebalance_quotas_by_availability(
                all_phase1,
                label_attr="accent_label",
                quotas={k: int(v) for k, v in kespeech["quotas"].items()},
                target_count=int(kespeech["phase1_target_count"]),
            ),
            seed=seed,
        )
        print(f"  Phase1: {len(phase1_sampled)}/{len(all_phase1)} 定额抽样")

        # ── Phase 2: noisy 定额抽样 40K (B1/B2 fix) ──
        phase2_sampled: list[DatasetItem] = []
        if kespeech.get("phase2_enabled", False):
            all_phase2 = build_kespeech_phase2_items(
                metadata_dir=metadata_dir,
                source=kespeech["source"],
                domain=kespeech["domain"],
                noise_only=bool(kespeech.get("phase2_noise_only", True)),
            )
            all_phase2 = _exclude_audio(all_phase2, kespeech_eval_audio)
            phase2_sampled = quota_sample_by_label(
                all_phase2,
                label_attr="accent_label",
                quotas=_rebalance_quotas_by_availability(
                    all_phase2,
                    label_attr="accent_label",
                    quotas={k: int(v) for k, v in kespeech.get("phase2_quotas", {}).items()},
                    target_count=int(kespeech["phase2_target_count"]),
                ),
                seed=seed,
            )
            print(f"  Phase2: {len(phase2_sampled)}/{len(all_phase2)} noisy 定额抽样")

        # Phase1 + Phase2 合并作为 KeSpeech 训练集
        kespeech_train = phase1_sampled + phase2_sampled
        train_items.extend(kespeech_train)

        write_summary(report_dir / "kespeech_subdialect_distribution.json", kespeech_train)

    # ═══════════════════════════════════════════════════════════
    # 工业 TTS (E1 fix)
    # ═══════════════════════════════════════════════════════════
    tts = config["industrial_tts"]
    if tts.get("enabled", False):
        _require_path(tts["metadata_csv"], "Industrial TTS metadata")
        _require_path(tts["audio_dir"], "Industrial TTS audio directory")
        print("[Industrial TTS] 构建中...")
        industrial_items = build_industrial_tts_items(
            root=tts["root"],
            metadata_csv=tts["metadata_csv"],
            audio_dir=tts["audio_dir"],
            source=tts["source"],
            domain=tts["domain"],
        )
        industrial_train, industrial_valid, industrial_test = split_items_three_way(
            industrial_items,
            valid_fraction=float(tts.get("valid_fraction", tts.get("test_fraction", 0.1))),
            test_fraction=float(tts.get("test_fraction", 0.1)),
            seed=seed,
        )
        train_items.extend(industrial_train)
        valid_items.extend(industrial_valid)
        test_items.extend(industrial_test)
        print(
            f"  train: {len(industrial_train)}, "
            f"valid: {len(industrial_valid)}, test: {len(industrial_test)}"
        )

    # ═══════════════════════════════════════════════════════════
    # 预处理 & 过滤
    # ═══════════════════════════════════════════════════════════
    print("[Preprocess] 过滤中...")
    reject_file = config["preprocess"]["reject_report"]
    # 首次运行清空所有 reject reports（避免追加模式累积）
    for rp in [Path(reject_file),
               report_dir / "rejected_valid_items.jsonl",
               report_dir / "rejected_test_items.jsonl"]:
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text("", encoding="utf-8")

    train_items = filter_items(
        train_items,
        reject_report=reject_file,
        **pp,
    )
    valid_items = filter_items(
        valid_items,
        reject_report=report_dir / "rejected_valid_items.jsonl",
        **pp,
    )
    test_items = filter_items(
        test_items,
        reject_report=report_dir / "rejected_test_items.jsonl",
        **pp,
    )
    _assert_disjoint_splits(train_items, valid_items, test_items)
    print(f"  train: {len(train_items)}  条 (过滤后)")
    print(f"  valid: {len(valid_items)}  条 (过滤后)")
    print(f"  test:  {len(test_items)}  条 (过滤后)")

    # ═══════════════════════════════════════════════════════════
    # 写出 manifest
    # ═══════════════════════════════════════════════════════════
    print("[Manifest] 写出中...")
    combined = config["combined"]

    # — 分源 manifest (数据驱动) —
    source_splits = {
        "aishell1": {"train": "aishell1_train_sampled", "valid": "aishell1_valid", "test": "aishell1_test"},
        "kespeech": {"train": "kespeech_train", "valid": "kespeech_valid", "test": "kespeech_test"},
        "industrial_tts": {"train": "industrial_tts_train", "test": "industrial_tts_test"},
    }
    split_pools = {"train": train_items, "valid": valid_items, "test": test_items}

    for source, splits in source_splits.items():
        for split_name, file_stem in splits.items():
            items = [i for i in split_pools[split_name] if i.source == source]
            write_items_manifest(manifest_dir / f"{file_stem}.jsonl", items)

    # — 合并 manifest —
    write_items_manifest(combined["train_output"], train_items)
    write_items_manifest(combined["valid_output"], valid_items)
    write_items_manifest(combined["test_output"], test_items)

    # — 维度专用 manifest —
    dimension_outputs = {
        "valid_accent": ("kespeech", valid_items),
        "valid_industrial": ("industrial_tts", valid_items),
        "test_accent": ("kespeech", test_items),
        "test_industrial": ("industrial_tts", test_items),
    }
    for key, (source, pool) in dimension_outputs.items():
        default_path = manifest_dir / f"{key}.jsonl"
        write_items_manifest(
            combined.get(f"{key}_output", str(default_path)),
            [i for i in pool if i.source == source],
        )

    # — 统计报告 —
    write_summary(report_dir / "dataset_summary.json", train_items + valid_items + test_items)

    # ═══════════════════════════════════════════════════════════
    # 汇总
    # ═══════════════════════════════════════════════════════════
    print()
    print("=" * 60)
    print("  数据集 Manifest 构建完成")
    print("=" * 60)
    print(f"  train: {len(train_items)}  条 → {combined['train_output']}")
    print(f"  valid: {len(valid_items)}  条 → {combined['valid_output']}")
    print(f"  test:  {len(test_items)}  条 → {combined['test_output']}")
    print(f"  报告:   {report_dir / 'dataset_summary.json'}")
    print(f"  拒绝:   {reject_file}")
    print("=" * 60)


if __name__ == "__main__":
    main()
