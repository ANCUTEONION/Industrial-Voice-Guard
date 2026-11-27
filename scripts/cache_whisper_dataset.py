#!/usr/bin/env python3
"""Prewarm Whisper lazy preprocessing caches for train/valid manifests."""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import yaml
from transformers import WhisperProcessor

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from industrial_asr.training import train_lora  # noqa: E402


@dataclass(frozen=True)
class CacheStats:
    split: str
    manifest: str
    cache_dir: str
    processed: int
    created: int
    reused: int


def cache_training_config(
    config_path: str | Path,
    splits: Iterable[str] = ("train", "valid"),
    limit: int | None = None,
    progress_interval: int = 100,
) -> dict[str, CacheStats]:
    config = _load_config(config_path)
    processor = WhisperProcessor.from_pretrained(
        config["model_name_or_path"],
        language=config["language"],
        task=config["task"],
    )

    results: dict[str, CacheStats] = {}
    for split in splits:
        results[split] = _cache_split(
            split=split,
            config=config,
            processor=processor,
            limit=limit,
            progress_interval=progress_interval,
        )
    return results


def _load_config(config_path: str | Path) -> dict:
    with Path(config_path).open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)
    if not isinstance(config, dict):
        raise ValueError("training config must be a YAML mapping")
    return config


def _cache_split(
    split: str,
    config: dict,
    processor,
    limit: int | None,
    progress_interval: int,
) -> CacheStats:
    manifest_key = f"{split}_manifest"
    cache_key = f"preprocessed_{split}_cache_dir"
    if manifest_key not in config:
        raise KeyError(f"missing config key: {manifest_key}")
    if not config.get(cache_key):
        raise KeyError(f"missing config key: {cache_key}")

    manifest = str(config[manifest_key])
    cache_dir = str(config[cache_key])
    raw_dataset = train_lora.manifest_to_dataset(manifest)
    cached_dataset = train_lora._prepare_or_load_dataset(
        dataset=raw_dataset,
        prepare=None,
        cache_dir=cache_dir,
        map_kwargs={},
        processor=processor,
        cache_mode="lazy",
    )

    total = len(cached_dataset)
    if limit is not None:
        total = min(total, limit)

    processed = 0
    created = 0
    reused = 0
    for index in range(total):
        cache_path = _cache_path_for(cached_dataset, raw_dataset[index])
        was_cached = cache_path.exists() if cache_path is not None else False
        cached_dataset[index]
        is_cached = cache_path.exists() if cache_path is not None else False
        processed += 1
        if was_cached:
            reused += 1
        elif is_cached:
            created += 1
        if progress_interval > 0 and processed % progress_interval == 0:
            print(
                f"cache {split}: {processed}/{total} "
                f"created={created} reused={reused}",
                flush=True,
            )

    print(
        f"cache {split}: complete processed={processed} "
        f"created={created} reused={reused} cache_dir={cache_dir}",
        flush=True,
    )
    return CacheStats(
        split=split,
        manifest=manifest,
        cache_dir=cache_dir,
        processed=processed,
        created=created,
        reused=reused,
    )


def _cache_path_for(cached_dataset, row) -> Path | None:
    cache_path = getattr(cached_dataset, "_cache_path", None)
    if not callable(cache_path):
        return None
    return cache_path(row)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prewarm Whisper train/valid lazy preprocessing caches.",
    )
    parser.add_argument("--config", default="configs/train_medium_lora_funasr.yaml")
    parser.add_argument(
        "--split",
        action="append",
        choices=("train", "valid"),
        help="Split to cache. Repeat for multiple splits. Defaults to train and valid.",
    )
    parser.add_argument("--limit", type=int, default=None, help="Optional sample limit for smoke tests.")
    parser.add_argument("--progress-interval", type=int, default=100)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    splits = tuple(args.split) if args.split else ("train", "valid")
    results = cache_training_config(
        args.config,
        splits=splits,
        limit=args.limit,
        progress_interval=args.progress_interval,
    )
    for split, stats in results.items():
        print(
            f"{split}: processed={stats.processed} "
            f"created={stats.created} reused={stats.reused} "
            f"cache_dir={stats.cache_dir}",
            flush=True,
        )


if __name__ == "__main__":
    main()
