"""Pre-decode FunASR manifest audio into reusable 16 kHz wav caches."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Literal

import numpy as np
import soundfile as sf
import yaml
from scipy.signal import resample_poly


TARGET_SAMPLE_RATE = 16000
CACHE_FORMAT_VERSION = 2
CacheCheckMode = Literal["full", "manifest", "metadata"]


@dataclass(frozen=True)
class CacheResult:
    cached_config: Path
    cached_train_manifest: Path
    cached_valid_manifest: Path
    metadata_path: Path
    created_audio_files: int
    reused_audio_files: int
    cache_hit: bool


def load_cache_metadata(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def cache_training_config(
    config_path: str | Path,
    cache_root: str | Path,
    cached_config_path: str | Path,
    progress: Callable[[str], None] | None = None,
    progress_interval: int = 100,
    cache_check_mode: CacheCheckMode = "full",
) -> CacheResult:
    config_path = Path(config_path)
    cache_root = Path(cache_root)
    cached_config_path = Path(cached_config_path)
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    train_manifest = Path(str(config["train_data_set_list"]))
    valid_manifest = Path(str(config["valid_data_set_list"]))

    manifest_fingerprint = _fingerprint_manifests([train_manifest, valid_manifest])
    metadata_path = cache_root / "metadata.json"
    cached_train_manifest = cache_root / "manifests" / "train.jsonl"
    cached_valid_manifest = cache_root / "manifests" / "valid.jsonl"

    cache_check_mode = _normalize_cache_check_mode(cache_check_mode)
    cache_hit, cache_metadata = _is_complete_cache(
        metadata_path=metadata_path,
        expected_fingerprint=manifest_fingerprint,
        cached_manifests=[("train", cached_train_manifest), ("valid", cached_valid_manifest)],
        cache_check_mode=cache_check_mode,
        progress=progress,
        progress_interval=progress_interval,
    )
    if cache_hit:
        created = 0
        reused = _cached_audio_count(cache_metadata, [cached_train_manifest, cached_valid_manifest])
        _emit(progress, f"cache hit: reused={reused} metadata={metadata_path}")
    else:
        created_train, reused_train = _cache_manifest(
            train_manifest,
            cached_train_manifest,
            cache_root / "audio" / "train",
            split="train",
            progress=progress,
            progress_interval=progress_interval,
        )
        created_valid, reused_valid = _cache_manifest(
            valid_manifest,
            cached_valid_manifest,
            cache_root / "audio" / "valid",
            split="valid",
            progress=progress,
            progress_interval=progress_interval,
        )
        created = created_train + created_valid
        reused = reused_train + reused_valid
        _write_metadata(
            metadata_path,
            {
                "complete": True,
                "cache_format_version": CACHE_FORMAT_VERSION,
                "source_config": str(config_path),
                "fingerprint": manifest_fingerprint,
                "target_sample_rate": TARGET_SAMPLE_RATE,
                "cached_train_manifest": str(cached_train_manifest),
                "cached_valid_manifest": str(cached_valid_manifest),
                "cached_train_rows": _count_manifest_rows(cached_train_manifest),
                "cached_valid_rows": _count_manifest_rows(cached_valid_manifest),
                "cached_audio_files": created + reused,
                "created_audio_files": created,
                "reused_audio_files": reused,
            },
        )

    cached_config_path.parent.mkdir(parents=True, exist_ok=True)
    cached_config = dict(config)
    cached_config.pop("is_training", None)
    cached_config["train_data_set_list"] = str(cached_train_manifest)
    cached_config["valid_data_set_list"] = str(cached_valid_manifest)
    cached_config_path.write_text(
        yaml.safe_dump(cached_config, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )

    return CacheResult(
        cached_config=cached_config_path,
        cached_train_manifest=cached_train_manifest,
        cached_valid_manifest=cached_valid_manifest,
        metadata_path=metadata_path,
        created_audio_files=created,
        reused_audio_files=reused,
        cache_hit=cache_hit,
    )


def _cache_manifest(
    source_manifest: Path,
    cached_manifest: Path,
    audio_dir: Path,
    split: str,
    progress: Callable[[str], None] | None = None,
    progress_interval: int = 100,
) -> tuple[int, int]:
    cached_manifest.parent.mkdir(parents=True, exist_ok=True)
    audio_dir.mkdir(parents=True, exist_ok=True)
    created = 0
    reused = 0
    output_rows: list[str] = []
    records = list(_iter_jsonl(source_manifest))
    total = len(records)
    interval = max(1, progress_interval)
    _emit(progress, f"cache {split}: start total={total} manifest={source_manifest}")
    for index, (line_number, record) in enumerate(records, start=1):
        source = _select_audio_source(record)
        cache_path = audio_dir / _cached_audio_name(record, source, split, line_number)
        if _valid_cached_audio(cache_path):
            reused += 1
        else:
            _write_cached_audio(source, cache_path)
            created += 1
        row = dict(record)
        row["source"] = str(cache_path)
        if "audio" in row:
            row["audio"] = str(cache_path)
        _normalize_text_fields(row)
        row["source_len"] = _source_len_from_wav(cache_path)
        output_rows.append(json.dumps(row, ensure_ascii=False))
        if index == total or index % interval == 0:
            _emit(
                progress,
                f"cache {split}: {index}/{total} created={created} reused={reused}",
            )
    cached_manifest.write_text("\n".join(output_rows) + ("\n" if output_rows else ""), encoding="utf-8")
    _emit(
        progress,
        f"cache {split}: complete total={total} created={created} reused={reused} output={cached_manifest}",
    )
    return created, reused


def _select_audio_source(record: dict[str, Any]) -> Path:
    source = Path(str(record["source"]))
    if source.exists():
        return source
    audio = record.get("audio")
    if audio is not None:
        audio_path = Path(str(audio))
        if audio_path.exists():
            return audio_path
    return source


def _emit(progress: Callable[[str], None] | None, message: str) -> None:
    if progress is not None:
        progress(message)


def _normalize_text_fields(row: dict[str, Any]) -> None:
    if "target" not in row:
        return
    target = _strip_leading_sentence_number(str(row["target"]))
    row["target"] = target
    if "reference_text" in row:
        row["reference_text"] = target
    row["target_len"] = len(re.sub(r"\s+", "", target))


def _strip_leading_sentence_number(text: str) -> str:
    normalized = re.sub(r"\s+", " ", text.strip())
    return re.sub(r"^[（(]?\d+[）).．、:：]\s*", "", normalized)


def _normalize_cache_check_mode(mode: str) -> CacheCheckMode:
    if mode not in {"full", "manifest", "metadata"}:
        raise ValueError(f"unsupported cache check mode: {mode}")
    return mode  # type: ignore[return-value]


def _iter_jsonl(path: Path):
    with path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            line = line.strip()
            if line:
                yield line_number, json.loads(line)


def _cached_audio_name(record: dict[str, Any], source: Path, split: str, line_number: int) -> str:
    key = str(record.get("key") or f"{split}-{line_number}")
    digest = hashlib.sha1(f"{split}\0{line_number}\0{key}\0{source}".encode("utf-8")).hexdigest()[:16]
    stem = "".join(char if char.isalnum() or char in "-_" else "_" for char in key)[:80]
    return f"{stem}-{digest}.wav"


def _write_cached_audio(source: Path, cache_path: Path) -> None:
    audio, sample_rate = _read_audio(source)
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    if sample_rate != TARGET_SAMPLE_RATE:
        gcd = math.gcd(sample_rate, TARGET_SAMPLE_RATE)
        audio = resample_poly(audio, TARGET_SAMPLE_RATE // gcd, sample_rate // gcd).astype("float32")
    tmp_path = cache_path.with_suffix(cache_path.suffix + ".tmp")
    sf.write(tmp_path, np.asarray(audio, dtype="float32"), TARGET_SAMPLE_RATE, format="WAV")
    tmp_path.replace(cache_path)


def _read_audio(source: Path) -> tuple[np.ndarray, int]:
    try:
        audio, sample_rate = sf.read(str(source), dtype="float32", always_2d=False)
        return np.asarray(audio, dtype="float32"), int(sample_rate)
    except Exception:
        return _read_audio_with_pyav(source)


def _read_audio_with_pyav(source: Path) -> tuple[np.ndarray, int]:
    import av

    container = av.open(str(source))
    arrays: list[np.ndarray] = []
    source_rate: int | None = None
    try:
        for frame in container.decode(audio=0):
            source_rate = int(frame.sample_rate)
            frame_array = frame.to_ndarray().astype("float32")
            if frame_array.ndim == 2:
                if frame_array.shape[0] <= 8 and frame_array.shape[0] <= frame_array.shape[1]:
                    frame_array = frame_array.mean(axis=0)
                else:
                    frame_array = frame_array.mean(axis=1)
            arrays.append(frame_array.reshape(-1))
    finally:
        container.close()
    if not arrays or source_rate is None:
        raise ValueError(f"no decodable audio stream found: {source}")
    return np.concatenate(arrays).astype("float32"), source_rate


def _valid_cached_audio(path: Path) -> bool:
    if not path.exists() or path.stat().st_size == 0:
        return False
    try:
        info = sf.info(str(path))
    except RuntimeError:
        return False
    return info.samplerate == TARGET_SAMPLE_RATE and info.frames > 0


def _source_len_from_wav(path: Path) -> int:
    info = sf.info(str(path))
    return max(1, int(math.ceil(info.frames / (TARGET_SAMPLE_RATE * 0.025))))


def _fingerprint_manifests(paths: list[Path]) -> str:
    digest = hashlib.sha256()
    for path in paths:
        digest.update(str(path).encode("utf-8"))
        digest.update(b"\0")
        stat = path.stat()
        digest.update(str(stat.st_size).encode("ascii"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def _is_complete_cache(
    metadata_path: Path,
    expected_fingerprint: str,
    cached_manifests: list[tuple[str, Path]],
    cache_check_mode: CacheCheckMode,
    progress: Callable[[str], None] | None = None,
    progress_interval: int = 100,
) -> tuple[bool, dict[str, Any] | None]:
    _emit(progress, f"cache check {cache_check_mode}: start metadata={metadata_path}")
    manifest_paths = [path for _, path in cached_manifests]
    if not metadata_path.exists():
        _emit(progress, f"cache check {cache_check_mode}: miss missing_metadata={metadata_path}")
        return False, None
    missing_manifests = [str(path) for path in manifest_paths if not path.exists()]
    if missing_manifests:
        _emit(progress, f"cache check {cache_check_mode}: miss missing_manifests={missing_manifests}")
        return False, None
    try:
        metadata = load_cache_metadata(metadata_path)
    except (json.JSONDecodeError, OSError):
        _emit(progress, f"cache check {cache_check_mode}: miss unreadable_metadata={metadata_path}")
        return False, None
    if metadata.get("fingerprint") != expected_fingerprint or metadata.get("complete") is not True:
        _emit(progress, f"cache check {cache_check_mode}: miss metadata_mismatch={metadata_path}")
        return False, metadata
    if metadata.get("cache_format_version") != CACHE_FORMAT_VERSION:
        _emit(progress, f"cache check {cache_check_mode}: miss cache_format_version={metadata_path}")
        return False, metadata
    if cache_check_mode == "metadata":
        _emit(progress, f"cache check metadata: complete hit=True manifests={len(cached_manifests)}")
        return True, metadata
    if cache_check_mode == "manifest":
        hit = all(
            _manifest_rows_readable(
                path,
                split=split,
                progress=progress,
                progress_interval=progress_interval,
            )
            for split, path in cached_manifests
        )
        _emit(progress, f"cache check manifest: complete hit={hit}")
        return hit, metadata
    hit = all(
        _manifest_audio_files_exist(
            path,
            split=split,
            progress=progress,
            progress_interval=progress_interval,
        )
        for split, path in cached_manifests
    )
    _emit(progress, f"cache check full: complete hit={hit}")
    return hit, metadata


def _manifest_rows_readable(
    path: Path,
    split: str,
    progress: Callable[[str], None] | None = None,
    progress_interval: int = 100,
) -> bool:
    total = _count_manifest_rows(path)
    interval = max(1, progress_interval)
    if total == 0:
        _emit(progress, f"cache check manifest {split}: 0/0")
        return True
    for index, (_, record) in enumerate(_iter_jsonl(path), start=1):
        if not record.get("source"):
            _emit(progress, f"cache check manifest {split}: missing_source index={index}")
            return False
        if index == total or index % interval == 0:
            _emit(progress, f"cache check manifest {split}: {index}/{total}")
    return True


def _manifest_audio_files_exist(
    path: Path,
    split: str,
    progress: Callable[[str], None] | None = None,
    progress_interval: int = 100,
) -> bool:
    total = _count_manifest_rows(path)
    interval = max(1, progress_interval)
    if total == 0:
        _emit(progress, f"cache check full {split}: 0/0")
        return True
    for index, (_, record) in enumerate(_iter_jsonl(path), start=1):
        if not _valid_cached_audio(Path(str(record["source"]))):
            _emit(progress, f"cache check full {split}: invalid_audio index={index}")
            return False
        if index == total or index % interval == 0:
            _emit(progress, f"cache check full {split}: {index}/{total}")
    return True


def _count_manifest_rows(path: Path) -> int:
    return sum(1 for _ in _iter_jsonl(path))


def _cached_audio_count(metadata: dict[str, Any] | None, cached_manifests: list[Path]) -> int:
    if metadata is not None:
        cached_audio_files = metadata.get("cached_audio_files")
        if isinstance(cached_audio_files, int):
            return cached_audio_files
        created = metadata.get("created_audio_files")
        reused = metadata.get("reused_audio_files")
        if isinstance(created, int) and isinstance(reused, int):
            return created + reused
    return sum(_count_manifest_rows(path) for path in cached_manifests)


def _write_metadata(path: Path, metadata: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp_path.replace(path)


def _format_result(result: CacheResult) -> str:
    return "\n".join(
        [
            f"cached_config: {result.cached_config}",
            f"cached_train_manifest: {result.cached_train_manifest}",
            f"cached_valid_manifest: {result.cached_valid_manifest}",
            f"metadata: {result.metadata_path}",
            f"cache_hit: {result.cache_hit}",
            f"created_audio_files: {result.created_audio_files}",
            f"reused_audio_files: {result.reused_audio_files}",
        ]
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Pre-cache FunASR train/valid manifest audio.")
    parser.add_argument("--config", required=True, help="FunASR training YAML, e.g. configs/funasr_training/sensevoice.yaml")
    parser.add_argument("--cache-root", required=True, help="Directory for cached wavs and cached manifests.")
    parser.add_argument("--cached-config", required=True, help="Output YAML that points to cached manifests.")
    parser.add_argument("--force", action="store_true", help="Remove an existing cache root before rebuilding.")
    parser.add_argument("--progress-interval", type=int, default=100, help="Print progress every N manifest rows.")
    parser.add_argument(
        "--cache-check-mode",
        choices=["full", "manifest", "metadata"],
        default="full",
        help="How strictly to validate an existing cache before reusing it.",
    )
    parser.add_argument("--quiet", action="store_true", help="Disable progress output; final summary is still printed.")
    args = parser.parse_args()

    cache_root = Path(args.cache_root)
    if args.force and cache_root.exists():
        shutil.rmtree(cache_root)
    result = cache_training_config(
        args.config,
        cache_root,
        args.cached_config,
        progress=None if args.quiet else print,
        progress_interval=args.progress_interval,
        cache_check_mode=args.cache_check_mode,
    )
    print(_format_result(result))


if __name__ == "__main__":
    main()
