#!/usr/bin/env python3
"""Create augmented audio files and a labeled ASR manifest."""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from industrial_asr.audio.augment import (  # noqa: E402
    noise_mix,
    resample_augment,
    speed_augment,
    volume_augment,
)
from industrial_asr.data.manifest import ManifestRow, read_manifest, write_manifest  # noqa: E402


@dataclass(frozen=True)
class AugmentationJob:
    kind: str
    row: ManifestRow
    input_audio: Path
    output_path: Path
    tag: str
    args: tuple[Any, ...] = ()
    kwargs: dict[str, Any] | None = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Augment a labeled ASR manifest with ffmpeg-generated variants.",
    )
    parser.add_argument("--input-manifest", required=True)
    parser.add_argument("--output-manifest", required=True)
    parser.add_argument("--output-audio-dir", required=True)
    parser.add_argument("--config", default="configs/augment.yaml")
    return parser.parse_args()


def augment_manifest(
    input_manifest: str | Path,
    output_manifest: str | Path,
    output_audio_dir: str | Path,
    config: str | Path = "configs/augment.yaml",
) -> list[ManifestRow]:
    config_data = _read_config(config)
    input_rows = read_manifest(input_manifest)
    output_rows = list(input_rows)
    output_audio_root = Path(output_audio_dir)
    output_audio_root.mkdir(parents=True, exist_ok=True)

    noise_config = config_data.get("noise", {})
    if noise_config.get("enabled", False):
        noise_path = Path(noise_config["noise_audio"])
        if not noise_path.exists():
            raise FileNotFoundError(noise_path)
    else:
        noise_path = None

    jobs = _plan_augmentations(input_rows, output_audio_root, config_data, noise_path)
    for job in jobs:
        if job.kind == "speed":
            speed_augment(job.input_audio, job.output_path, *job.args)
        elif job.kind == "volume":
            volume_augment(job.input_audio, job.output_path, *job.args)
        elif job.kind == "resample":
            resample_augment(
                job.input_audio,
                job.output_path,
                *job.args,
                **(job.kwargs or {}),
            )
        elif job.kind == "noise":
            noise_mix(job.input_audio, *job.args)
        else:
            raise ValueError(f"Unknown augmentation kind: {job.kind}")
        append_row(output_rows, job.row, job.output_path, job.tag)

    write_manifest(output_manifest, output_rows)
    return output_rows


def _plan_augmentations(
    input_rows: list[ManifestRow],
    output_audio_root: Path,
    config_data: dict[str, Any],
    noise_path: Path | None,
) -> list[AugmentationJob]:
    planned_paths: dict[Path, Path] = {}
    jobs: list[AugmentationJob] = []

    for row in input_rows:
        input_audio = Path(row.audio)

        for speed in config_data.get("speed_values", []):
            speed_tag = _compact_number(speed)
            tag = f"speed_{speed_tag}"
            output_path = output_audio_root / f"{input_audio.stem}_speed_{speed_tag}.wav"
            _track_planned_output_path(planned_paths, output_path, input_audio)
            jobs.append(AugmentationJob("speed", row, input_audio, output_path, tag, (speed,)))

        for volume in config_data.get("volume_values", []):
            volume_tag = _compact_number(volume)
            tag = f"volume_{volume_tag}"
            output_path = output_audio_root / f"{input_audio.stem}_volume_{volume_tag}.wav"
            _track_planned_output_path(planned_paths, output_path, input_audio)
            jobs.append(
                AugmentationJob("volume", row, input_audio, output_path, tag, (volume,))
            )

        for sample_rate in config_data.get("resample_values", []):
            tag = f"sample_rate_{sample_rate}"
            output_path = output_audio_root / f"{input_audio.stem}_sr_{sample_rate}.wav"
            _track_planned_output_path(planned_paths, output_path, input_audio)
            jobs.append(
                AugmentationJob("resample", row, input_audio, output_path, tag, (sample_rate,))
            )

        for format_config in config_data.get("format_values", []):
            extension = _validate_format_extension(format_config["extension"])
            codec = format_config["codec"]
            sample_rate = format_config.get("sample_rate", 16000)
            tag = f"format_{extension}_{codec}"
            output_path = output_audio_root / f"{input_audio.stem}_format_{extension}.{extension}"
            _track_planned_output_path(planned_paths, output_path, input_audio)
            jobs.append(
                AugmentationJob(
                    "resample",
                    row,
                    input_audio,
                    output_path,
                    tag,
                    (sample_rate,),
                    {"codec": codec},
                )
            )

        if noise_path is not None:
            output_path = output_audio_root / f"{input_audio.stem}_factory_noise.wav"
            _track_planned_output_path(planned_paths, output_path, input_audio)
            jobs.append(
                AugmentationJob(
                    "noise",
                    row,
                    input_audio,
                    output_path,
                    "factory_noise",
                    (
                        noise_path,
                        output_path,
                        config_data.get("noise", {}).get("speech_volume", 1.0),
                        config_data.get("noise", {}).get("noise_volume", 0.25),
                    ),
                )
            )

    return jobs


def _track_planned_output_path(
    planned_paths: dict[Path, Path],
    output_path: Path,
    source_audio: Path,
) -> None:
    path_key = output_path.resolve(strict=False)
    if path_key in planned_paths:
        first_source = planned_paths[path_key]
        raise ValueError(
            "Duplicate augmented output path collision: "
            f"{output_path} would be created for both "
            f"{first_source} and {source_audio}"
        )
    planned_paths[path_key] = source_audio


def _validate_format_extension(extension: str) -> str:
    normalized = str(extension).lstrip(".")
    if "/" in normalized or "\\" in normalized or ".." in normalized:
        raise ValueError(
            "format_values.extension must not contain path separators or '..': "
            f"{extension}"
        )
    return normalized


def append_row(
    rows: list[ManifestRow],
    original: ManifestRow,
    audio_path: str | Path,
    noise_level: str,
) -> None:
    rows.append(
        ManifestRow(
            audio=str(audio_path),
            text=original.text,
            speaker=original.speaker,
            domain=original.domain,
            noise_level=noise_level,
            source=f"{original.source}_augmented",
        ).validate()
    )


def _read_config(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as file:
        data = yaml.safe_load(file)
    return data or {}


def _compact_number(value: float) -> str:
    return str(value).replace(".", "").replace("-", "minus_")


def main() -> None:
    args = parse_args()
    augment_manifest(
        input_manifest=args.input_manifest,
        output_manifest=args.output_manifest,
        output_audio_dir=args.output_audio_dir,
        config=args.config,
    )


if __name__ == "__main__":
    main()
