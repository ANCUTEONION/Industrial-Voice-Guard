"""Audio augmentation helpers backed by ffmpeg."""

from __future__ import annotations

import subprocess
from pathlib import Path


def speed_augment(input_path: str | Path, output_path: str | Path, speed: float) -> Path:
    if speed <= 0:
        raise ValueError("speed must be positive")
    output = _prepare_output(output_path)
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(input_path),
            "-filter:a",
            f"atempo={speed}",
            str(output),
        ],
        check=True,
    )
    return output


def volume_augment(
    input_path: str | Path,
    output_path: str | Path,
    volume: float,
) -> Path:
    output = _prepare_output(output_path)
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(input_path),
            "-filter:a",
            f"volume={volume}",
            str(output),
        ],
        check=True,
    )
    return output


def noise_mix(
    input_path: str | Path,
    noise_path: str | Path,
    output_path: str | Path,
    speech_volume: float,
    noise_volume: float,
) -> Path:
    output = _prepare_output(output_path)
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(input_path),
            "-i",
            str(noise_path),
            "-filter_complex",
            (
                f"[0:a]volume={speech_volume}[speech];"
                f"[1:a]volume={noise_volume}[noise];"
                "[speech][noise]amix=inputs=2:duration=first"
            ),
            str(output),
        ],
        check=True,
    )
    return output


def resample_augment(
    input_path: str | Path,
    output_path: str | Path,
    sample_rate: int,
    codec: str = "pcm_s16le",
) -> Path:
    output = _prepare_output(output_path)
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(input_path),
            "-ac",
            "1",
            "-ar",
            str(sample_rate),
            "-acodec",
            codec,
            str(output),
        ],
        check=True,
    )
    return output


def _prepare_output(output_path: str | Path) -> Path:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    return output
