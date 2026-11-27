"""Audio conversion helpers backed by ffmpeg."""

from __future__ import annotations

import json
import subprocess
import wave
from contextlib import suppress
from pathlib import Path


def convert_to_wav(
    input_path: str | Path,
    output_path: str | Path,
    sample_rate: int = 16000,
) -> Path:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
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
            str(output),
        ],
        check=True,
    )
    return output


def probe_audio_seconds(input_path: str | Path) -> float:
    try:
        result = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "json",
                str(input_path),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        duration = float(json.loads(result.stdout)["format"]["duration"])
    except (FileNotFoundError, subprocess.CalledProcessError, KeyError, ValueError):
        duration = _probe_without_ffprobe(input_path)
    if duration <= 0:
        raise ValueError(f"audio duration must be positive: {input_path}")
    return duration


def _probe_without_ffprobe(input_path: str | Path) -> float:
    with suppress(wave.Error, EOFError):
        return _probe_wave_seconds(input_path)
    return _probe_soundfile_seconds(input_path)


def _probe_wave_seconds(input_path: str | Path) -> float:
    with wave.open(str(input_path), "rb") as file:
        frame_rate = file.getframerate()
        if frame_rate <= 0:
            raise ValueError(f"audio frame rate must be positive: {input_path}")
        return file.getnframes() / float(frame_rate)


def _probe_soundfile_seconds(input_path: str | Path) -> float:
    try:
        import soundfile as sf
    except ImportError as exc:
        return _probe_audioread_seconds(input_path)

    try:
        info = sf.info(str(input_path))
    except Exception:
        return _probe_audioread_seconds(input_path)
    duration = float(getattr(info, "duration", 0.0) or 0.0)
    if duration > 0:
        return duration
    frames = float(getattr(info, "frames", 0.0) or 0.0)
    samplerate = float(getattr(info, "samplerate", 0.0) or 0.0)
    if frames > 0 and samplerate > 0:
        return frames / samplerate
    with suppress(Exception):
        return _probe_audioread_seconds(input_path)
    raise ValueError(f"audio duration must be positive: {input_path}")


def _probe_audioread_seconds(input_path: str | Path) -> float:
    try:
        import audioread
    except ImportError as exc:
        raise ValueError(f"cannot probe audio duration without ffprobe: {input_path}") from exc

    with audioread.audio_open(str(input_path)) as audio_file:
        duration = float(getattr(audio_file, "duration", 0.0) or 0.0)
    if duration <= 0:
        raise ValueError(f"audio duration must be positive: {input_path}")
    return duration
