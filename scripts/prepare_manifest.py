#!/usr/bin/env python3
"""Build a labeled ASR manifest from audio files and text transcripts."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from industrial_asr.data.manifest import ManifestRow, write_manifest


AUDIO_SUFFIXES = {".wav", ".mp3", ".ogg", ".flac", ".m4a"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create a JSONL manifest from paired audio and transcript files.",
    )
    parser.add_argument("--audio-dir", required=True)
    parser.add_argument("--transcript-dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--domain", default="industrial")
    parser.add_argument("--source", default="local")
    return parser.parse_args()


def build_manifest_rows(
    audio_dir: str | Path,
    transcript_dir: str | Path,
    domain: str,
    source: str,
) -> list[ManifestRow]:
    audio_root = Path(audio_dir)
    transcript_root = Path(transcript_dir)
    rows: list[ManifestRow] = []

    for audio_path in sorted(audio_root.iterdir()):
        if not audio_path.is_file() or audio_path.suffix.lower() not in AUDIO_SUFFIXES:
            continue

        transcript_path = transcript_root / f"{audio_path.stem}.txt"
        if not transcript_path.exists():
            raise FileNotFoundError(transcript_path)

        row = ManifestRow(
            audio=str(audio_path),
            text=transcript_path.read_text(encoding="utf-8").strip(),
            speaker="unknown",
            domain=domain,
            noise_level="clean",
            source=source,
        ).validate()
        rows.append(row)

    return rows


def main() -> None:
    args = parse_args()
    rows = build_manifest_rows(
        audio_dir=args.audio_dir,
        transcript_dir=args.transcript_dir,
        domain=args.domain,
        source=args.source,
    )
    write_manifest(args.output, rows)


if __name__ == "__main__":
    main()
