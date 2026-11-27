#!/usr/bin/env python3
"""Benchmark a faster-whisper model against a labeled manifest."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Sequence

from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from industrial_asr.audio.convert import probe_audio_seconds  # noqa: E402
from industrial_asr.data.manifest import read_manifest  # noqa: E402
from industrial_asr.inference.term_corrector import IndustrialTermCorrector  # noqa: E402

WhisperModel = None


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark a faster-whisper model.")
    parser.add_argument("--model-dir", required=True, help="Path to the faster-whisper model.")
    parser.add_argument("--manifest", required=True, help="Path to labeled manifest JSONL.")
    parser.add_argument("--output", required=True, help="Path to write benchmark JSONL.")
    parser.add_argument("--model-name", required=True, help="Model name recorded in output rows.")
    parser.add_argument("--device", default="cuda", help="Inference device.")
    parser.add_argument("--compute-type", default="int8", help="faster-whisper compute type.")
    parser.add_argument("--beam-size", type=int, default=5, help="Beam size for decoding.")
    parser.add_argument(
        "--no-postprocess",
        action="store_true",
        help="Disable industrial term post-processing.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    global WhisperModel
    if WhisperModel is None:
        from faster_whisper import WhisperModel as FasterWhisperModel

        WhisperModel = FasterWhisperModel

    model = WhisperModel(args.model_dir, device=args.device, compute_type=args.compute_type)
    corrector = None if args.no_postprocess else IndustrialTermCorrector.default()
    rows = read_manifest(args.manifest)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file:
        for row in tqdm(rows, desc="benchmark-faster-whisper"):
            started_at = time.perf_counter()
            segments, _info = model.transcribe(
                row.audio,
                language="zh",
                beam_size=args.beam_size,
            )
            raw_prediction = "".join(segment.text for segment in segments).strip()
            process_seconds = time.perf_counter() - started_at
            prediction = (
                raw_prediction
                if args.no_postprocess
                else corrector.correct(raw_prediction)
            )
            payload = {
                "audio": row.audio,
                "reference": row.text,
                "raw_prediction": raw_prediction,
                "prediction": prediction,
                "process_seconds": process_seconds,
                "audio_seconds": probe_audio_seconds(row.audio),
                "speaker": row.speaker,
                "domain": row.domain,
                "noise_level": row.noise_level,
                "source": row.source,
                "model_name": args.model_name,
                "postprocess": not args.no_postprocess,
            }
            file.write(json.dumps(payload, ensure_ascii=False))
            file.write("\n")


if __name__ == "__main__":
    main()
