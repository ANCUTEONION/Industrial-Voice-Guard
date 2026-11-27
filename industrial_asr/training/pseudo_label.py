"""Generate teacher pseudo-label manifests from unlabeled audio rows."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from industrial_asr.data.manifest import (
    ManifestRow,
    read_unlabeled_manifest,
    write_manifest,
)
from industrial_asr.inference.transcribe_openai import OpenAIWhisperTranscriber


def generate_pseudo_labels(
    input_manifest: Path,
    output_manifest: Path,
    model_name: str,
    device: str,
    language: str,
    initial_prompt: str,
    terms_path: Path,
) -> None:
    """Transcribe an unlabeled manifest and write pseudo-labeled outputs."""
    output_manifest = Path(output_manifest)
    rows = read_unlabeled_manifest(input_manifest)
    transcriber = OpenAIWhisperTranscriber(
        model_name,
        device,
        language,
        initial_prompt,
        terms_path,
    )

    pseudo_rows: list[ManifestRow] = []
    metadata: list[dict[str, Any]] = []
    for row in rows:
        result = transcriber.transcribe(row.audio)
        pseudo_rows.append(
            ManifestRow(
                audio=row.audio,
                text=str(result["prediction"]),
                speaker=row.speaker,
                domain=row.domain,
                noise_level=row.noise_level,
                source=f"{row.source}_pseudo_{model_name}",
            ).validate()
        )
        metadata.append(
            {
                "audio": row.audio,
                "raw_prediction": result["raw_prediction"],
            }
        )

    write_manifest(output_manifest, pseudo_rows)
    metadata_path = output_manifest.with_suffix(".metadata.json")
    metadata_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
