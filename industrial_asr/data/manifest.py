"""Manifest rows and JSONL helpers for ASR datasets."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Iterable


@dataclass(frozen=True)
class ManifestRow:
    audio: str
    text: str
    speaker: str
    domain: str
    noise_level: str
    source: str

    def validate(self) -> "ManifestRow":
        _validate_audio_exists(self.audio)
        _validate_required_fields(
            {
                "text": self.text,
                "speaker": self.speaker,
                "domain": self.domain,
                "noise_level": self.noise_level,
                "source": self.source,
            }
        )
        return self


@dataclass(frozen=True)
class UnlabeledManifestRow:
    audio: str
    speaker: str
    domain: str
    noise_level: str
    source: str

    def validate(self) -> "UnlabeledManifestRow":
        _validate_audio_exists(self.audio)
        _validate_required_fields(
            {
                "speaker": self.speaker,
                "domain": self.domain,
                "noise_level": self.noise_level,
                "source": self.source,
            }
        )
        return self


def read_manifest(path: str | Path, validate_audio: bool = True) -> list[ManifestRow]:
    rows = [
        ManifestRow(**_dataclass_fields_only(record, ManifestRow))
        for record in _read_jsonl_records(path)
    ]
    for row in rows:
        if validate_audio:
            row.validate()
        else:
            _validate_required_fields(
                {
                    "text": row.text,
                    "speaker": row.speaker,
                    "domain": row.domain,
                    "noise_level": row.noise_level,
                    "source": row.source,
                }
            )
    return rows


def write_manifest(path: str | Path, rows: Iterable[ManifestRow]) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(asdict(row), ensure_ascii=False))
            file.write("\n")


def read_unlabeled_manifest(
    path: str | Path,
    validate_audio: bool = True,
) -> list[UnlabeledManifestRow]:
    rows = [
        UnlabeledManifestRow(**_dataclass_fields_only(record, UnlabeledManifestRow))
        for record in _read_jsonl_records(path)
    ]
    for row in rows:
        if validate_audio:
            row.validate()
        else:
            _validate_required_fields(
                {
                    "speaker": row.speaker,
                    "domain": row.domain,
                    "noise_level": row.noise_level,
                    "source": row.source,
                }
            )
    return rows


def _read_jsonl_records(path: str | Path) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    with Path(path).open("r", encoding="utf-8") as file:
        for line in file:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))
    return records


def _dataclass_fields_only(record: dict[str, object], row_type: type) -> dict[str, object]:
    allowed = {field.name for field in fields(row_type)}
    return {
        key: value
        for key, value in record.items()
        if key in allowed
    }


def _validate_audio_exists(audio: str) -> None:
    if not isinstance(audio, str) or not audio.strip() or not Path(audio).exists():
        raise FileNotFoundError(audio)


def _validate_required_fields(fields: dict[str, object]) -> None:
    for name, value in fields.items():
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name} must be non-empty")
