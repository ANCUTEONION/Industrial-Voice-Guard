import json

import pytest

from industrial_asr.data.manifest import (
    ManifestRow,
    UnlabeledManifestRow,
    read_manifest,
    read_unlabeled_manifest,
    write_manifest,
)


def test_missing_audio_raises_file_not_found():
    row = ManifestRow(
        audio="missing.wav",
        text="transcript",
        speaker="speaker-1",
        domain="industrial",
        noise_level="clean",
        source="unit-test",
    )

    with pytest.raises(FileNotFoundError):
        row.validate()


def test_manifest_round_trip_preserves_audio_and_text(tmp_path):
    audio_path = tmp_path / "sample.wav"
    audio_path.write_bytes(b"")
    row = ManifestRow(
        audio=str(audio_path),
        text="hello world",
        speaker="speaker-1",
        domain="industrial",
        noise_level="clean",
        source="unit-test",
    )
    manifest_path = tmp_path / "nested" / "manifest.jsonl"

    write_manifest(manifest_path, [row])

    rows = read_manifest(manifest_path)
    assert rows[0].audio == str(audio_path)
    assert rows[0].text == "hello world"


def test_labeled_manifest_ignores_extra_weighting_metadata(tmp_path):
    audio_path = tmp_path / "sample.wav"
    audio_path.write_bytes(b"")
    manifest_path = tmp_path / "weighted.jsonl"
    manifest_path.write_text(
        json.dumps(
            {
                "audio": str(audio_path),
                "text": "供料靴底板",
                "speaker": "speaker-1",
                "domain": "industrial",
                "noise_level": "synthetic_clean",
                "source": "industrial_tts",
                "sample_weight_source": "industrial",
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    rows = read_manifest(manifest_path)

    assert rows == [
        ManifestRow(
            audio=str(audio_path),
            text="供料靴底板",
            speaker="speaker-1",
            domain="industrial",
            noise_level="synthetic_clean",
            source="industrial_tts",
        )
    ]


def test_unlabeled_manifest_allows_no_text_field(tmp_path):
    audio_path = tmp_path / "sample.wav"
    audio_path.write_bytes(b"")
    manifest_path = tmp_path / "unlabeled.jsonl"
    manifest_path.write_text(
        json.dumps(
            {
                "audio": str(audio_path),
                "speaker": "speaker-1",
                "domain": "industrial",
                "noise_level": "clean",
                "source": "unit-test",
            }
        ),
        encoding="utf-8",
    )

    rows = read_unlabeled_manifest(manifest_path)
    assert rows == [
        UnlabeledManifestRow(
            audio=str(audio_path),
            speaker="speaker-1",
            domain="industrial",
            noise_level="clean",
            source="unit-test",
        )
    ]
