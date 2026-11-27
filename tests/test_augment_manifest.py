from pathlib import Path

import pytest
import yaml

from industrial_asr.data.manifest import ManifestRow, read_manifest, write_manifest
from scripts.augment_manifest import augment_manifest


def test_augment_manifest_adds_configured_variants(tmp_path, monkeypatch):
    audio_path = tmp_path / "audio" / "sample.wav"
    audio_path.parent.mkdir()
    audio_path.write_bytes(b"audio")
    noise_path = tmp_path / "noise" / "shop_floor_loop.wav"
    noise_path.parent.mkdir()
    noise_path.write_bytes(b"noise")

    config_path = tmp_path / "augment.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "speed_values": [0.9],
                "volume_values": [0.8],
                "resample_values": [8000],
                "format_values": [
                    {
                        "extension": "flac",
                        "codec": "flac",
                        "sample_rate": 16000,
                    }
                ],
                "noise": {
                    "enabled": True,
                    "noise_audio": str(noise_path),
                    "speech_volume": 1.0,
                    "noise_volume": 0.25,
                },
            }
        ),
        encoding="utf-8",
    )

    input_manifest = tmp_path / "manifest.jsonl"
    write_manifest(
        input_manifest,
        [
            ManifestRow(
                audio=str(audio_path),
                text="test transcript",
                speaker="speaker-1",
                domain="industrial",
                noise_level="clean",
                source="unit-test",
            )
        ],
    )

    output_manifest = tmp_path / "augmented.jsonl"
    output_audio_dir = tmp_path / "augmented_audio"

    def fake_write(*args, **kwargs):
        output_path = next(
            arg
            for arg in args
            if hasattr(arg, "parent") and arg.parent == output_audio_dir
        )
        output_path.write_bytes(b"augmented")
        return output_path

    monkeypatch.setattr("scripts.augment_manifest.speed_augment", fake_write)
    monkeypatch.setattr("scripts.augment_manifest.volume_augment", fake_write)
    monkeypatch.setattr("scripts.augment_manifest.resample_augment", fake_write)
    monkeypatch.setattr("scripts.augment_manifest.noise_mix", fake_write)

    augment_manifest(
        input_manifest=input_manifest,
        output_manifest=output_manifest,
        output_audio_dir=output_audio_dir,
        config=config_path,
    )

    rows = read_manifest(output_manifest)
    assert len(rows) == 6
    assert {row.noise_level for row in rows} == {
        "clean",
        "speed_09",
        "volume_08",
        "sample_rate_8000",
        "format_flac_flac",
        "factory_noise",
    }
    assert {Path(row.audio).name for row in rows} == {
        "sample.wav",
        "sample_speed_09.wav",
        "sample_volume_08.wav",
        "sample_sr_8000.wav",
        "sample_format_flac.flac",
        "sample_factory_noise.wav",
    }


def test_augment_manifest_rejects_duplicate_augmented_output_paths(tmp_path, monkeypatch):
    first_audio = tmp_path / "first" / "sample.wav"
    second_audio = tmp_path / "second" / "sample.wav"
    first_audio.parent.mkdir()
    second_audio.parent.mkdir()
    first_audio.write_bytes(b"first")
    second_audio.write_bytes(b"second")

    config_path = tmp_path / "augment.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "speed_values": [0.9],
            }
        ),
        encoding="utf-8",
    )

    input_manifest = tmp_path / "manifest.jsonl"
    write_manifest(
        input_manifest,
        [
            ManifestRow(
                audio=str(first_audio),
                text="first transcript",
                speaker="speaker-1",
                domain="industrial",
                noise_level="clean",
                source="unit-test",
            ),
            ManifestRow(
                audio=str(second_audio),
                text="second transcript",
                speaker="speaker-2",
                domain="industrial",
                noise_level="clean",
                source="unit-test",
            ),
        ],
    )

    def fail_if_called(*args, **kwargs):
        raise AssertionError("augmentation should not run for colliding outputs")

    monkeypatch.setattr("scripts.augment_manifest.speed_augment", fail_if_called)
    monkeypatch.setattr("scripts.augment_manifest.volume_augment", fail_if_called)
    monkeypatch.setattr("scripts.augment_manifest.resample_augment", fail_if_called)
    monkeypatch.setattr("scripts.augment_manifest.noise_mix", fail_if_called)

    with pytest.raises(ValueError) as exc_info:
        augment_manifest(
            input_manifest=input_manifest,
            output_manifest=tmp_path / "augmented.jsonl",
            output_audio_dir=tmp_path / "augmented_audio",
            config=config_path,
        )

    message = str(exc_info.value)
    assert "duplicate" in message.lower() or "collision" in message.lower()
    assert "sample_speed_09.wav" in message


@pytest.mark.parametrize("extension", ["bad/name", r"bad\name", "../wav", "wav..bak"])
def test_augment_manifest_rejects_unsafe_format_extensions(tmp_path, extension):
    audio_path = tmp_path / "audio" / "sample.wav"
    audio_path.parent.mkdir()
    audio_path.write_bytes(b"audio")

    config_path = tmp_path / "augment.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "format_values": [
                    {
                        "extension": extension,
                        "codec": "pcm_s16le",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    input_manifest = tmp_path / "manifest.jsonl"
    write_manifest(
        input_manifest,
        [
            ManifestRow(
                audio=str(audio_path),
                text="test transcript",
                speaker="speaker-1",
                domain="industrial",
                noise_level="clean",
                source="unit-test",
            )
        ],
    )

    with pytest.raises(ValueError) as exc_info:
        augment_manifest(
            input_manifest=input_manifest,
            output_manifest=tmp_path / "augmented.jsonl",
            output_audio_dir=tmp_path / "augmented_audio",
            config=config_path,
        )

    assert "extension" in str(exc_info.value).lower()
