import json
from pathlib import Path

import numpy as np
import soundfile as sf
import yaml

import scripts.cache_funasr_dataset as cache_funasr_dataset
from scripts.cache_funasr_dataset import cache_training_config, load_cache_metadata


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n",
        encoding="utf-8",
    )


def test_cache_training_config_rewrites_manifests_to_cached_wavs(tmp_path: Path):
    audio = tmp_path / "source.wav"
    sf.write(audio, [0.0, 0.1, -0.1, 0.0], 16000)
    train_manifest = tmp_path / "train.jsonl"
    valid_manifest = tmp_path / "valid.jsonl"
    row = {
        "key": "utt1",
        "source": str(audio),
        "audio": str(audio),
        "target": "压片机",
        "source_len": 1,
        "target_len": 3,
    }
    _write_jsonl(train_manifest, [row])
    _write_jsonl(valid_manifest, [{**row, "key": "utt2"}])
    config_path = tmp_path / "sensevoice.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "train_data_set_list": str(train_manifest),
                "valid_data_set_list": str(valid_manifest),
                "dataset_conf": {},
                "is_training": True,
            },
            allow_unicode=True,
            sort_keys=False,
        ),
        encoding="utf-8",
    )

    cached_config = tmp_path / "cached" / "sensevoice.yaml"
    result = cache_training_config(config_path, tmp_path / "cache", cached_config)

    assert result.created_audio_files == 2
    assert result.reused_audio_files == 0
    assert result.cached_train_manifest.exists()
    assert result.cached_valid_manifest.exists()
    assert cached_config.exists()

    cached_row = json.loads(result.cached_train_manifest.read_text(encoding="utf-8").splitlines()[0])
    assert Path(cached_row["source"]).exists()
    assert Path(cached_row["source"]).suffix == ".wav"
    assert cached_row["audio"] == cached_row["source"]
    assert yaml.safe_load(cached_config.read_text(encoding="utf-8"))["train_data_set_list"] == str(
        result.cached_train_manifest
    )
    assert "is_training" not in yaml.safe_load(cached_config.read_text(encoding="utf-8"))
    assert load_cache_metadata(result.metadata_path)["complete"] is True


def test_cache_training_config_strips_leading_sentence_numbering_from_targets(tmp_path: Path):
    audio = tmp_path / "source.wav"
    sf.write(audio, [0.0, 0.1, -0.1, 0.0], 16000)
    manifest = tmp_path / "train.jsonl"
    _write_jsonl(
        manifest,
        [
            {
                "key": "utt1",
                "source": str(audio),
                "audio": str(audio),
                "target": "10.自定义机械系统下点动为什么不能用mcTCs坐标系?",
                "reference_text": "10.自定义机械系统下点动为什么不能用mcTCs坐标系?",
                "source_len": 1,
                "target_len": 31,
            }
        ],
    )
    config_path = tmp_path / "sensevoice.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {"train_data_set_list": str(manifest), "valid_data_set_list": str(manifest)},
            allow_unicode=True,
            sort_keys=False,
        ),
        encoding="utf-8",
    )

    result = cache_training_config(config_path, tmp_path / "cache", tmp_path / "runtime.yaml")
    cached_row = json.loads(result.cached_train_manifest.read_text(encoding="utf-8").splitlines()[0])

    assert cached_row["target"] == "自定义机械系统下点动为什么不能用mcTCs坐标系?"
    assert cached_row["reference_text"] == "自定义机械系统下点动为什么不能用mcTCs坐标系?"
    assert cached_row["target_len"] == len("自定义机械系统下点动为什么不能用mcTCs坐标系?")


def test_cache_training_config_reuses_complete_cache(tmp_path: Path):
    audio = tmp_path / "source.wav"
    sf.write(audio, [0.0, 0.1, -0.1, 0.0], 16000)
    manifest = tmp_path / "train.jsonl"
    _write_jsonl(
        manifest,
        [
            {
                "key": "utt1",
                "source": str(audio),
                "target": "压片机",
                "source_len": 1,
                "target_len": 3,
            }
        ],
    )
    config_path = tmp_path / "sensevoice.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {"train_data_set_list": str(manifest), "valid_data_set_list": str(manifest)},
            allow_unicode=True,
            sort_keys=False,
        ),
        encoding="utf-8",
    )

    first = cache_training_config(config_path, tmp_path / "cache", tmp_path / "runtime.yaml")
    second = cache_training_config(config_path, tmp_path / "cache", tmp_path / "runtime.yaml")

    assert first.created_audio_files == 2
    assert second.created_audio_files == 0
    assert second.reused_audio_files == 2
    assert second.cache_hit is True


def test_cache_training_config_metadata_check_reuses_cache_without_audio_validation(
    tmp_path: Path, monkeypatch
):
    audio = tmp_path / "source.wav"
    sf.write(audio, [0.0, 0.1, -0.1, 0.0], 16000)
    manifest = tmp_path / "train.jsonl"
    _write_jsonl(
        manifest,
        [
            {
                "key": "utt1",
                "source": str(audio),
                "target": "压片机",
                "source_len": 1,
                "target_len": 3,
            }
        ],
    )
    config_path = tmp_path / "sensevoice.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {"train_data_set_list": str(manifest), "valid_data_set_list": str(manifest)},
            allow_unicode=True,
            sort_keys=False,
        ),
        encoding="utf-8",
    )

    cache_training_config(config_path, tmp_path / "cache", tmp_path / "runtime.yaml")
    monkeypatch.setattr(
        cache_funasr_dataset,
        "_manifest_audio_files_exist",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("metadata mode must not validate wavs")),
    )

    result = cache_training_config(
        config_path,
        tmp_path / "cache",
        tmp_path / "runtime.yaml",
        cache_check_mode="metadata",
    )

    assert result.cache_hit is True
    assert result.created_audio_files == 0
    assert result.reused_audio_files == 2


def test_cache_training_config_manifest_check_reports_progress_without_audio_validation(
    tmp_path: Path, monkeypatch
):
    audio = tmp_path / "source.wav"
    sf.write(audio, [0.0, 0.1, -0.1, 0.0], 16000)
    manifest = tmp_path / "train.jsonl"
    _write_jsonl(
        manifest,
        [
            {
                "key": "utt1",
                "source": str(audio),
                "target": "压片机",
                "source_len": 1,
                "target_len": 3,
            }
        ],
    )
    config_path = tmp_path / "sensevoice.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {"train_data_set_list": str(manifest), "valid_data_set_list": str(manifest)},
            allow_unicode=True,
            sort_keys=False,
        ),
        encoding="utf-8",
    )

    cache_training_config(config_path, tmp_path / "cache", tmp_path / "runtime.yaml")
    monkeypatch.setattr(
        cache_funasr_dataset,
        "_valid_cached_audio",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("manifest mode must not open wavs")),
    )
    messages: list[str] = []

    result = cache_training_config(
        config_path,
        tmp_path / "cache",
        tmp_path / "runtime.yaml",
        progress=messages.append,
        progress_interval=1,
        cache_check_mode="manifest",
    )

    assert result.cache_hit is True
    assert any("cache check manifest: start" in message for message in messages)
    assert any("cache check manifest train: 1/1" in message for message in messages)
    assert any("cache check manifest valid: 1/1" in message for message in messages)


def test_cache_training_config_full_check_reports_progress(tmp_path: Path):
    audio = tmp_path / "source.wav"
    sf.write(audio, [0.0, 0.1, -0.1, 0.0], 16000)
    manifest = tmp_path / "train.jsonl"
    _write_jsonl(
        manifest,
        [
            {
                "key": "utt1",
                "source": str(audio),
                "target": "压片机",
                "source_len": 1,
                "target_len": 3,
            }
        ],
    )
    config_path = tmp_path / "sensevoice.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {"train_data_set_list": str(manifest), "valid_data_set_list": str(manifest)},
            allow_unicode=True,
            sort_keys=False,
        ),
        encoding="utf-8",
    )

    cache_training_config(config_path, tmp_path / "cache", tmp_path / "runtime.yaml")
    messages: list[str] = []

    result = cache_training_config(
        config_path,
        tmp_path / "cache",
        tmp_path / "runtime.yaml",
        progress=messages.append,
        progress_interval=1,
        cache_check_mode="full",
    )

    assert result.cache_hit is True
    assert any("cache check full: start" in message for message in messages)
    assert any("cache check full train: 1/1" in message for message in messages)
    assert any("cache check full valid: 1/1" in message for message in messages)


def test_cache_training_config_reports_progress(tmp_path: Path):
    audio = tmp_path / "source.wav"
    sf.write(audio, [0.0, 0.1, -0.1, 0.0], 16000)
    train_manifest = tmp_path / "train.jsonl"
    valid_manifest = tmp_path / "valid.jsonl"
    _write_jsonl(
        train_manifest,
        [
            {
                "key": "utt1",
                "source": str(audio),
                "target": "压片机",
                "source_len": 1,
                "target_len": 3,
            }
        ],
    )
    _write_jsonl(
        valid_manifest,
        [
            {
                "key": "utt2",
                "source": str(audio),
                "target": "压片机",
                "source_len": 1,
                "target_len": 3,
            }
        ],
    )
    config_path = tmp_path / "sensevoice.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {"train_data_set_list": str(train_manifest), "valid_data_set_list": str(valid_manifest)},
            allow_unicode=True,
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    messages: list[str] = []

    cache_training_config(
        config_path,
        tmp_path / "cache",
        tmp_path / "runtime.yaml",
        progress=messages.append,
        progress_interval=1,
    )

    assert any("cache train: 1/1" in message for message in messages)
    assert any("cache valid: 1/1" in message for message in messages)


def test_cache_training_config_uses_audio_when_source_path_is_invalid(tmp_path: Path):
    audio = tmp_path / "source.wav"
    missing_source = tmp_path / "typo" / "source.wav"
    sf.write(audio, [0.0, 0.1, -0.1, 0.0], 16000)
    manifest = tmp_path / "train.jsonl"
    _write_jsonl(
        manifest,
        [
            {
                "key": "utt1",
                "source": str(missing_source),
                "audio": str(audio),
                "target": "压片机",
                "source_len": 1,
                "target_len": 3,
            }
        ],
    )
    config_path = tmp_path / "sensevoice.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {"train_data_set_list": str(manifest), "valid_data_set_list": str(manifest)},
            allow_unicode=True,
            sort_keys=False,
        ),
        encoding="utf-8",
    )

    result = cache_training_config(config_path, tmp_path / "cache", tmp_path / "runtime.yaml")

    assert result.created_audio_files == 2
    cached_row = json.loads(result.cached_train_manifest.read_text(encoding="utf-8").splitlines()[0])
    assert Path(cached_row["source"]).exists()
    assert cached_row["audio"] == cached_row["source"]


def test_cache_training_config_falls_back_to_pyav_when_soundfile_fails(
    tmp_path: Path, monkeypatch
):
    source = tmp_path / "source.mp3"
    source.write_bytes(b"not decoded by soundfile in this test")
    manifest = tmp_path / "train.jsonl"
    _write_jsonl(
        manifest,
        [
            {
                "key": "utt1",
                "source": str(source),
                "target": "压片机",
                "source_len": 1,
                "target_len": 3,
            }
        ],
    )
    config_path = tmp_path / "sensevoice.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {"train_data_set_list": str(manifest), "valid_data_set_list": str(manifest)},
            allow_unicode=True,
            sort_keys=False,
        ),
        encoding="utf-8",
    )

    monkeypatch.setattr(
        cache_funasr_dataset.sf,
        "read",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("soundfile failed")),
    )
    monkeypatch.setattr(
        cache_funasr_dataset,
        "_read_audio_with_pyav",
        lambda path: (np.asarray([0.0, 0.1, -0.1], dtype="float32"), 16000),
        raising=False,
    )

    result = cache_training_config(config_path, tmp_path / "cache", tmp_path / "runtime.yaml")

    assert result.created_audio_files == 2
    cached_row = json.loads(result.cached_train_manifest.read_text(encoding="utf-8").splitlines()[0])
    assert Path(cached_row["source"]).exists()
