from pathlib import Path
from types import SimpleNamespace

import yaml


def test_cache_training_config_uses_manifest_and_cache_dirs_from_config(tmp_path, monkeypatch):
    import scripts.cache_whisper_dataset as cache_whisper_dataset

    config_path = tmp_path / "train_whisper.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "model_name_or_path": "models/openai/whisper-medium",
                "language": "Chinese",
                "task": "transcribe",
                "train_manifest": "voice_datasets/manifests/funasr/paraformer_train.jsonl",
                "valid_manifest": "voice_datasets/manifests/funasr/paraformer_valid.jsonl",
                "preprocessed_train_cache_dir": str(tmp_path / "train-cache"),
                "preprocessed_valid_cache_dir": str(tmp_path / "valid-cache"),
            },
            allow_unicode=True,
        ),
        encoding="utf-8",
    )

    calls = {"manifests": [], "cache_dirs": []}

    class FakeProcessor:
        @classmethod
        def from_pretrained(cls, model_name_or_path, language, task):
            calls["processor"] = {
                "model_name_or_path": model_name_or_path,
                "language": language,
                "task": task,
            }
            return cls()

    class FakeRawDataset:
        def __init__(self, manifest):
            self.rows = [{"audio": f"{manifest}:a.wav", "sentence": "文本"}]

        def __len__(self):
            return len(self.rows)

        def __getitem__(self, idx):
            return self.rows[idx]

    class FakeCachedDataset:
        def __init__(self, raw, cache_dir):
            self.raw = raw
            self.cache_dir = Path(cache_dir)
            self.cache_dir.mkdir(parents=True, exist_ok=True)

        def __len__(self):
            return len(self.raw)

        def __getitem__(self, idx):
            cache_path = self._cache_path(self.raw[idx])
            if not cache_path.exists():
                cache_path.write_text("cached", encoding="utf-8")
            return {"input_features": [idx], "labels": [idx]}

        def _cache_path(self, _row):
            return self.cache_dir / "sample.pkl"

    def fake_manifest_to_dataset(manifest):
        calls["manifests"].append(manifest)
        return FakeRawDataset(manifest)

    def fake_prepare_or_load_dataset(dataset, prepare, cache_dir, map_kwargs, processor, cache_mode):
        calls["cache_dirs"].append((str(cache_dir), cache_mode))
        return FakeCachedDataset(dataset, cache_dir)

    monkeypatch.setattr(cache_whisper_dataset, "WhisperProcessor", FakeProcessor)
    monkeypatch.setattr(cache_whisper_dataset.train_lora, "manifest_to_dataset", fake_manifest_to_dataset)
    monkeypatch.setattr(
        cache_whisper_dataset.train_lora,
        "_prepare_or_load_dataset",
        fake_prepare_or_load_dataset,
    )

    result = cache_whisper_dataset.cache_training_config(
        config_path,
        splits=("train", "valid"),
        progress_interval=1,
    )

    assert calls["processor"] == {
        "model_name_or_path": "models/openai/whisper-medium",
        "language": "Chinese",
        "task": "transcribe",
    }
    assert calls["manifests"] == [
        "voice_datasets/manifests/funasr/paraformer_train.jsonl",
        "voice_datasets/manifests/funasr/paraformer_valid.jsonl",
    ]
    assert calls["cache_dirs"] == [
        (str(tmp_path / "train-cache"), "lazy"),
        (str(tmp_path / "valid-cache"), "lazy"),
    ]
    assert result["train"].processed == 1
    assert result["train"].created == 1
    assert result["valid"].processed == 1


def test_cache_training_config_reuses_existing_cache(tmp_path, monkeypatch):
    import scripts.cache_whisper_dataset as cache_whisper_dataset

    config_path = tmp_path / "train_whisper.yaml"
    cache_dir = tmp_path / "train-cache"
    config_path.write_text(
        yaml.safe_dump(
            {
                "model_name_or_path": "models/openai/whisper-medium",
                "language": "Chinese",
                "task": "transcribe",
                "train_manifest": "train.jsonl",
                "valid_manifest": "valid.jsonl",
                "preprocessed_train_cache_dir": str(cache_dir),
                "preprocessed_valid_cache_dir": str(tmp_path / "valid-cache"),
            },
            allow_unicode=True,
        ),
        encoding="utf-8",
    )

    class FakeCachedDataset:
        def __len__(self):
            return 1

        def __getitem__(self, idx):
            return {"input_features": [idx], "labels": [idx]}

        def _cache_path(self, _row):
            cache_dir.mkdir(parents=True, exist_ok=True)
            path = cache_dir / "sample.pkl"
            path.write_text("cached", encoding="utf-8")
            return path

    monkeypatch.setattr(
        cache_whisper_dataset,
        "WhisperProcessor",
        SimpleNamespace(from_pretrained=lambda *_, **__: object()),
    )
    monkeypatch.setattr(
        cache_whisper_dataset.train_lora,
        "manifest_to_dataset",
        lambda _manifest: [{"audio": "a.wav", "sentence": "文本"}],
    )
    monkeypatch.setattr(
        cache_whisper_dataset.train_lora,
        "_prepare_or_load_dataset",
        lambda **_: FakeCachedDataset(),
    )

    result = cache_whisper_dataset.cache_training_config(config_path, splits=("train",))

    assert result["train"].processed == 1
    assert result["train"].reused == 1
    assert result["train"].created == 0
