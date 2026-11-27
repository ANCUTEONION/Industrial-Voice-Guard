import json
import os
import errno
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import yaml


class FakeMask:
    def __init__(self, mask):
        self.mask = mask

    def ne(self, value):
        return [
            [item != value for item in row]
            for row in self.mask
        ]


class FakeScalar:
    def __init__(self, value):
        self.value = value

    def item(self):
        return self.value

    def __bool__(self):
        return bool(self.value)


class FakeComparison:
    def __init__(self, values):
        self.values = values

    def all(self):
        return FakeScalar(all(self.values))


class FakeColumn:
    def __init__(self, values):
        self.values = values

    def __eq__(self, value):
        return FakeComparison([item == value for item in self.values])


class FakeIds:
    def __init__(self, rows):
        self.rows = rows

    @property
    def shape(self):
        width = len(self.rows[0]) if self.rows else 0
        return (len(self.rows), width)

    def masked_fill(self, mask, value):
        return FakeIds(
            [
                [
                    value if mask[row_index][column_index] else token
                    for column_index, token in enumerate(row)
                ]
                for row_index, row in enumerate(self.rows)
            ]
        )

    def __getitem__(self, key):
        if isinstance(key, tuple):
            row_key, column_key = key
            rows = self.rows[row_key]
            if isinstance(row_key, int):
                rows = [rows]
            if isinstance(column_key, int):
                return FakeColumn([row[column_key] for row in rows])
            return FakeIds([row[column_key] for row in rows])
        return self.rows[key]

    def __eq__(self, other):
        return self.rows == other

    def __repr__(self):
        return repr(self.rows)


class FakeLabelBatch(dict):
    def __init__(self, input_ids, attention_mask):
        super().__init__({"input_ids": FakeIds(input_ids)})
        self.attention_mask = FakeMask(attention_mask)


class FakeFeatureExtractor:
    def pad(self, features, return_tensors):
        assert features == [{"input_features": [1, 2]}, {"input_features": [3]}]
        assert return_tensors == "pt"
        return {"input_features": "padded-inputs"}


class FakeDataset:
    column_names = []

    def __init__(self, name="dataset", rows=None):
        self.name = name
        self.rows = rows or [{"audio": "sample.wav", "sentence": "测试文本"}]
        self.map_calls = []
        self.saved_to = None

    @classmethod
    def from_list(cls, rows):
        return cls("hf", rows)

    def __iter__(self):
        return iter(self.rows)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        return self.rows[idx]

    def map(self, function, remove_columns, **kwargs):
        self.map_calls.append((remove_columns, kwargs))
        return self

    def save_to_disk(self, path):
        self.saved_to = path


def test_medium_lora_configs_have_expected_values():
    with open("configs/train_medium_lora.yaml", encoding="utf-8") as file:
        config = yaml.safe_load(file)
    with open("configs/train_medium_lora_smoke.yaml", encoding="utf-8") as file:
        smoke_config = yaml.safe_load(file)

    assert config["model_name_or_path"] == "models/openai/whisper-medium"
    assert config["train_manifest"] == "voice_datasets/manifests/train.jsonl"
    assert config["valid_manifest"] == "voice_datasets/manifests/valid.jsonl"
    assert config["output_dir"] == "outputs/models/whisper-medium-industrial-lora"
    assert config["language"] == "Chinese"
    assert config["task"] == "transcribe"
    assert config["max_steps"] == 7000
    assert config["learning_rate"] == 0.0001
    assert config["warmup_steps"] == 200
    assert config["per_device_train_batch_size"] == 1
    assert config["per_device_eval_batch_size"] == 1
    assert config["gradient_accumulation_steps"] == 16
    assert config["fp16"] is True
    assert config["preprocess_num_proc"] == 1
    assert config["preprocess_batch_size"] == 16
    assert config["dataloader_num_workers"] == 2
    assert config["preprocessed_train_cache_dir"] is None
    assert config["preprocessed_valid_cache_dir"] is None
    assert config["lora_r"] == 16
    assert config["lora_alpha"] == 32
    assert config["lora_dropout"] == 0.05
    assert config["target_modules"] == ["q_proj", "v_proj"]
    assert config["eval_steps"] == 250
    assert config["save_steps"] == 250
    assert config["logging_steps"] == 25

    assert smoke_config["model_name_or_path"] == config["model_name_or_path"]
    assert smoke_config["train_manifest"] == "data/manifests/smoke_train.jsonl"
    assert smoke_config["valid_manifest"] == "data/manifests/smoke_valid.jsonl"
    assert (
        smoke_config["output_dir"]
        == "outputs/models/whisper-medium-industrial-lora-smoke"
    )
    assert smoke_config["language"] == config["language"]
    assert smoke_config["task"] == config["task"]
    assert smoke_config["max_steps"] == 1
    assert smoke_config["learning_rate"] == config["learning_rate"]
    assert smoke_config["warmup_steps"] == 0
    assert smoke_config["per_device_train_batch_size"] == 1
    assert smoke_config["per_device_eval_batch_size"] == 1
    assert smoke_config["gradient_accumulation_steps"] == 1
    assert smoke_config["fp16"] is True
    assert smoke_config["lora_r"] == 8
    assert smoke_config["lora_alpha"] == 16
    assert smoke_config["lora_dropout"] == config["lora_dropout"]
    assert smoke_config["target_modules"] == config["target_modules"]
    assert smoke_config["eval_steps"] == 1
    assert smoke_config["save_steps"] == 1
    assert smoke_config["logging_steps"] == 1


def test_stage2_configs_use_weighted_manifest_and_lower_learning_rate():
    with open("configs/train_medium_lora_stage2.yaml", encoding="utf-8") as file:
        config = yaml.safe_load(file)
    with open("configs/train_medium_lora_stage2_wide.yaml", encoding="utf-8") as file:
        wide_config = yaml.safe_load(file)

    assert config["train_manifest"] == "voice_datasets/manifests/train_stage2_weighted.jsonl"
    assert config["valid_manifest"] == "voice_datasets/manifests/valid_industrial.jsonl"
    assert (
        config["adapter_name_or_path"]
        == "outputs/models/whisper-medium-industrial-lora/checkpoint-3000"
    )
    assert config["output_dir"] == "outputs/models/whisper-medium-industrial-lora-stage2"
    assert config["learning_rate"] == 0.00005
    assert config["target_modules"] == ["q_proj", "v_proj"]

    expected_shared = {
        "model_name_or_path": "models/openai/whisper-medium",
        "language": "Chinese",
        "task": "transcribe",
        "warmup_steps": 200,
        "fp16": True,
        "lora_r": 16,
        "lora_alpha": 32,
        "lora_dropout": 0.05,
        "eval_steps": 250,
        "save_steps": 250,
        "logging_steps": 25,
        "preprocess_num_proc": 1,
        "preprocess_batch_size": 16,
        "dataloader_num_workers": 2,
        "preprocessed_cache_mode": "lazy",
        "resume_from_checkpoint": None,
    }
    for key, value in expected_shared.items():
        assert config[key] == value
        assert wide_config[key] == value
    assert config["max_steps"] == 7000
    assert config["per_device_train_batch_size"] == 4
    assert config["per_device_eval_batch_size"] == 4
    assert config["gradient_accumulation_steps"] == 4
    assert wide_config["max_steps"] == 3000
    assert wide_config["per_device_train_batch_size"] == 1
    assert wide_config["per_device_eval_batch_size"] == 1
    assert wide_config["gradient_accumulation_steps"] == 16

    assert wide_config["train_manifest"] == config["train_manifest"]
    assert wide_config["valid_manifest"] == config["valid_manifest"]
    assert wide_config["adapter_name_or_path"] == config["adapter_name_or_path"]
    assert (
        config["preprocessed_train_cache_dir"]
        == "/tmp/sjc_asr_cache/whisper_medium_stage2_train"
    )
    assert (
        config["preprocessed_valid_cache_dir"]
        == "/tmp/sjc_asr_cache/whisper_medium_stage2_valid"
    )
    assert (
        wide_config["output_dir"]
        == "outputs/models/whisper-medium-industrial-lora-stage2-wide"
    )
    assert wide_config["learning_rate"] == config["learning_rate"]
    assert wide_config["target_modules"] == ["q_proj", "k_proj", "v_proj", "out_proj"]
    assert (
        wide_config["preprocessed_train_cache_dir"]
        == "/tmp/sjc_asr_cache/whisper_medium_stage2_wide_train"
    )
    assert (
        wide_config["preprocessed_valid_cache_dir"]
        == "/tmp/sjc_asr_cache/whisper_medium_stage2_wide_valid"
    )


def test_train_lora_module_imports_without_training_dependencies():
    import industrial_asr.training.train_lora as train_lora

    assert callable(train_lora.train)
    assert callable(train_lora.manifest_to_dataset)
    assert os.environ["NUMBA_DISABLE_CACHE"] == "1"


def test_manifest_to_dataset_skips_audio_validation(monkeypatch):
    from industrial_asr.training import train_lora

    calls = {}

    def fake_read_manifest(path, validate_audio=True):
        calls["read_manifest"] = {
            "path": path,
            "validate_audio": validate_audio,
        }
        return [
            types.SimpleNamespace(
                audio="missing-but-not-validated.wav",
                text="测试文本",
            )
        ]

    monkeypatch.setattr(train_lora, "read_manifest", fake_read_manifest)

    dataset = train_lora.manifest_to_dataset("train.jsonl")

    assert len(dataset) == 1
    assert dataset[0] == {
        "audio": "missing-but-not-validated.wav",
        "sentence": "测试文本",
    }
    assert calls["read_manifest"] == {
        "path": "train.jsonl",
        "validate_audio": False,
    }


def test_manifest_to_dataset_accepts_funasr_manifest_aliases(tmp_path):
    from industrial_asr.training import train_lora

    manifest = tmp_path / "funasr_train.jsonl"
    manifest.write_text(
        json.dumps(
            {
                "audio": "sample.wav",
                "source": "source-should-not-win.wav",
                "target": "训练目标文本",
                "reference_text": "参考文本",
                "speaker": "speaker-1",
                "domain": "industrial",
                "noise_level": "clean",
                "source_dataset": "industrial_real",
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    dataset = train_lora.manifest_to_dataset(manifest)

    assert len(dataset) == 1
    assert dataset[0] == {
        "audio": "sample.wav",
        "sentence": "参考文本",
    }


def test_build_training_arguments_supports_epoch_based_training():
    from industrial_asr.training import train_lora

    class FakeTrainingArguments:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    args = train_lora._build_training_arguments(
        FakeTrainingArguments,
        {
            "output_dir": "outputs/models/whisper-medium-funasr-lora",
            "max_steps": -1,
            "num_train_epochs": 3,
            "learning_rate": 0.00005,
            "warmup_steps": 500,
            "per_device_train_batch_size": 2,
            "per_device_eval_batch_size": 2,
            "gradient_accumulation_steps": 8,
            "fp16": True,
            "eval_steps": 1000,
            "save_steps": 1000,
            "logging_steps": 50,
        },
    )

    assert args.kwargs["max_steps"] == -1
    assert args.kwargs["num_train_epochs"] == 3


def test_load_audio_array_reads_mono_and_resamples(tmp_path):
    from industrial_asr.training import train_lora

    source_rate = 8000
    samples = np.linspace(-0.5, 0.5, source_rate, dtype=np.float32)
    audio_path = tmp_path / "sample.wav"
    sf.write(audio_path, samples, source_rate)

    loaded = train_lora._load_audio_array(audio_path, sampling_rate=16000)

    assert loaded.dtype == np.float32
    assert 15990 <= len(loaded) <= 16010


def test_load_audio_array_falls_back_to_pyav_when_soundfile_cannot_decode(
    tmp_path,
    monkeypatch,
):
    from industrial_asr.training import train_lora

    audio_path = tmp_path / "mislabelled.mp3"
    audio_path.write_bytes(b"not-really-mp3")

    class FakeSoundFile:
        @staticmethod
        def read(path, dtype, always_2d):
            raise RuntimeError("soundfile cannot decode this container")

    class FakeFrame:
        sample_rate = 16000

        def to_ndarray(self):
            return np.array([[1.0, 3.0], [3.0, 5.0]], dtype=np.float32)

    class FakeContainer:
        def decode(self, audio):
            assert audio == 0
            return [FakeFrame()]

        def close(self):
            pass

    class FakeAv:
        @staticmethod
        def open(path):
            assert path == str(audio_path)
            return FakeContainer()

    monkeypatch.setitem(sys.modules, "soundfile", FakeSoundFile)
    monkeypatch.setitem(sys.modules, "av", FakeAv)

    loaded = train_lora._load_audio_array(audio_path, sampling_rate=16000)

    np.testing.assert_allclose(loaded, np.array([2.0, 4.0], dtype=np.float32))


def test_load_audio_array_uses_pyav_first_for_iso_media_with_mp3_suffix(
    tmp_path,
    monkeypatch,
):
    from industrial_asr.training import train_lora

    audio_path = tmp_path / "aac-in-mp3.mp3"
    audio_path.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"payload")
    soundfile_calls = []

    class FakeSoundFile:
        @staticmethod
        def read(path, dtype, always_2d):
            soundfile_calls.append(path)
            raise RuntimeError("ISO media should bypass soundfile")

    class FakeFrame:
        sample_rate = 16000

        def to_ndarray(self):
            return np.array([[1.0, 5.0]], dtype=np.float32)

    class FakeContainer:
        def decode(self, audio):
            return [FakeFrame()]

        def close(self):
            pass

    class FakeAv:
        @staticmethod
        def open(path):
            return FakeContainer()

    monkeypatch.setitem(sys.modules, "soundfile", FakeSoundFile)
    monkeypatch.setitem(sys.modules, "av", FakeAv)

    loaded = train_lora._load_audio_array(audio_path, sampling_rate=16000)

    np.testing.assert_allclose(loaded, np.array([1.0, 5.0], dtype=np.float32))
    assert soundfile_calls == []


def test_resolve_training_paths_maps_project_relative_paths_to_repo_root(tmp_path):
    from industrial_asr.training import train_lora

    config = train_lora._resolve_training_paths(
        {
            "model_name_or_path": "models/openai/whisper-medium",
            "train_manifest": "voice_datasets/manifests/train.jsonl",
            "valid_manifest": "voice_datasets/manifests/valid.jsonl",
            "output_dir": "outputs/models/example",
            "preprocessed_train_cache_dir": "voice_datasets/cache/train",
            "preprocessed_valid_cache_dir": "voice_datasets/cache/valid",
        }
    )

    assert config["model_name_or_path"] == str(
        train_lora.REPO_ROOT / "models/openai/whisper-medium"
    )
    assert config["train_manifest"] == str(
        train_lora.REPO_ROOT / "voice_datasets/manifests/train.jsonl"
    )
    assert config["valid_manifest"] == str(
        train_lora.REPO_ROOT / "voice_datasets/manifests/valid.jsonl"
    )
    assert config["output_dir"] == str(train_lora.REPO_ROOT / "outputs/models/example")
    assert config["preprocessed_train_cache_dir"] == str(
        train_lora.REPO_ROOT / "voice_datasets/cache/train"
    )
    assert config["preprocessed_valid_cache_dir"] == str(
        train_lora.REPO_ROOT / "voice_datasets/cache/valid"
    )


def test_resolve_training_paths_preserves_remote_model_ids():
    from industrial_asr.training import train_lora

    config = train_lora._resolve_training_paths(
        {
            "model_name_or_path": "openai/whisper-small",
            "train_manifest": "train.jsonl",
            "valid_manifest": "valid.jsonl",
            "output_dir": "out",
        }
    )

    assert config["model_name_or_path"] == "openai/whisper-small"


def test_adapter_name_or_path_is_resolved_to_repo_root():
    from industrial_asr.training import train_lora

    config = train_lora._resolve_training_paths(
        {
            "adapter_name_or_path": "outputs/models/whisper-medium-industrial-lora/checkpoint-3000",
            "resume_from_checkpoint": "outputs/models/whisper-medium-industrial-lora-stage2/checkpoint-1000",
        }
    )

    assert config["adapter_name_or_path"] == str(
        train_lora.REPO_ROOT
        / "outputs/models/whisper-medium-industrial-lora/checkpoint-3000"
    )
    assert config["resume_from_checkpoint"] == str(
        train_lora.REPO_ROOT
        / "outputs/models/whisper-medium-industrial-lora-stage2/checkpoint-1000"
    )


def test_preflight_rejects_fp16_training_without_cuda(tmp_path, monkeypatch):
    from industrial_asr.training import train_lora

    monkeypatch.setattr(train_lora, "_cuda_device_count", lambda: 0)

    with pytest.raises(RuntimeError, match="CUDA is not available"):
        train_lora._preflight_training_environment(
            {
                "fp16": True,
                "output_dir": str(tmp_path / "model"),
                "preprocessed_train_cache_dir": str(tmp_path / "train-cache"),
                "preprocessed_valid_cache_dir": str(tmp_path / "valid-cache"),
            }
        )


def test_preflight_rejects_unwritable_output_parent(tmp_path, monkeypatch):
    from industrial_asr.training import train_lora

    blocked = tmp_path / "blocked"
    blocked.mkdir()
    monkeypatch.setattr(train_lora, "_cuda_device_count", lambda: 1)
    monkeypatch.setattr(
        train_lora.os,
        "access",
        lambda path, mode: False if Path(path) == blocked else True,
    )

    with pytest.raises(RuntimeError, match="output_dir is not writable"):
        train_lora._preflight_training_environment(
            {
                "fp16": True,
                "output_dir": str(blocked / "model"),
                "preprocessed_train_cache_dir": str(tmp_path / "train-cache"),
                "preprocessed_valid_cache_dir": str(tmp_path / "valid-cache"),
            }
        )


def test_train_lora_script_help_runs_without_training_dependencies():
    result = subprocess.run(
        [sys.executable, "industrial_asr/training/train_lora.py", "--help"],
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0
    assert "--config" in result.stdout


def test_train_builds_whisper_lora_config_and_preserves_label_columns(tmp_path, monkeypatch):
    from industrial_asr.training import train_lora

    config_path = tmp_path / "train.yaml"
    config_path.write_text(
        "\n".join(
            [
                f"model_name_or_path: {tmp_path / 'model-source'}",
                "language: Chinese",
                "task: transcribe",
                f"train_manifest: {tmp_path / 'train.jsonl'}",
                f"valid_manifest: {tmp_path / 'valid.jsonl'}",
                f"output_dir: {tmp_path / 'model'}",
                "max_steps: 1",
                "learning_rate: 0.0001",
                "warmup_steps: 0",
                "per_device_train_batch_size: 1",
                "per_device_eval_batch_size: 1",
                "gradient_accumulation_steps: 1",
                "fp16: true",
                "lora_r: 8",
                "lora_alpha: 16",
                "lora_dropout: 0.05",
                "target_modules:",
                "  - q_proj",
                "  - v_proj",
                "eval_steps: 1",
                "save_steps: 1",
                "logging_steps: 1",
                "preprocess_num_proc: 2",
                "preprocess_batch_size: 4",
                "dataloader_num_workers: 2",
                f"preprocessed_train_cache_dir: {tmp_path / 'train-cache'}",
                f"preprocessed_valid_cache_dir: {tmp_path / 'valid-cache'}",
            ]
        ),
        encoding="utf-8",
    )

    calls = {}
    (tmp_path / "model-source").mkdir()
    (tmp_path / "train.jsonl").write_text("", encoding="utf-8")
    (tmp_path / "valid.jsonl").write_text("", encoding="utf-8")

    class FakeLoraConfig:
        def __init__(self, **kwargs):
            calls["lora_config"] = kwargs

    class FakeProcessor:
        feature_extractor = "fake-feature-extractor"

        @classmethod
        def from_pretrained(cls, model_name_or_path, language, task):
            calls["processor"] = {
                "model_name_or_path": model_name_or_path,
                "language": language,
                "task": task,
            }
            return cls()

        def save_pretrained(self, output_dir):
            calls["processor_output_dir"] = output_dir

    class FakeModelConfig:
        pass

    class FakeModel:
        def __init__(self):
            self.config = FakeModelConfig()

        @classmethod
        def from_pretrained(cls, model_name_or_path):
            calls["model_name_or_path"] = model_name_or_path
            return cls()

        def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None):
            calls["gradient_checkpointing"] = True

        def enable_input_require_grads(self):
            calls["input_require_grads"] = True

    class FakeTrainingArguments:
        def __init__(self, **kwargs):
            calls["training_args"] = kwargs

    class FakeTrainer:
        def __init__(self, **kwargs):
            calls["trainer"] = kwargs

        def train(self, resume_from_checkpoint=None):
            calls["trained"] = resume_from_checkpoint

        def save_model(self, output_dir):
            calls["saved_model"] = output_dir

    class FakeTrainDataset(FakeDataset):
        @classmethod
        def from_list(cls, rows):
            return cls("hf", rows)

        def map(self, function, remove_columns, **kwargs):
            calls.setdefault("map_remove_columns", []).append(remove_columns)
            calls.setdefault("map_kwargs", []).append(kwargs)
            return self

        def save_to_disk(self, path):
            calls.setdefault("saved_to_disk", []).append(path)

    def fake_get_peft_model(model, lora_config):
        calls["peft_model"] = (model, lora_config)
        return model

    fake_peft = types.ModuleType("peft")
    fake_peft.LoraConfig = FakeLoraConfig
    fake_peft.PeftModel = types.SimpleNamespace()
    fake_peft.TaskType = types.SimpleNamespace(SEQ_2_SEQ_LM="seq2seq")
    fake_peft.get_peft_model = fake_get_peft_model

    fake_transformers = types.ModuleType("transformers")
    fake_transformers.Seq2SeqTrainer = FakeTrainer
    fake_transformers.Seq2SeqTrainingArguments = FakeTrainingArguments
    fake_transformers.WhisperForConditionalGeneration = FakeModel
    fake_transformers.WhisperProcessor = FakeProcessor
    fake_datasets = types.ModuleType("datasets")
    fake_datasets.Dataset = FakeTrainDataset
    fake_datasets.load_from_disk = lambda path: None

    monkeypatch.setitem(sys.modules, "peft", fake_peft)
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
    monkeypatch.setitem(sys.modules, "datasets", fake_datasets)
    monkeypatch.setattr(
        train_lora,
        "manifest_to_dataset",
        lambda path: FakeTrainDataset(),
    )
    monkeypatch.setattr(train_lora, "_is_main_process", lambda: True)
    monkeypatch.setattr(train_lora, "_cuda_device_count", lambda: 1)

    train_lora.train(config_path)

    assert calls["lora_config"]["task_type"] == "seq2seq"
    assert calls["lora_config"]["r"] == 8
    assert calls["lora_config"]["target_modules"] == ["q_proj", "v_proj"]
    assert calls["training_args"]["remove_unused_columns"] is False
    assert calls["training_args"]["label_names"] == ["labels"]
    assert calls["training_args"]["dataloader_num_workers"] == 2
    assert calls["map_kwargs"] == [
        {"batched": True, "batch_size": 4, "num_proc": 2},
        {"batched": True, "batch_size": 4, "num_proc": 2},
    ]
    assert calls["saved_to_disk"] == [
        str(tmp_path / "train-cache"),
        str(tmp_path / "valid-cache"),
    ]


def test_train_loads_existing_adapter_and_resumes_checkpoint(tmp_path, monkeypatch):
    from industrial_asr.training import train_lora

    config_path = tmp_path / "train.yaml"
    config_path.write_text(
        "\n".join(
            [
                f"model_name_or_path: {tmp_path / 'model-source'}",
                f"adapter_name_or_path: {tmp_path / 'adapter'}",
                f"resume_from_checkpoint: {tmp_path / 'checkpoint'}",
                "language: Chinese",
                "task: transcribe",
                f"train_manifest: {tmp_path / 'train.jsonl'}",
                f"valid_manifest: {tmp_path / 'valid.jsonl'}",
                f"output_dir: {tmp_path / 'model'}",
                "max_steps: 1",
                "learning_rate: 0.00005",
                "warmup_steps: 0",
                "per_device_train_batch_size: 1",
                "per_device_eval_batch_size: 1",
                "gradient_accumulation_steps: 1",
                "fp16: true",
                "lora_r: 8",
                "lora_alpha: 16",
                "lora_dropout: 0.05",
                "target_modules:",
                "  - q_proj",
                "  - v_proj",
                "eval_steps: 1",
                "save_steps: 1",
                "logging_steps: 1",
                "preprocess_num_proc: 1",
                "preprocess_batch_size: 4",
            ]
        ),
        encoding="utf-8",
    )

    calls = {}
    (tmp_path / "model-source").mkdir()
    (tmp_path / "adapter").mkdir()
    (tmp_path / "checkpoint").mkdir()
    (tmp_path / "train.jsonl").write_text("", encoding="utf-8")
    (tmp_path / "valid.jsonl").write_text("", encoding="utf-8")

    class FakeProcessor:
        feature_extractor = "fake-feature-extractor"

        @classmethod
        def from_pretrained(cls, model_name_or_path, language, task):
            return cls()

        def save_pretrained(self, output_dir):
            calls["processor_output_dir"] = output_dir

    class FakeModelConfig:
        pass

    class FakeModel:
        def __init__(self):
            self.config = FakeModelConfig()

        @classmethod
        def from_pretrained(cls, model_name_or_path):
            calls["model_name_or_path"] = model_name_or_path
            return cls()

        def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None):
            calls["gradient_checkpointing"] = gradient_checkpointing_kwargs

    class FakePeftModel:
        @staticmethod
        def from_pretrained(model, adapter_path, is_trainable):
            calls["adapter"] = {
                "model": model,
                "adapter_path": adapter_path,
                "is_trainable": is_trainable,
            }
            return model

    class FakeTrainingArguments:
        def __init__(self, **kwargs):
            calls["training_args"] = kwargs

    class FakeTrainer:
        def __init__(self, **kwargs):
            calls["trainer"] = kwargs

        def train(self, resume_from_checkpoint=None):
            calls["resume_from_checkpoint"] = resume_from_checkpoint

        def save_model(self, output_dir):
            calls["saved_model"] = output_dir

    def fake_get_peft_model(model, lora_config):
        calls["get_peft_model"] = (model, lora_config)
        return model

    fake_peft = types.ModuleType("peft")
    fake_peft.LoraConfig = lambda **kwargs: calls.setdefault("lora_config", kwargs)
    fake_peft.PeftModel = FakePeftModel
    fake_peft.TaskType = types.SimpleNamespace(SEQ_2_SEQ_LM="seq2seq")
    fake_peft.get_peft_model = fake_get_peft_model

    fake_transformers = types.ModuleType("transformers")
    fake_transformers.Seq2SeqTrainer = FakeTrainer
    fake_transformers.Seq2SeqTrainingArguments = FakeTrainingArguments
    fake_transformers.WhisperForConditionalGeneration = FakeModel
    fake_transformers.WhisperProcessor = FakeProcessor

    monkeypatch.setitem(sys.modules, "peft", fake_peft)
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
    monkeypatch.setattr(
        train_lora,
        "manifest_to_dataset",
        lambda path: FakeDataset(),
    )
    monkeypatch.setattr(train_lora, "_prepare_or_load_dataset", lambda **kwargs: kwargs["dataset"])
    monkeypatch.setattr(train_lora, "_cuda_device_count", lambda: 1)

    train_lora.train(config_path)

    assert calls["adapter"]["adapter_path"] == str(tmp_path / "adapter")
    assert calls["adapter"]["is_trainable"] is True
    assert "get_peft_model" not in calls
    assert calls["resume_from_checkpoint"] == str(tmp_path / "checkpoint")


def test_prepare_dataset_loads_preprocessed_cache_when_available(tmp_path, monkeypatch):
    from industrial_asr.training import train_lora

    raw_dataset = FakeDataset("raw")
    cached_dataset = FakeDataset("cached")
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    (cache_dir / ".complete").write_text("ok", encoding="utf-8")
    calls = {}

    def fake_load_from_disk(path):
        calls["loaded_from_disk"] = path
        return cached_dataset

    fake_datasets = types.ModuleType("datasets")
    fake_datasets.Dataset = FakeDataset
    fake_datasets.load_from_disk = fake_load_from_disk
    monkeypatch.setitem(sys.modules, "datasets", fake_datasets)

    prepared = train_lora._prepare_or_load_dataset(
        dataset=raw_dataset,
        prepare=lambda batch: batch,
        cache_dir=str(cache_dir),
        map_kwargs={"batched": True},
    )

    assert prepared is cached_dataset
    assert calls["loaded_from_disk"] == str(cache_dir)
    assert raw_dataset.map_calls == []


def test_prepare_dataset_main_process_saves_cache_when_missing(tmp_path, monkeypatch):
    from industrial_asr.training import train_lora

    raw_dataset = FakeDataset("raw")
    cache_dir = tmp_path / "cache"
    fake_datasets = types.ModuleType("datasets")
    fake_datasets.Dataset = FakeDataset
    fake_datasets.load_from_disk = lambda path: None
    monkeypatch.setitem(sys.modules, "datasets", fake_datasets)
    monkeypatch.setattr(train_lora, "_is_main_process", lambda: True)

    prepared = train_lora._prepare_or_load_dataset(
        dataset=raw_dataset,
        prepare=lambda batch: batch,
        cache_dir=str(cache_dir),
        map_kwargs={"batched": True, "batch_size": 4},
    )

    assert prepared.name == "hf"
    assert prepared.map_calls == [([], {"batched": True, "batch_size": 4})]
    assert prepared.saved_to == str(cache_dir)
    assert (cache_dir / ".complete").exists()


def test_prepare_dataset_lazy_cache_materializes_each_sample_once(tmp_path, monkeypatch):
    from industrial_asr.training import train_lora

    raw_dataset = FakeDataset(
        "raw",
        rows=[
            {"audio": "a.wav", "sentence": "供料靴"},
            {"audio": "b.wav", "sentence": "铜质密封条"},
        ],
    )
    calls = []

    def fake_make_lazy_transform(processor):
        assert processor == "processor"

        def transform(row):
            calls.append(dict(row))
            return {
                "input_features": [row["audio"], "features"],
                "labels": [len(row["sentence"])],
            }

        return transform

    monkeypatch.setattr(train_lora, "_make_lazy_transform", fake_make_lazy_transform)

    prepared = train_lora._prepare_or_load_dataset(
        dataset=raw_dataset,
        prepare=lambda batch: batch,
        cache_dir=str(tmp_path / "lazy-cache"),
        map_kwargs={"batched": True},
        processor="processor",
        cache_mode="lazy",
    )

    assert prepared[0] == {"input_features": ["a.wav", "features"], "labels": [3]}
    assert prepared[0] == {"input_features": ["a.wav", "features"], "labels": [3]}
    assert calls == [{"audio": "a.wav", "sentence": "供料靴"}]
    assert len(list((tmp_path / "lazy-cache").glob("*.pkl"))) == 1
    assert prepared[1] == {"input_features": ["b.wav", "features"], "labels": [5]}
    assert len(list((tmp_path / "lazy-cache").glob("*.pkl"))) == 2


def test_prepare_dataset_lazy_cache_disables_writes_when_disk_is_full(tmp_path, monkeypatch):
    from industrial_asr.training import train_lora

    raw_dataset = FakeDataset(
        "raw",
        rows=[
            {"audio": "a.wav", "sentence": "供料靴"},
            {"audio": "b.wav", "sentence": "铜质密封条"},
        ],
    )
    calls = []

    def fake_make_lazy_transform(processor):
        def transform(row):
            calls.append(dict(row))
            return {
                "input_features": [row["audio"], "features"],
                "labels": [len(row["sentence"])],
            }

        return transform

    monkeypatch.setattr(train_lora, "_make_lazy_transform", fake_make_lazy_transform)
    prepared = train_lora._prepare_or_load_dataset(
        dataset=raw_dataset,
        prepare=lambda batch: batch,
        cache_dir=str(tmp_path / "lazy-cache"),
        map_kwargs={"batched": True},
        processor="processor",
        cache_mode="lazy",
    )

    def fail_with_no_space(cache_path, sample):
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(prepared, "_write_cache", fail_with_no_space)

    assert prepared[0] == {"input_features": ["a.wav", "features"], "labels": [3]}
    assert prepared[1] == {"input_features": ["b.wav", "features"], "labels": [5]}
    assert calls == [
        {"audio": "a.wav", "sentence": "供料靴"},
        {"audio": "b.wav", "sentence": "铜质密封条"},
    ]
    assert prepared._cache_writes_enabled is False


def test_prepare_dataset_worker_waits_for_main_cache(tmp_path, monkeypatch):
    from industrial_asr.training import train_lora

    raw_dataset = FakeDataset("raw")
    cached_dataset = FakeDataset("cached")
    cache_dir = tmp_path / "cache"
    calls = {"waits": 0}

    def fake_wait(path, timeout_seconds, poll_seconds):
        calls["waits"] += 1
        assert path == cache_dir
        assert timeout_seconds == 3600
        assert poll_seconds == 5
        cache_dir.mkdir()
        (cache_dir / ".complete").write_text("ok", encoding="utf-8")

    def fake_load_from_disk(path):
        calls["loaded_from_disk"] = path
        return cached_dataset

    fake_datasets = types.ModuleType("datasets")
    fake_datasets.Dataset = FakeDataset
    fake_datasets.load_from_disk = fake_load_from_disk
    monkeypatch.setitem(sys.modules, "datasets", fake_datasets)
    monkeypatch.setattr(train_lora, "_is_main_process", lambda: False)
    monkeypatch.setattr(train_lora, "_wait_for_cache", fake_wait)

    prepared = train_lora._prepare_or_load_dataset(
        dataset=raw_dataset,
        prepare=lambda batch: batch,
        cache_dir=str(cache_dir),
        map_kwargs={"batched": True},
    )

    assert prepared is cached_dataset
    assert calls == {"waits": 1, "loaded_from_disk": str(cache_dir)}
    assert raw_dataset.map_calls == []


def test_prepare_dataset_worker_raises_if_cache_missing_after_wait(tmp_path, monkeypatch):
    from industrial_asr.training import train_lora

    raw_dataset = FakeDataset("raw")
    monkeypatch.setattr(train_lora, "_is_main_process", lambda: False)
    monkeypatch.setattr(train_lora, "_wait_for_cache", lambda *args, **kwargs: None)

    with pytest.raises(FileNotFoundError, match="preprocessed dataset cache not found"):
        train_lora._prepare_or_load_dataset(
            dataset=raw_dataset,
            prepare=lambda batch: batch,
            cache_dir=str(tmp_path / "missing-cache"),
            map_kwargs={"batched": True},
        )


def test_is_main_process_uses_torchrun_rank_environment(monkeypatch):
    from industrial_asr.training import train_lora

    monkeypatch.setenv("RANK", "1")
    assert train_lora._is_main_process() is False

    monkeypatch.setenv("RANK", "0")
    assert train_lora._is_main_process() is True


def test_collator_pads_inputs_and_masks_label_padding():
    from industrial_asr.training.collator import DataCollatorSpeechSeq2SeqWithPadding

    class FakeTokenizer:
        def pad(self, features, return_tensors):
            raise AssertionError("collator should not call tokenizer.pad for labels")

    processor = types.SimpleNamespace(
        feature_extractor=FakeFeatureExtractor(),
        tokenizer=FakeTokenizer(),
    )
    collator = DataCollatorSpeechSeq2SeqWithPadding(processor=processor)

    batch = collator(
        [
            {"input_features": [1, 2], "labels": [10, 11, 0]},
            {"input_features": [3], "labels": [20]},
        ]
    )

    assert batch["input_features"] == "padded-inputs"
    assert batch["labels"].tolist() == [[10, 11, 0], [20, -100, -100]]


def test_collator_strips_start_token_when_all_label_rows_start_with_it():
    from industrial_asr.training.collator import DataCollatorSpeechSeq2SeqWithPadding

    class FakeTokenizer:
        bos_token_id = None

        def convert_tokens_to_ids(self, token):
            assert token == "<|startoftranscript|>"
            return 50258

        def pad(self, features, return_tensors):
            raise AssertionError("collator should not call tokenizer.pad for labels")

    processor = types.SimpleNamespace(
        feature_extractor=FakeFeatureExtractor(),
        tokenizer=FakeTokenizer(),
    )
    collator = DataCollatorSpeechSeq2SeqWithPadding(processor=processor)

    batch = collator(
        [
            {"input_features": [1, 2], "labels": [50258, 10, 11]},
            {"input_features": [3], "labels": [50258, 20]},
        ]
    )

    assert batch["labels"].tolist() == [[10, 11], [20, -100]]


def test_collator_preserves_labels_when_start_token_is_mixed_or_absent():
    from industrial_asr.training.collator import DataCollatorSpeechSeq2SeqWithPadding

    class FakeTokenizer:
        bos_token_id = 50258

        def pad(self, features, return_tensors):
            raise AssertionError("collator should not call tokenizer.pad for labels")

    cases = [
        (
            [[50258, 10], [20, 21]],
            [[50258, 10], [20, 21]],
        ),
        (
            [[10, 11], [20]],
            [[10, 11], [20, -100]],
        ),
    ]
    for padded_ids, expected_labels in cases:
        processor = types.SimpleNamespace(
            feature_extractor=FakeFeatureExtractor(),
            tokenizer=FakeTokenizer(),
        )
        collator = DataCollatorSpeechSeq2SeqWithPadding(processor=processor)

        batch = collator(
            [
                {"input_features": [1, 2], "labels": padded_ids[0]},
                {"input_features": [3], "labels": padded_ids[1]},
            ]
        )

        assert batch["labels"].tolist() == expected_labels


def test_manifest_to_dataset_reads_manifest_as_audio_paths(tmp_path, monkeypatch):
    from industrial_asr.training import train_lora

    audio_path = tmp_path / "sample.wav"
    audio_path.write_bytes(b"")
    manifest_path = tmp_path / "manifest.jsonl"
    manifest_path.write_text(
        json.dumps(
            {
                "audio": str(audio_path),
                "text": "你好",
                "speaker": "spk",
                "domain": "industrial",
                "noise_level": "clean",
                "source": "test",
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    dataset = train_lora.manifest_to_dataset(manifest_path)

    assert len(dataset) == 1
    assert dataset[0] == {"audio": str(audio_path), "sentence": "你好"}


def test_manifest_to_dataset_rebases_old_repo_absolute_audio_paths(tmp_path, monkeypatch):
    from industrial_asr.training import train_lora

    repo_root = tmp_path / "current_repo"
    audio_path = repo_root / "voice_datasets" / "industrial_voice" / "wavs" / "000001.wav"
    audio_path.parent.mkdir(parents=True)
    audio_path.write_bytes(b"")
    old_audio_path = "/old/mount/voice_recognization/voice_datasets/industrial_voice/wavs/000001.wav"
    manifest_path = tmp_path / "manifest.jsonl"
    manifest_path.write_text(
        json.dumps(
            {
                "audio": old_audio_path,
                "text": "供料靴",
                "speaker": "spk",
                "domain": "industrial",
                "noise_level": "clean",
                "source": "test",
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(train_lora, "REPO_ROOT", repo_root)

    dataset = train_lora.manifest_to_dataset(manifest_path)

    assert dataset[0] == {"audio": str(audio_path), "sentence": "供料靴"}


def test_stage2_manifest_audio_paths_are_readable_when_available():
    from industrial_asr.training import train_lora

    manifest_path = Path("voice_datasets/manifests/train_stage2_weighted.jsonl")
    if not manifest_path.exists():
        pytest.skip("stage2 manifest is not available in this checkout")

    dataset = train_lora.manifest_to_dataset(manifest_path)

    for index in range(min(len(dataset), 16)):
        audio_path = dataset[index]["audio"]
        assert Path(audio_path).exists(), audio_path
        sf.info(audio_path)


def test_manifest_to_dataset_accepts_weighted_manifest_metadata(tmp_path):
    from industrial_asr.training import train_lora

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

    dataset = train_lora.manifest_to_dataset(manifest_path)

    assert len(dataset) == 1
    assert dataset[0] == {"audio": str(audio_path), "sentence": "供料靴底板"}
