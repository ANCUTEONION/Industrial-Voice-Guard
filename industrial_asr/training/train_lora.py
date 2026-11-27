"""Train a Whisper LoRA adapter from JSONL manifests."""

from __future__ import annotations

import argparse
import errno
import hashlib
import inspect
import json
import os
import pickle
import shutil
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import yaml

os.environ.setdefault("NUMBA_DISABLE_CACHE", "1")

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from industrial_asr.data.manifest import read_manifest
from industrial_asr.training.collator import DataCollatorSpeechSeq2SeqWithPadding


REPO_ROOT = Path(__file__).resolve().parents[2]
PATH_CONFIG_KEYS = (
    "model_name_or_path",
    "adapter_name_or_path",
    "train_manifest",
    "valid_manifest",
    "output_dir",
    "preprocessed_train_cache_dir",
    "preprocessed_valid_cache_dir",
    "resume_from_checkpoint",
)


def manifest_to_dataset(path: str | Path) -> Any:
    """读取 manifest，返回 PyTorch Dataset（按需加载音频，不预计算特征）。"""
    import torch.utils.data

    try:
        rows = read_manifest(path, validate_audio=False)
        payload = [
            {"audio": _resolve_manifest_audio_path(row.audio), "sentence": row.text}
            for row in rows
        ]
    except TypeError:
        payload = _read_training_manifest_alias_records(path)

    class ManifestAudioDataset(torch.utils.data.Dataset):
        def __init__(self, data):
            self._data = data

        def __len__(self):
            return len(self._data)

        def __getitem__(self, idx):
            return self._data[idx]

    return ManifestAudioDataset(payload)


def _read_training_manifest_alias_records(path: str | Path) -> list[dict[str, str]]:
    """Read richer JSONL manifests that use FunASR-style field names."""
    manifest_path = Path(path)
    payload: list[dict[str, str]] = []
    for line_number, line in enumerate(
        manifest_path.read_text(encoding="utf-8").splitlines(),
        start=1,
    ):
        if not line.strip():
            continue
        record = json.loads(line)
        if not isinstance(record, dict):
            raise ValueError(f"{manifest_path}: line {line_number}: expected JSON object")
        audio = _first_present(record, ("audio", "source", "audio_path"))
        sentence = _first_present(record, ("text", "reference_text", "target"))
        if audio is None:
            raise ValueError(f"{manifest_path}: line {line_number}: missing audio field")
        if sentence is None:
            raise ValueError(f"{manifest_path}: line {line_number}: missing text field")
        payload.append(
            {
                "audio": _resolve_manifest_audio_path(str(audio)),
                "sentence": str(sentence),
            }
        )
    if not payload:
        raise ValueError(f"{manifest_path}: no records found")
    return payload


def _first_present(record: dict[str, Any], fields: tuple[str, ...]) -> Any:
    for field in fields:
        value = record.get(field)
        if value not in (None, ""):
            return value
    return None


def _resolve_manifest_audio_path(audio_path: str) -> str:
    """Resolve stale repo-absolute manifest paths after moving the workspace."""
    path = Path(audio_path).expanduser()
    if path.exists():
        return str(path)

    # Treat POSIX-absolute paths (leading "/") as absolute so rebasing works on
    # Windows, where Path("/old/mount/...").is_absolute() is False.
    is_posix_absolute = isinstance(audio_path, str) and audio_path.startswith("/")
    if not path.is_absolute() and not is_posix_absolute:
        repo_relative = REPO_ROOT / path
        if repo_relative.exists():
            return str(repo_relative)
        return str(path)

    parts = path.parts
    for anchor in ("voice_datasets", "data"):
        if anchor not in parts:
            continue
        rebased = REPO_ROOT.joinpath(*parts[parts.index(anchor):])
        if rebased.exists():
            return str(rebased)
    return str(path)


def train(config_path: str | Path) -> None:
    """Run Whisper LoRA fine-tuning from a YAML config."""

    config = _load_and_preflight_config(config_path)
    _log_main_process(f"config loaded from {config_path}")
    _log_main_process(f"output_dir={config['output_dir']}")
    _log_main_process("importing training dependencies")

    from peft import LoraConfig, PeftModel, TaskType, get_peft_model
    from transformers import (
        Seq2SeqTrainer,
        Seq2SeqTrainingArguments,
        WhisperForConditionalGeneration,
        WhisperProcessor,
    )

    _log_main_process("loading Whisper processor and model")
    processor = WhisperProcessor.from_pretrained(
        config["model_name_or_path"],
        language=config["language"],
        task=config["task"],
    )
    model = WhisperForConditionalGeneration.from_pretrained(
        config["model_name_or_path"],
    )
    model.config.forced_decoder_ids = None
    model.config.suppress_tokens = []
    model.config.use_cache = False
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )

    if config.get("adapter_name_or_path"):
        model = PeftModel.from_pretrained(
            model,
            config["adapter_name_or_path"],
            is_trainable=True,
        )
    else:
        lora_config = LoraConfig(
            task_type=TaskType.SEQ_2_SEQ_LM,
            r=config["lora_r"],
            lora_alpha=config["lora_alpha"],
            lora_dropout=config["lora_dropout"],
            target_modules=config["target_modules"],
            bias="none",
        )
        model = get_peft_model(model, lora_config)

    _log_main_process("loading manifests")
    train_dataset = manifest_to_dataset(config["train_manifest"])
    valid_dataset = manifest_to_dataset(config["valid_manifest"])
    _log_main_process(
        f"loaded manifests: train={len(train_dataset)}, valid={len(valid_dataset)}"
    )

    def prepare(batch: dict[str, Any]) -> dict[str, Any]:
        audio_arrays = []
        for audio_path in batch["audio"]:
            try:
                audio_arrays.append(_load_audio_array(audio_path, sampling_rate=16000))
            except Exception as exc:
                raise RuntimeError(f"failed to load audio for preprocessing: {audio_path}") from exc
        batch["input_features"] = processor.feature_extractor(
            audio_arrays,
            sampling_rate=16000,
        ).input_features
        batch["labels"] = processor.tokenizer(batch["sentence"]).input_ids
        return batch

    preprocess_num_proc = int(config.get("preprocess_num_proc", 1))
    map_kwargs = {
        "batched": True,
        "batch_size": int(config.get("preprocess_batch_size", 16)),
    }
    if preprocess_num_proc > 1:
        map_kwargs["num_proc"] = preprocess_num_proc

    train_dataset = _prepare_or_load_dataset(
        dataset=train_dataset,
        prepare=prepare,
        cache_dir=config.get("preprocessed_train_cache_dir"),
        map_kwargs=map_kwargs,
        processor=processor,
        cache_mode=str(config.get("preprocessed_cache_mode", "eager")),
    )
    valid_dataset = _prepare_or_load_dataset(
        dataset=valid_dataset,
        prepare=prepare,
        cache_dir=config.get("preprocessed_valid_cache_dir"),
        map_kwargs=map_kwargs,
        processor=processor,
        cache_mode=str(config.get("preprocessed_cache_mode", "eager")),
    )

    training_args = _build_training_arguments(Seq2SeqTrainingArguments, config)
    trainer = Seq2SeqTrainer(
        args=training_args,
        model=model,
        train_dataset=train_dataset,
        eval_dataset=valid_dataset,
        data_collator=DataCollatorSpeechSeq2SeqWithPadding(processor=processor),
    )
    _patch_whisper_forward_for_trainer(model)
    _log_main_process("starting trainer.train()")
    trainer.train(resume_from_checkpoint=config.get("resume_from_checkpoint"))
    trainer.save_model(config["output_dir"])
    processor.save_pretrained(config["output_dir"])


def _load_config(config_path: str | Path) -> dict[str, Any]:
    with Path(config_path).open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)
    if not isinstance(config, dict):
        raise ValueError("training config must be a YAML mapping")
    return config


def _load_and_preflight_config(config_path: str | Path) -> dict[str, Any]:
    config = _load_config(config_path)
    config = _resolve_training_paths(config)
    _validate_training_paths(config)
    _preflight_training_environment(config)
    return config


def preflight(config_path: str | Path) -> None:
    config = _load_and_preflight_config(config_path)
    _log_main_process(f"preflight ok: output_dir={config['output_dir']}")


def _resolve_training_paths(config: dict[str, Any]) -> dict[str, Any]:
    resolved = dict(config)
    for key in PATH_CONFIG_KEYS:
        if key not in resolved:
            continue
        value = resolved[key]
        if not isinstance(value, str) or _is_remote_model_id(value):
            continue
        path = Path(value).expanduser()
        if not path.is_absolute():
            path = REPO_ROOT / path
        resolved[key] = str(path)
    return resolved


def _is_remote_model_id(value: str) -> bool:
    if "://" in value:
        return True
    path = Path(value).expanduser()
    return not path.is_absolute() and len(path.parts) == 2 and path.parts[0] not in {".", "..", "models"}


def _validate_training_paths(config: dict[str, Any]) -> None:
    model_path = config["model_name_or_path"]
    if not _is_remote_model_id(str(model_path)) and not Path(model_path).exists():
        raise FileNotFoundError(f"model_name_or_path not found: {model_path}")
    for key in ("train_manifest", "valid_manifest"):
        path = Path(config[key])
        if not path.exists():
            raise FileNotFoundError(f"{key} not found: {path}")


def _preflight_training_environment(config: dict[str, Any]) -> None:
    errors = []
    cuda_devices = _cuda_device_count()
    if config.get("fp16") and cuda_devices < 1:
        errors.append(
            "CUDA is not available, but fp16 training is enabled. "
            "Check NVIDIA driver status with nvidia-smi before launching training."
        )

    world_size = int(os.environ.get("WORLD_SIZE", "1") or "1")
    if world_size > 1 and cuda_devices < 1:
        errors.append(
            f"distributed training requested WORLD_SIZE={world_size}, "
            "but no CUDA devices are visible to PyTorch."
        )

    for key in (
        "output_dir",
        "preprocessed_train_cache_dir",
        "preprocessed_valid_cache_dir",
    ):
        value = config.get(key)
        if value:
            try:
                _validate_writable_target(Path(value), key)
            except RuntimeError as exc:
                errors.append(str(exc))

    if errors:
        raise RuntimeError("training preflight failed:\n- " + "\n- ".join(errors))


def _cuda_device_count() -> int:
    try:
        import torch
    except ImportError:
        return 0
    if not torch.cuda.is_available():
        return 0
    return torch.cuda.device_count()


def _validate_writable_target(path: Path, label: str) -> None:
    target = path if path.exists() and path.is_dir() else path.parent
    while not target.exists() and target != target.parent:
        target = target.parent
    if not target.exists() or not os.access(target, os.W_OK):
        raise RuntimeError(
            f"{label} is not writable: {path} "
            f"(nearest existing path checked: {target})"
        )


def _log_main_process(message: str) -> None:
    if _is_main_process():
        print(f"[train_lora] {message}", flush=True)


def _load_audio_array(audio_path: str | Path, sampling_rate: int = 16000) -> Any:
    import numpy as np
    import soundfile as sf
    from scipy.signal import resample_poly

    if isinstance(audio_path, (list, tuple)):
        audio_path = audio_path[0]
    if _looks_like_iso_media(audio_path):
        array, source_rate = _load_audio_array_with_pyav(audio_path)
    else:
        try:
            array, source_rate = sf.read(str(audio_path), dtype="float32", always_2d=False)
        except Exception:
            array, source_rate = _load_audio_array_with_pyav(audio_path)
    if getattr(array, "ndim", 1) == 2:
        array = array.mean(axis=1)
    if source_rate != sampling_rate:
        gcd = np.gcd(source_rate, sampling_rate)
        array = resample_poly(array, sampling_rate // gcd, source_rate // gcd).astype("float32")
    return array


def _looks_like_iso_media(audio_path: str | Path) -> bool:
    try:
        with Path(audio_path).open("rb") as file:
            header = file.read(12)
    except OSError:
        return False
    return len(header) >= 12 and header[4:8] == b"ftyp"


def _load_audio_array_with_pyav(audio_path: str | Path) -> Any:
    import numpy as np
    import av

    container = av.open(str(audio_path))
    arrays = []
    source_rate = None
    try:
        for frame in container.decode(audio=0):
            source_rate = frame.sample_rate
            frame_array = frame.to_ndarray().astype("float32")
            if frame_array.ndim == 2:
                if frame_array.shape[0] <= 8 and frame_array.shape[0] <= frame_array.shape[1]:
                    frame_array = frame_array.mean(axis=0)
                else:
                    frame_array = frame_array.mean(axis=1)
            arrays.append(frame_array.reshape(-1))
    finally:
        container.close()
    if not arrays or source_rate is None:
        raise ValueError(f"no decodable audio stream found: {audio_path}")
    return np.concatenate(arrays).astype("float32"), int(source_rate)


def _prepare_or_load_dataset(
    dataset: Any,
    prepare: Any,
    cache_dir: str | Path | None,
    map_kwargs: dict[str, Any],
    processor: Any = None,
    cache_mode: str = "eager",
) -> Any:
    if cache_dir is not None and isinstance(cache_dir, (str, Path)):
        cache_path = Path(str(cache_dir))
        if cache_path.name:
            normalized_mode = cache_mode.lower()
            if normalized_mode == "eager":
                from datasets import Dataset
                hf_ds = Dataset.from_list([dict(d) for d in dataset])
                return _prepare_or_load_cached(hf_ds, prepare, cache_path, map_kwargs)
            if normalized_mode == "lazy":
                if processor is None:
                    raise ValueError("processor is required for lazy preprocessed cache")
                return _DiskCachedLazyAudioDataset(dataset, processor, cache_path)
            raise ValueError(f"unknown preprocessed cache mode: {cache_mode}")
    # 懒加载 PyTorch Dataset：按需解码音频提取特征
    return _LazyAudioDataset(dataset, processor)


def _LazyAudioDataset(pytorch_ds: Any, processor: Any) -> Any:
    """包装 PyTorch Dataset，__getitem__ 时按需加载音频 → 提取特征 → tokenize。"""
    import torch.utils.data

    transform = _make_lazy_transform(processor)

    class _Wrapper(torch.utils.data.Dataset):
        def __init__(self, ds, fn):
            self._ds = ds
            self._fn = fn

        def __len__(self):
            return len(self._ds)

        def __getitem__(self, idx):
            return self._fn(self._ds[idx])

    return _Wrapper(pytorch_ds, transform)


class _DiskCachedLazyAudioDataset:
    """PyTorch Dataset wrapper that caches transformed samples individually."""

    def __init__(self, pytorch_ds: Any, processor: Any, cache_dir: str | Path):
        self._ds = pytorch_ds
        self._transform = _make_lazy_transform(processor)
        self._cache_dir = Path(cache_dir)
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        self._cache_writes_enabled = True

    def __len__(self):
        return len(self._ds)

    def __getitem__(self, idx):
        row = self._ds[idx]
        cache_path = self._cache_path(row)
        if cache_path.exists():
            with cache_path.open("rb") as file:
                return pickle.load(file)

        sample = self._transform(row)
        if self._cache_writes_enabled:
            try:
                self._write_cache(cache_path, sample)
            except OSError as exc:
                if exc.errno != errno.ENOSPC:
                    raise
                self._cache_writes_enabled = False
                warnings.warn(
                    f"preprocessed cache disabled because the cache device is full: "
                    f"{self._cache_dir}",
                    RuntimeWarning,
                    stacklevel=2,
                )
        return sample

    def _cache_path(self, row: dict[str, Any]) -> Path:
        payload = json_safe_hash_payload(row)
        digest = hashlib.sha1(payload.encode("utf-8")).hexdigest()
        return self._cache_dir / f"{digest}.pkl"

    def _write_cache(self, cache_path: Path, sample: dict[str, Any]) -> None:
        tmp_path = cache_path.with_name(
            f".{cache_path.name}.{os.getpid()}.{time.time_ns()}.tmp"
        )
        try:
            with tmp_path.open("wb") as file:
                pickle.dump(sample, file, protocol=pickle.HIGHEST_PROTOCOL)
            os.replace(tmp_path, cache_path)
        except BaseException:
            if tmp_path.exists():
                tmp_path.unlink()
            raise


def json_safe_hash_payload(row: dict[str, Any]) -> str:
    payload = {
        "audio": row.get("audio"),
        "sentence": row.get("sentence"),
    }
    return yaml.safe_dump(payload, allow_unicode=True, sort_keys=True)


def _make_lazy_transform(processor: Any) -> Any:
    """创建 per-row 懒加载 transform：按需读音频 → 提取 mel 特征 → tokenize 文本。"""
    import numpy as np

    def transform_row(row: dict[str, Any]) -> dict[str, Any]:
        import soundfile as sf
        from scipy.signal import resample_poly

        audio_path = row["audio"]
        if isinstance(audio_path, (list, tuple)):
            audio_path = audio_path[0]
        try:
            arr, src_rate = sf.read(str(audio_path), dtype="float32", always_2d=False)
        except Exception as exc:
            raise RuntimeError(f"failed to load audio for lazy preprocessing: {audio_path}") from exc
        if getattr(arr, "ndim", 1) == 2:
            arr = arr.mean(axis=1)
        if src_rate != 16000:
            g = np.gcd(src_rate, 16000)
            arr = resample_poly(arr, 16000 // g, src_rate // g).astype("float32")

        input_features = processor.feature_extractor(
            [arr], sampling_rate=16000
        ).input_features[0]
        labels = processor.tokenizer(row["sentence"]).input_ids
        return {"input_features": input_features, "labels": labels}

    return transform_row


def _prepare_or_load_cached(
    dataset: Any,
    prepare: Any,
    cache_dir: str | Path,
    map_kwargs: dict[str, Any],
) -> Any:
    from datasets import load_from_disk

    cache_path = Path(cache_dir)
    complete_marker = cache_path / ".complete"
    if complete_marker.exists():
        return load_from_disk(str(cache_path))

    if _is_main_process():
        if cache_path.exists():
            shutil.rmtree(cache_path)
        prepared = dataset.map(
            prepare,
            remove_columns=dataset.column_names,
            **map_kwargs,
        )
        prepared.save_to_disk(str(cache_path))
        cache_path.mkdir(parents=True, exist_ok=True)
        complete_marker.write_text("ok\n", encoding="utf-8")
        return prepared

    _wait_for_cache(cache_path, timeout_seconds=3600, poll_seconds=5)
    if not complete_marker.exists():
        raise FileNotFoundError(f"preprocessed dataset cache not found: {cache_path}")
    return load_from_disk(str(cache_path))


def _is_main_process() -> bool:
    rank = os.environ.get("RANK")
    if rank is not None:
        return rank == "0"
    try:
        import torch.distributed as dist
    except ImportError:
        return True
    if not dist.is_available() or not dist.is_initialized():
        return True
    return dist.get_rank() == 0


def _wait_for_cache(cache_path: Path, timeout_seconds: int, poll_seconds: int) -> None:
    complete_marker = cache_path / ".complete"
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        if complete_marker.exists():
            return
        time.sleep(poll_seconds)


def _patch_whisper_forward_for_trainer(model: Any) -> None:
    base_model = getattr(getattr(model, "base_model", None), "model", None)
    if base_model is None or not hasattr(base_model, "forward"):
        return
    whisper_forward = base_model.forward
    whisper_valid = {
        "input_features",
        "attention_mask",
        "decoder_input_ids",
        "decoder_attention_mask",
        "head_mask",
        "decoder_head_mask",
        "cross_attn_head_mask",
        "encoder_outputs",
        "past_key_values",
        "decoder_inputs_embeds",
        "decoder_position_ids",
        "labels",
        "use_cache",
        "output_attentions",
        "output_hidden_states",
        "return_dict",
        "cache_position",
    }

    def safe_forward(*args, **kwargs):
        kwargs = {key: value for key, value in kwargs.items() if key in whisper_valid}
        return whisper_forward(*args, **kwargs)

    base_model.forward = safe_forward


def _build_training_arguments(arguments_class: type, config: dict[str, Any]) -> Any:
    kwargs = {
        "output_dir": config["output_dir"],
        "max_steps": config["max_steps"],
        "learning_rate": config["learning_rate"],
        "warmup_steps": config["warmup_steps"],
        "per_device_train_batch_size": config["per_device_train_batch_size"],
        "per_device_eval_batch_size": config["per_device_eval_batch_size"],
        "gradient_accumulation_steps": config["gradient_accumulation_steps"],
        "fp16": bool(config["fp16"]),
        "eval_steps": config["eval_steps"],
        "save_steps": config["save_steps"],
        "logging_steps": config["logging_steps"],
        "save_strategy": "steps",
        "report_to": "none",
        "remove_unused_columns": False,
        "predict_with_generate": False,
        "label_names": ["labels"],
    }
    if config.get("num_train_epochs") is not None:
        kwargs["num_train_epochs"] = config["num_train_epochs"]
    if "dataloader_num_workers" in config:
        kwargs["dataloader_num_workers"] = int(config["dataloader_num_workers"])
    kwargs["ddp_find_unused_parameters"] = False
    strategy_name = _evaluation_strategy_argument(arguments_class)
    kwargs[strategy_name] = "steps"
    return arguments_class(**kwargs)


def _evaluation_strategy_argument(arguments_class: type) -> str:
    parameters = inspect.signature(arguments_class).parameters
    if "evaluation_strategy" in parameters:
        return "evaluation_strategy"
    return "eval_strategy"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train a Whisper medium LoRA adapter.",
    )
    parser.add_argument("--config", required=True)
    parser.add_argument(
        "--preflight-only",
        action="store_true",
        help="validate config, CUDA visibility, and writable output/cache paths without training",
    )
    args = parser.parse_args()
    if args.preflight_only:
        preflight(Path(args.config))
        return
    train(Path(args.config))


if __name__ == "__main__":
    main()
