"""Prepare FunASR training configs for SenseVoice and Paraformer."""

from __future__ import annotations

import argparse
import json
import math
import os
import shlex
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "funasr_training.yaml"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "configs" / "funasr_training"
DEFAULT_PYTHON = os.environ.get("PYTHON_BIN", "python")
DEFAULT_PARA_MODEL = "iic/speech_paraformer-large_asr_nat-zh-cn-16k-common-vocab8404-pytorch"
REQUIRED_FIELDS = {"key", "source", "target", "source_len", "target_len"}
SENSEVOICE_FIELDS = {"prompt", "text_language", "with_or_wo_itn"}


def _as_repo_relative(path: str | Path) -> str:
    path = Path(path)
    try:
        return path.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def _resolve_manifest(manifest_dir: str | Path, model_name: str, split: str) -> str:
    # Use POSIX separators so FunASR config paths stay consistent across platforms.
    return (Path(manifest_dir) / f"{model_name}_{split}.jsonl").as_posix()


@dataclass(frozen=True)
class FunASRTrainingJob:
    name: str
    model_id: str
    train_manifest: str
    valid_manifest: str
    output_dir: str
    epochs: int = 2
    num_gpus: int = 2
    seed: int = 2026
    python: str = DEFAULT_PYTHON
    lora_only: bool = False
    lora_list: list[str] = field(default_factory=lambda: ["q", "k", "v", "o"])
    lora_rank: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    learning_rate: float = 2e-5

    def to_funasr_config(self) -> dict[str, Any]:
        dataset_conf: dict[str, Any] = {
            "index_ds": "IndexDSJsonlRankFull",
            "IndexDSJsonl": "IndexDSJsonlRankFull",
            "shuffle": True,
            "num_workers": 4,
        }
        train_conf: dict[str, Any] = {
            "max_epoch": self.epochs,
            "keep_nbest_models": 3,
            "avg_nbest_model": 3,
            "log_interval": 100,
            "validate_interval": 5000,
            "save_checkpoint_interval": 5000,
            "avg_keep_nbest_models_type": "loss",
            "use_fp16": True,
            "accum_grad": 2,
            "grad_clip": 5,
            "resume": True,
        }
        config: dict[str, Any] = {
            "seed": self.seed,
            "model": self.model_id,
            "hub": "ms",
            "check_latest": False,
            "output_dir": self.output_dir,
            "train_data_set_list": self.train_manifest,
            "valid_data_set_list": self.valid_manifest,
            "dataset_conf": dataset_conf,
            "train_conf": train_conf,
            "optim_conf": {"lr": self.learning_rate},
            "lora_only": self.lora_only,
            "lora_bias": "none",
        }
        if self.name == "sensevoice":
            sensevoice_batch_size = 3000
            dataset_conf.update(
                {
                    "batch_sampler": "EspnetStyleBatchSampler",
                    "batch_type": "token",
                    "batch_size": sensevoice_batch_size,
                    "data_split_num": 8,
                    "max_token_length": 2000,
                    "min_token_length": 0,
                    "max_source_length": 2000,
                    "min_source_length": 1,
                    "max_target_length": 220,
                    "min_target_length": 0,
                    "retry": 20,
                }
            )
            train_conf["use_fp16"] = False
            train_conf["accum_grad"] = max(2, math.ceil(56000 / (sensevoice_batch_size * self.num_gpus)))
        elif self.name == "paraformer":
            dataset_conf.update(
                {
                    "batch_sampler": "DynamicBatchLocalShuffleSampler",
                    "batch_type": "example",
                    "batch_size": 4,
                    "buffer_size": 500,
                    "max_token_length": 2048,
                }
            )
            train_conf["use_fp16"] = False
            config["scheduler_conf"] = {"warmup_steps": 500}

            def lora_conf() -> dict[str, Any]:
                return {
                    "lora_list": list(self.lora_list),
                    "lora_rank": self.lora_rank,
                    "lora_alpha": self.lora_alpha,
                    "lora_dropout": self.lora_dropout,
                }

            config["encoder_conf"] = lora_conf()
            config["decoder_conf"] = lora_conf()
            config["train_conf"]["unused_parameters"] = True
            config["train_conf"]["find_unused_parameters"] = True
        else:
            raise ValueError(f"unsupported FunASR model job: {self.name}")
        return config


def build_training_jobs(config: dict[str, Any]) -> list[FunASRTrainingJob]:
    seed = int(config.get("seed", 2026))
    epochs = int(config.get("epochs", 2))
    num_gpus = int(config.get("num_gpus", 2))
    python = str(config.get("python", DEFAULT_PYTHON))
    manifest_dir = str(config.get("manifest_dir", "voice_datasets/manifests/funasr"))
    output_root = Path(str(config.get("output_root", "outputs/models/funasr")))
    models = config.get(
        "models",
        {"sensevoice": {"enabled": True}, "paraformer": {"enabled": True}},
    )

    jobs: list[FunASRTrainingJob] = []
    for name in ("sensevoice", "paraformer"):
        section = models.get(name, {})
        if section.get("enabled", True) is False:
            continue
        model_id = str(
            section.get(
                "model_id",
                "iic/SenseVoiceSmall" if name == "sensevoice" else DEFAULT_PARA_MODEL,
            )
        )
        jobs.append(
            _job_from_section(
                name=name,
                section=section,
                model_id=model_id,
                manifest_dir=manifest_dir,
                output_root=output_root,
                epochs=epochs,
                num_gpus=num_gpus,
                seed=seed,
                python=python,
            )
        )
    return jobs


def _job_from_section(
    name: str,
    section: dict[str, Any],
    model_id: str,
    manifest_dir: str,
    output_root: Path,
    epochs: int,
    num_gpus: int,
    seed: int,
    python: str,
) -> FunASRTrainingJob:
    default_output_name = (
        "sensevoice-industrial-finetune"
        if name == "sensevoice"
        else f"{name}-industrial-lora"
    )
    return FunASRTrainingJob(
        name=name,
        model_id=model_id,
        train_manifest=str(
            section.get("train_manifest", _resolve_manifest(manifest_dir, name, "train"))
        ),
        valid_manifest=str(
            section.get("valid_manifest", _resolve_manifest(manifest_dir, name, "valid"))
        ),
        output_dir=str(section.get("output_dir", output_root / default_output_name)),
        epochs=epochs,
        num_gpus=num_gpus,
        seed=seed,
        python=python,
        lora_only=bool(section.get("lora_only", name == "paraformer")),
        learning_rate=float(
            section.get("learning_rate", 2e-5 if name == "sensevoice" else 1e-4)
        ),
    )


def validate_manifest_schema(path: str | Path, model_name: str, validate_audio: bool = True) -> None:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    required = set(REQUIRED_FIELDS)
    if model_name == "sensevoice":
        required |= SENSEVOICE_FIELDS

    with path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            record = json.loads(line)
            if "text" in record:
                raise ValueError(f"{path}:{line_number} contains forbidden field 'text'")
            missing = sorted(required - set(record))
            if missing:
                raise ValueError(f"{path}:{line_number} missing fields: {', '.join(missing)}")
            if model_name == "paraformer" and SENSEVOICE_FIELDS & set(record):
                fields = ", ".join(sorted(SENSEVOICE_FIELDS & set(record)))
                raise ValueError(
                    f"{path}:{line_number} paraformer manifest contains SenseVoice fields: {fields}"
                )
            if validate_audio and not Path(str(record["source"])).exists():
                raise FileNotFoundError(f"{path}:{line_number} source not found: {record['source']}")


def render_train_command(job: FunASRTrainingJob, config_path: str | Path) -> str:
    config_path = Path(config_path)
    config_dir = _as_repo_relative(config_path.parent)
    config_name = config_path.stem
    devices = ",".join(str(index) for index in range(job.num_gpus))
    command = [
        job.python,
        "-m",
        "torch.distributed.run",
        "--standalone",
        f"--nproc_per_node={job.num_gpus}",
        "scripts/train_funasr_stable.py",
        "--config-path",
        config_dir,
        "--config-name",
        config_name,
    ]
    return "CUDA_VISIBLE_DEVICES=" + devices + " " + " ".join(shlex.quote(part) for part in command)


def write_training_configs(
    jobs: list[FunASRTrainingJob],
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
) -> dict[str, Path]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs: dict[str, Path] = {}
    command_lines = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        "",
        "# Generated by scripts/prepare_funasr_training.py",
        "# Keep user site-packages disabled so sjc_asr uses its CUDA torch instead of ~/.local CPU torch.",
        "",
    ]
    for job in jobs:
        config_path = output_dir / f"{job.name}.yaml"
        config_path.write_text(
            yaml.safe_dump(job.to_funasr_config(), allow_unicode=True, sort_keys=False),
            encoding="utf-8",
        )
        outputs[f"{job.name}_config"] = config_path
        command_lines.append(f"# {job.name} ({job.epochs} epochs)")
        command_lines.append("PYTHONNOUSERSITE=1 " + render_train_command(job, config_path))
        command_lines.append("")

    commands_path = output_dir / "run_commands.sh"
    commands_path.write_text("\n".join(command_lines), encoding="utf-8")
    commands_path.chmod(commands_path.stat().st_mode | 0o755)
    outputs["commands"] = commands_path
    return outputs


def _load_config(path: str | Path) -> dict[str, Any]:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare SenseVoice/Paraformer FunASR training configs.")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--skip-manifest-validation", action="store_true")
    args = parser.parse_args()

    jobs = build_training_jobs(_load_config(args.config))
    if not args.skip_manifest_validation:
        for job in jobs:
            validate_manifest_schema(job.train_manifest, job.name)
            validate_manifest_schema(job.valid_manifest, job.name)
    outputs = write_training_configs(jobs, args.output_dir)
    for name, path in sorted(outputs.items()):
        print(f"{name}: {path}")


if __name__ == "__main__":
    main()
