import json
import sys
from pathlib import Path

import yaml

from scripts.prepare_funasr_training import (
    DEFAULT_PARA_MODEL,
    build_training_jobs,
    render_train_command,
    validate_manifest_schema,
    write_training_configs,
)


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n",
        encoding="utf-8",
    )


def test_build_training_jobs_defaults_to_two_epoch_configs(tmp_path: Path):
    config = {
        "seed": 2026,
        "num_gpus": 2,
        "epochs": 2,
        "output_root": "outputs/models/funasr",
        "manifest_dir": "voice_datasets/manifests/funasr",
        "models": {
            "sensevoice": {"enabled": True, "model_id": "iic/SenseVoiceSmall"},
            "paraformer": {"enabled": True},
        },
    }

    jobs = build_training_jobs(config)

    assert [job.name for job in jobs] == ["sensevoice", "paraformer"]
    sensevoice = jobs[0].to_funasr_config()
    paraformer = jobs[1].to_funasr_config()

    assert sensevoice["train_conf"]["max_epoch"] == 2
    assert paraformer["train_conf"]["max_epoch"] == 2
    assert paraformer["model"] == DEFAULT_PARA_MODEL
    assert "seaco" not in paraformer["model"].lower()
    assert "is_training" not in sensevoice
    assert "is_training" not in paraformer
    assert sensevoice["train_conf"]["validate_interval"] == 5000
    assert sensevoice["train_conf"]["save_checkpoint_interval"] == 5000
    assert sensevoice["train_conf"]["avg_keep_nbest_models_type"] == "loss"
    assert sensevoice["train_conf"]["use_fp16"] is False
    assert paraformer["train_conf"]["use_fp16"] is False
    assert paraformer["scheduler_conf"]["warmup_steps"] == 500
    assert sensevoice["dataset_conf"]["batch_size"] == 3000
    assert sensevoice["train_conf"]["accum_grad"] == 10
    assert sensevoice["train_conf"]["grad_clip"] == 5
    assert "valid_interval" not in sensevoice["train_conf"]
    assert paraformer["train_conf"]["find_unused_parameters"] is True
    assert sensevoice["lora_only"] is False
    assert paraformer["lora_only"] is True
    assert sensevoice["optim_conf"]["lr"] == 0.00002
    assert paraformer["encoder_conf"]["lora_list"] == ["q", "k", "v", "o"]
    assert paraformer["decoder_conf"]["lora_list"] == ["q", "k", "v", "o"]
    assert "seaco_decoder_conf" not in paraformer
    assert paraformer.get("dataset") != "AudioDatasetHotword"
    assert sensevoice["train_data_set_list"] == "voice_datasets/manifests/funasr/sensevoice_train.jsonl"
    assert paraformer["train_data_set_list"] == "voice_datasets/manifests/funasr/paraformer_train.jsonl"
    assert sensevoice["dataset_conf"]["index_ds"] == "IndexDSJsonlRankFull"
    assert paraformer["dataset_conf"]["index_ds"] == "IndexDSJsonlRankFull"


def test_write_training_configs_writes_yaml_and_run_commands(tmp_path: Path):
    jobs = build_training_jobs(
        {
            "num_gpus": 2,
            "epochs": 2,
            "output_root": str(tmp_path / "models"),
            "manifest_dir": str(tmp_path / "manifests"),
            "models": {
                "sensevoice": {"enabled": True, "model_id": "iic/SenseVoiceSmall"},
                "paraformer": {"enabled": False},
            },
        }
    )

    outputs = write_training_configs(jobs, tmp_path / "configs")

    config_path = outputs["sensevoice_config"]
    command_path = outputs["commands"]
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    commands = command_path.read_text(encoding="utf-8")

    assert config["train_conf"]["max_epoch"] == 2
    assert config["train_conf"]["validate_interval"] == 5000
    assert config["train_conf"]["save_checkpoint_interval"] == 5000
    assert config["train_conf"]["use_fp16"] is False
    assert config["output_dir"] == str(tmp_path / "models" / "sensevoice-industrial-finetune")
    assert "PYTHONNOUSERSITE=1" in commands
    assert "python -m torch.distributed.run --standalone --nproc_per_node=2" in commands
    assert "scripts/train_funasr_stable.py" in commands
    assert "-m funasr.bin.train_ds" not in commands
    try:
        relative_config_dir = config_path.parent.resolve().relative_to(Path.cwd().resolve())
    except ValueError:
        # tmp_path may be on a different drive than cwd (Windows), where
        # Path.relative_to raises; fall back to the absolute path, matching
        # _as_repo_relative's behaviour.
        relative_config_dir = config_path.parent.resolve()
    assert f"--config-path {Path(relative_config_dir).as_posix()}" in commands
    assert "--config-name sensevoice" in commands
    # Unix execute bit is not meaningful on Windows (NTFS has no such bit);
    # chmod in write_training_configs is a no-op there. Skip on win32.
    if sys.platform != "win32":
        assert command_path.stat().st_mode & 0o111


def test_validate_manifest_schema_accepts_model_specific_fields(tmp_path: Path):
    sensevoice_path = tmp_path / "sensevoice_train.jsonl"
    paraformer_path = tmp_path / "paraformer_train.jsonl"
    base = {
        "key": "k1",
        "source": str(tmp_path / "a.wav"),
        "target": "压片机的供料靴底板调整",
        "source_len": 10,
        "target_len": 12,
    }
    Path(base["source"]).write_bytes(b"fake")
    _write_jsonl(
        sensevoice_path,
        [{**base, "prompt": "<|ASR|>", "text_language": "<|zh|>", "with_or_wo_itn": "<|withitn|>"}],
    )
    _write_jsonl(paraformer_path, [base])

    validate_manifest_schema(sensevoice_path, "sensevoice")
    validate_manifest_schema(paraformer_path, "paraformer")


def test_validate_manifest_schema_rejects_text_field(tmp_path: Path):
    manifest = tmp_path / "bad.jsonl"
    _write_jsonl(
        manifest,
        [
            {
                "key": "k1",
                "source": "a.wav",
                "target": "文本",
                "text": "FunASR 会把 text 当 SFT 字段",
                "source_len": 1,
                "target_len": 2,
            }
        ],
    )

    try:
        validate_manifest_schema(manifest, "paraformer")
    except ValueError as exc:
        assert "forbidden field 'text'" in str(exc)
    else:
        raise AssertionError("validate_manifest_schema should reject FunASR text field")


def test_render_train_command_uses_hydra_config_path_and_name():
    jobs = build_training_jobs({"models": {"sensevoice": {"enabled": True}}})
    command = render_train_command(jobs[0], Path("configs/funasr_training/sensevoice.yaml"))

    assert "CUDA_VISIBLE_DEVICES=0,1" in command
    assert "--nproc_per_node=2" in command
    assert "scripts/train_funasr_stable.py" in command
    assert "-m funasr.bin.train_ds" not in command
    assert "--config-path configs/funasr_training" in command
    assert "--config-name sensevoice" in command
