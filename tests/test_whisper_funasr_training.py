from pathlib import Path

import yaml


def test_whisper_funasr_config_retrains_from_base_for_three_epochs():
    config = yaml.safe_load(
        Path("configs/train_medium_lora_funasr.yaml").read_text(encoding="utf-8")
    )

    assert config["model_name_or_path"] == "models/openai/whisper-medium"
    assert "adapter_name_or_path" not in config
    assert config.get("resume_from_checkpoint") is None
    assert config["train_manifest"] == "voice_datasets/manifests/funasr/paraformer_train.jsonl"
    assert config["valid_manifest"] == "voice_datasets/manifests/funasr/paraformer_valid.jsonl"
    assert config["output_dir"] == "outputs/models/whisper-medium-funasr-lora"
    assert config["max_steps"] == -1
    assert config["num_train_epochs"] == 3
    assert config["per_device_train_batch_size"] == 2
    assert config["per_device_eval_batch_size"] == 2
    assert config["gradient_accumulation_steps"] == 8
    assert config["preprocessed_cache_mode"] == "lazy"
    assert config["target_modules"] == ["q_proj", "v_proj"]


