import importlib.util
from pathlib import Path


SCRIPT_PATH = (
    Path(__file__).resolve().parents[1]
    / "scripts"
    / "local_realtime_transcribe.py"
)


def _load_module():
    spec = importlib.util.spec_from_file_location("local_realtime_transcribe", SCRIPT_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_local_realtime_cli_applies_sensevoice_pipeline_overrides(tmp_path):
    mod = _load_module()
    config_path = tmp_path / "pipeline.yaml"
    config_path.write_text(
        "asr_backend: whisper\n"
        "sensevoice:\n"
        "  model: old-sensevoice\n"
        "  device: cpu\n",
        encoding="utf-8",
    )

    args = mod.parse_args(
        [
            "--config",
            str(config_path),
            "--backend",
            "sensevoice",
            "--model",
            "outputs/models/funasr/sensevoice-industrial-finetune",
            "--checkpoint",
            "model.pt.best",
            "--device",
            "cuda:0",
            "--json",
        ]
    )
    config = mod.load_config_with_overrides(args)

    assert config["asr_backend"] == "sensevoice"
    assert config["sensevoice"]["model"] == "outputs/models/funasr/sensevoice-industrial-finetune"
    assert config["sensevoice"]["checkpoint"] == "model.pt.best"
    assert config["sensevoice"]["device"] == "cuda:0"
    assert args.output_json is True


def test_local_realtime_cli_applies_whisper_lora_overrides(tmp_path):
    mod = _load_module()
    config_path = tmp_path / "pipeline.yaml"
    config_path.write_text(
        "asr_backend: sensevoice\n"
        "whisper:\n"
        "  model_path: old-whisper\n"
        "  adapter_path: old-adapter\n",
        encoding="utf-8",
    )

    args = mod.parse_args(
        [
            "--config",
            str(config_path),
            "--backend",
            "whisper",
            "--base-model",
            "models/openai/whisper-medium",
            "--adapter",
            "outputs/models/whisper-medium-funasr-lora",
            "--device",
            "cuda",
        ]
    )
    config = mod.load_config_with_overrides(args)

    assert config["asr_backend"] == "whisper"
    assert config["whisper"]["model_path"] == "models/openai/whisper-medium"
    assert config["whisper"]["adapter_path"] == "outputs/models/whisper-medium-funasr-lora"
    assert config["whisper"]["device"] == "cuda"
