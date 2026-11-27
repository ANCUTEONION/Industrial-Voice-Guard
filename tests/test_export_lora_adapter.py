"""Verify stage2 LoRA adapter loads via peft (prereq for merge step)."""

from pathlib import Path


STAGE2_DIR = Path("outputs/models/whisper-medium-industrial-lora-stage2")


def test_stage2_adapter_dir_exists():
    assert STAGE2_DIR.exists(), f"Stage2 adapter missing at {STAGE2_DIR}"


def test_stage2_adapter_has_required_files():
    assert (STAGE2_DIR / "adapter_config.json").exists()
    assert (STAGE2_DIR / "adapter_model.safetensors").exists()


def test_peft_can_load_stage2_adapter():
    from peft import PeftConfig

    config = PeftConfig.from_pretrained(str(STAGE2_DIR))
    assert config.peft_type.value == "LORA"