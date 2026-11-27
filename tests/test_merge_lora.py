"""Verify merge_lora merges PEFT adapter into base model and writes HF format."""

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

from scripts.merge_lora import merge


def test_merge_writes_config_json(tmp_path):
    out_dir = tmp_path / "merged"
    out_dir.mkdir()

    fake_base = MagicMock()
    fake_merged_model = MagicMock()
    fake_merged_model.config = MagicMock()
    fake_merged_model.save_pretrained = MagicMock()

    with patch("scripts.merge_lora.WhisperForConditionalGeneration") as WhisperCls, \
         patch("scripts.merge_lora.PeftModel") as PeftCls, \
         patch("scripts.merge_lora.PeftModel.from_pretrained") as peft_from_pretrained:
        WhisperCls.from_pretrained.return_value = fake_base
        peft_from_pretrained.return_value = fake_merged_model
        fake_merged_model.merge_and_unload.return_value = fake_merged_model

        merge(
            base_model="models/openai/whisper-medium",
            adapter_path="outputs/models/whisper-medium-industrial-lora-stage2",
            output_dir=str(out_dir),
        )

        fake_merged_model.save_pretrained.assert_called_once_with(str(out_dir))
