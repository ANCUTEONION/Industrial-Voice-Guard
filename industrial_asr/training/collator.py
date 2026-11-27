"""Batch collation for Whisper sequence-to-sequence fine-tuning."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch


@dataclass
class DataCollatorSpeechSeq2SeqWithPadding:
    processor: Any

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, Any]:
        input_features = [
            {"input_features": feature["input_features"]}
            for feature in features
        ]
        batch = self.processor.feature_extractor.pad(
            input_features,
            return_tensors="pt",
        )

        labels = _pad_label_sequences([feature["labels"] for feature in features])
        tokenizer = self.processor.tokenizer
        start_token_id = getattr(tokenizer, "bos_token_id", None)
        if start_token_id is None:
            convert_tokens_to_ids = getattr(tokenizer, "convert_tokens_to_ids", None)
            if callable(convert_tokens_to_ids):
                start_token_id = convert_tokens_to_ids("<|startoftranscript|>")

        if start_token_id is not None and labels.shape[-1] > 0:
            all_rows_start_with_token = (labels[:, 0] == start_token_id).all()
            if hasattr(all_rows_start_with_token, "item"):
                all_rows_start_with_token = all_rows_start_with_token.item()
            if all_rows_start_with_token:
                labels = labels[:, 1:]

        batch["labels"] = labels
        return batch


def _pad_label_sequences(label_sequences: list[Any]) -> torch.Tensor:
    max_length = max((len(sequence) for sequence in label_sequences), default=0)
    labels = torch.full(
        (len(label_sequences), max_length),
        fill_value=-100,
        dtype=torch.long,
    )
    for row_index, sequence in enumerate(label_sequences):
        if len(sequence) == 0:
            continue
        sequence_tensor = torch.as_tensor(sequence, dtype=torch.long).view(-1)
        labels[row_index, : sequence_tensor.numel()] = sequence_tensor
    return labels
