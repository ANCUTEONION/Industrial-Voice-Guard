#!/usr/bin/env python3
"""Run FunASR training with numerically stable builtin CTC under AMP."""

from __future__ import annotations

import logging

import torch


def patch_builtin_ctc_loss_to_float32() -> None:
    """Force builtin CTCLoss logits to fp32 while keeping AMP elsewhere."""
    from funasr.models.ctc.ctc import CTC

    if getattr(CTC, "_industrial_asr_fp32_builtin_ctc", False):
        return

    original_loss_fn = CTC.loss_fn

    def loss_fn_fp32_builtin(self, th_pred, th_target, th_ilen, th_olen):
        if self.ctc_type == "builtin" and th_pred.dtype in (torch.float16, torch.bfloat16):
            th_pred = th_pred.float()
        return original_loss_fn(self, th_pred, th_target, th_ilen, th_olen)

    CTC.loss_fn = loss_fn_fp32_builtin
    CTC._industrial_asr_fp32_builtin_ctc = True
    logging.warning("Patched FunASR builtin CTC loss to run in float32 under AMP.")


def main() -> None:
    patch_builtin_ctc_loss_to_float32()
    from funasr.bin.train_ds import main_hydra

    main_hydra()


if __name__ == "__main__":
    main()
