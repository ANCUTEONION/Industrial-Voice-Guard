from pathlib import Path

import yaml


def test_stable_funasr_entrypoint_patches_builtin_ctc_to_float32():
    import torch

    from funasr.models.ctc.ctc import CTC
    from scripts.train_funasr_stable import patch_builtin_ctc_loss_to_float32

    class RecordingCtcLoss(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.seen_dtype = None

        def forward(self, th_pred, th_target, th_ilen, th_olen):
            self.seen_dtype = th_pred.dtype
            return th_pred.new_ones((th_pred.shape[1],), dtype=torch.float32)

    patch_builtin_ctc_loss_to_float32()
    ctc = CTC(odim=4, encoder_output_size=2)
    recorder = RecordingCtcLoss()
    ctc.ctc_loss = recorder

    th_pred = torch.randn(3, 1, 4, dtype=torch.float16)
    th_target = torch.tensor([1], dtype=torch.long)
    th_ilen = torch.tensor([3], dtype=torch.long)
    th_olen = torch.tensor([1], dtype=torch.long)

    ctc.loss_fn(th_pred, th_target, th_ilen, th_olen)

    assert recorder.seen_dtype is torch.float32


def test_single_gpu_sensevoice_config_reduces_memory_and_preserves_effective_batch():
    two_gpu_config = yaml.safe_load(Path("configs/funasr_training/sensevoice.yaml").read_text(encoding="utf-8"))
    single_gpu_config = yaml.safe_load(
        Path("configs/funasr_training/sensevoice_single_gpu.yaml").read_text(encoding="utf-8")
    )

    assert single_gpu_config["model"] == two_gpu_config["model"]
    assert single_gpu_config["train_data_set_list"] == two_gpu_config["train_data_set_list"]
    assert single_gpu_config["valid_data_set_list"] == two_gpu_config["valid_data_set_list"]
    assert single_gpu_config["output_dir"].endswith("sensevoice-industrial-finetune-single-gpu")
    assert single_gpu_config["dataset_conf"]["batch_type"] == "token"
    assert single_gpu_config["dataset_conf"]["batch_size"] <= two_gpu_config["dataset_conf"]["batch_size"]
    assert single_gpu_config["dataset_conf"]["batch_size"] <= 3000
    assert single_gpu_config["train_conf"]["accum_grad"] > two_gpu_config["train_conf"]["accum_grad"]
    assert single_gpu_config["train_conf"]["accum_grad"] >= 20
    assert single_gpu_config["train_conf"]["use_fp16"] is False
    assert two_gpu_config["train_conf"]["avg_keep_nbest_models_type"] == "loss"
    assert single_gpu_config["train_conf"]["avg_keep_nbest_models_type"] == "loss"
