# -*- coding: utf-8 -*-
"""A0: 从 FunASR 训练 checkpoint 抽取纯推理权重。

model.pt.best 除模型权重(state_dict)外还保存 optimizer / scheduler 等
训练状态(约占 2/3 体积), 推理完全用不到。本脚本只导出 state_dict 为新的
model.pt —— FunASR 的 load_pretrained_model 对纯 state_dict 文件原生兼容
(funasr/train_utils/load_pretrained_model.py:45-47: 文件内无
state_dict/model_state_dict/model 外层 key 时, 整个文件直接作为权重使用)。

用法:
  python scripts/export_slim_checkpoint.py \
      --src outputs/models/funasr/sensevoice-industrial-finetune \
      --checkpoint model.pt.best \
      --dst outputs/models/funasr/sensevoice-industrial-finetune-slim
"""
import argparse
import shutil
from pathlib import Path

import torch


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="训练模型目录")
    ap.add_argument("--checkpoint", default="model.pt.best",
                    help="checkpoint 文件名(相对 --src)")
    ap.add_argument("--dst", required=True, help="输出目录(纯推理权重)")
    args = ap.parse_args()

    src = Path(args.src)
    dst = Path(args.dst)
    src_ckpt = src / args.checkpoint
    if not src_ckpt.is_file():
        raise SystemExit("checkpoint not found: %s" % src_ckpt)

    print("[slim] loading %s (mmap)" % src_ckpt)
    ckpt = torch.load(src_ckpt, map_location="cpu", mmap=True,
                      weights_only=False)
    state = ckpt.get("state_dict") or ckpt.get("model") or ckpt
    if not isinstance(state, dict) or not state:
        raise SystemExit("unexpected checkpoint structure")
    n_params = sum(v.numel() for v in state.values() if hasattr(v, "numel"))
    print("[slim] tensors=%d params=%.1fM"
          % (len(state), n_params / 1e6))

    dst.mkdir(parents=True, exist_ok=True)
    out = dst / "model.pt"
    torch.save(state, out)
    # 配置原样复制(FunASR AutoModel 需要 config.yaml + configuration.json)
    for name in ("config.yaml", "configuration.json"):
        if (src / name).is_file():
            shutil.copy2(src / name, dst / name)

    print("[slim] wrote %s (%.0f MB; source %.0f MB)"
          % (out, out.stat().st_size / 1024 / 1024,
             src_ckpt.stat().st_size / 1024 / 1024))
    print("[slim] files in dst: %s"
          % ", ".join(p.name for p in sorted(dst.iterdir())))


if __name__ == "__main__":
    main()
