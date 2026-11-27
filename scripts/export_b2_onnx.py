# -*- coding: utf-8 -*-
"""B2: 导出 SenseVoice 微调模型为 sherpa-onnx 可用的 FP32 ONNX。

不含量化(保持 FP32 精度)。导出产物:
  <dst>/model.onnx   FP32 encoder+CTC (输入 CMVN+LFR 后特征, 输出 CTC logits)
  <dst>/tokens.txt   sentencepiece 词表

forward 改写参考 k2-fsa/sherpa-onnx scripts/sense-voice/export-onnx.py
(该脚本在 funasr 训练的 SenseVoice 上验证过; 本项目微调模型同为 funasr 类)。

用法(cwd=项目根, tokenizer 相对路径基准):
  python scripts/export_b2_onnx.py \
      --model outputs/models/funasr/sensevoice-industrial-finetune-slim \
      --dst outputs/models/b2_onnx
"""
import argparse
from pathlib import Path

import onnx
import torch

# 语言/文本归一化标签 id(funasr SenseVoiceSmall.lid_dict / textnorm_dict, 固定值)
LID = {"auto": 0, "zh": 3, "en": 4, "yue": 7, "ja": 11, "ko": 12, "nospeech": 13}
TEXTNORM = {"withitn": 14, "woitn": 15}


def export_forward(self, x, x_length, language, text_norm):
    """导出用 forward: 输入 CMVN+LFR 特征, 输出 CTC logits。

    与官方推理路径的差异仅在输出头: 只取 ctc_lo 投影, 供外部 CTC 解码。
    language/text_norm 是 embedding 查表 id; event/emo 固定用 id [1, 2]。
    """
    language_query = self.embed(language).unsqueeze(1)
    text_norm_query = self.embed(text_norm).unsqueeze(1)
    event_emo_query = self.embed(torch.LongTensor([[1, 2]])).repeat(x.size(0), 1, 1)
    x = torch.cat((language_query, event_emo_query, text_norm_query, x), dim=1)
    x_length += 4
    encoder_out, encoder_out_lens = self.encoder(x, x_length)
    if isinstance(encoder_out, tuple):
        encoder_out = encoder_out[0]
    return self.ctc.ctc_lo(encoder_out)


def load_cmvn(filename):
    """从 kaldi am.mvn 提取 neg_mean / inv_stddev(逗号串, 嵌入 ONNX metadata)。"""
    neg_mean = inv_stddev = None
    with open(filename) as f:
        for line in f:
            if not line.startswith("<LearnRateCoef>"):
                continue
            t = line.split()[3:-1]
            if neg_mean is None:
                neg_mean = ",".join(t)
            else:
                inv_stddev = ",".join(t)
    return neg_mean, inv_stddev


def add_meta_data(filename: str, meta_data: dict) -> None:
    model = onnx.load(filename)
    while len(model.metadata_props):
        model.metadata_props.pop()
    for key, value in meta_data.items():
        meta = model.metadata_props.add()
        meta.key = key
        meta.value = str(value)
    onnx.save(model, filename)


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="模型目录(含 config.yaml+model.pt)")
    ap.add_argument("--dst", required=True, help="导出目录")
    args = ap.parse_args()

    dst = Path(args.dst)
    dst.mkdir(parents=True, exist_ok=True)

    from funasr import AutoModel

    print("[b2] building model from %s" % args.model)
    model, params = AutoModel.build_model(model=args.model, device="cpu")
    model.eval()

    tokenizer = params["tokenizer"]
    sp = getattr(tokenizer, "sp", None)
    if sp is None:  # build_model 未实例化 tokenizer 时兜底
        from funasr.tokenizer.sentencepiece_tokenizer import SentencepiecesTokenizer

        tokenizer = SentencepiecesTokenizer(**params["tokenizer_conf"])
        sp = tokenizer.sp
    print("[b2] tokenizer vocab_size=%d" % sp.vocab_size())

    # 类级 patch forward(导出进程内一次性, 不影响其他进程)
    model.__class__.forward = export_forward

    x = torch.randn(2, 100, 560, dtype=torch.float32)
    x_length = torch.tensor([80, 100], dtype=torch.int32)
    language = torch.tensor([LID["zh"], LID["en"]], dtype=torch.int32)
    text_norm = torch.tensor([TEXTNORM["withitn"], TEXTNORM["woitn"]], dtype=torch.int32)

    out = dst / "model.onnx"
    print("[b2] torch.onnx.export -> %s" % out)
    torch.onnx.export(
        model,
        (x, x_length, language, text_norm),
        str(out),
        opset_version=13,
        input_names=["x", "x_length", "language", "text_norm"],
        output_names=["logits"],
        dynamic_axes={
            "x": {0: "N", 1: "T"},
            "x_length": {0: "N"},
            "language": {0: "N"},
            "text_norm": {0: "N"},
            "logits": {0: "N", 1: "T"},
        },
    )

    tokens_file = dst / "tokens.txt"
    with open(tokens_file, "w", encoding="utf-8") as f:
        for i in range(sp.vocab_size()):
            f.write("%s %d\n" % (sp.id_to_piece(i), i))
    print("[b2] tokens -> %s" % tokens_file)

    cmvn_file = params["frontend_conf"]["cmvn_file"]
    neg_mean, inv_stddev = load_cmvn(cmvn_file)
    meta = {
        "lfr_window_size": params["frontend_conf"]["lfr_m"],
        "lfr_window_shift": params["frontend_conf"]["lfr_n"],
        "normalize_samples": 0,  # 输入为 [-32768, 32767] 的 int16 幅度
        "neg_mean": neg_mean,
        "inv_stddev": inv_stddev,
        "model_type": "sense_voice_ctc",
        "version": "2",
        "model_author": "ivso-finetune",
        "maintainer": "SJC",
        "vocab_size": sp.vocab_size(),
        "comment": "industrial fine-tuned SenseVoiceSmall, FP32 no-quant",
        "lang_auto": LID["auto"],
        "lang_zh": LID["zh"],
        "lang_en": LID["en"],
        "lang_yue": LID["yue"],
        "lang_ja": LID["ja"],
        "lang_ko": LID["ko"],
        "lang_nospeech": LID["nospeech"],
        "with_itn": TEXTNORM["withitn"],
        "without_itn": TEXTNORM["woitn"],
    }
    add_meta_data(str(out), meta)

    print("[b2] done: %s (%.0f MB), %s"
          % (out, out.stat().st_size / 1024 / 1024, tokens_file))


if __name__ == "__main__":
    main()
