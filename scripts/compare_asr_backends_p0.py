#!/usr/bin/env python3
"""P0 多后端基线对比:用现有评测框架跑四后端,汇总 CER/WER/RTF/置信度。

为 P4 定主用后端提供基线数据。串行跑(避免 GPU 显存冲突),每后端跑完释放。
用 outputs/sample_programs_test/manifest.jsonl(60 条工业问答)。

Usage:
  python scripts/compare_asr_backends_p0.py
"""

from __future__ import annotations

import gc
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from industrial_asr.asr_backend.factory import create_backend
from scripts.benchmark_asr_backends import (
    collect_total_audio_seconds,
    load_manifest,
    summarize,
    transcribe_manifest,
)

MANIFEST = "outputs/sample_programs_test/manifest.jsonl"
AUDIO_ROOT = "."
AUDIO_FIELD = "audio"  # manifest 用 "audio" 字段(非默认 "audio_path")
TEXT_FIELD = "text"
OUT_DIR = Path("outputs/reports/p0_backend_comparison")

# 与 configs/asr_backends.yaml 一致的工业术语 initial_prompt
INITIAL_PROMPT = (
    "以下是ABB/贝加莱工业场景高频术语，转写时保持原始大小写和标准写法："
    "ACOPOS D1、ACOPOS P3、ACOPOSmulti、ACOPOStrak、A工位、B工位、C工位、"
    "Error -1067186135、ParID、mcTCs坐标系、三环参数、导轨、小贝、小车、"
    "报警、编码器、编码器接口、设备温度、点动、自定义机械系统"
)
TERMS_PATH = "data/terms/industrial_terms.jsonl"

BACKEND_CONFIGS = {
    "CT2": {
        "asr_backend": "whisper",
        "whisper": {
            "model_path": "outputs/models/whisper-medium-industrial-ct2",
            "compute_type": "float16",
            "device": "cuda",
            "beam_size": 5,
            "vad_filter": True,
            "initial_prompt": INITIAL_PROMPT,
            "terms_path": TERMS_PATH,
        },
    },
    "LoRA": {
        "asr_backend": "whisper",
        "whisper": {
            "model_path": "models/openai/whisper-medium",
            "adapter_path": "outputs/models/whisper-medium-industrial-lora-stage2",
            "device": "cuda",
            "initial_prompt": INITIAL_PROMPT,
            "terms_path": TERMS_PATH,
        },
    },
    "SenseVoice": {
        "asr_backend": "sensevoice",
        "sensevoice": {
            "model": "outputs/models/funasr/sensevoice-industrial-finetune",
            "checkpoint": "model.pt.best",
            "device": "cuda:0",
            "use_itn": True,
            "language": "auto",
        },
    },
    "Paraformer": {
        "asr_backend": "paraformer",
        "paraformer": {
            "model": "outputs/models/funasr/paraformer-industrial-lora",
            "checkpoint": "model.pt.best",
            "device": "cuda:0",
        },
    },
}


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest = load_manifest(MANIFEST, audio_field=AUDIO_FIELD, text_field=TEXT_FIELD)
    total_seconds = collect_total_audio_seconds(manifest, AUDIO_ROOT, AUDIO_FIELD)
    print(f"manifest: {len(manifest)} samples, {total_seconds:.1f}s audio", flush=True)

    try:
        import torch

        has_torch = True
    except ImportError:
        has_torch = False

    all_summaries: dict = {}
    for name, config in BACKEND_CONFIGS.items():
        print(f"\n{'=' * 60}\n=== {name} ===\n{'=' * 60}", flush=True)
        backend = None
        try:
            backend = create_backend(config)
            preds = transcribe_manifest(
                backend, manifest, AUDIO_ROOT, AUDIO_FIELD, TEXT_FIELD
            )
            summary = summarize(preds, total_audio_seconds=total_seconds)
            confs = [p.get("logprob_mean", 0.0) for p in preds]
            summary["mean_confidence"] = sum(confs) / len(confs) if confs else 0.0
            summary["min_confidence"] = min(confs) if confs else 0.0
            all_summaries[name] = summary
            with open(OUT_DIR / f"{name}_predictions.jsonl", "w", encoding="utf-8") as f:
                for p in preds:
                    f.write(json.dumps(p, ensure_ascii=False) + "\n")
            print(
                f"  CER={summary['mean_cer']:.4f} WER={summary['mean_wer']:.4f} "
                f"RTF={summary['mean_rtf']:.4f} conf={summary['mean_confidence']:.3f}",
                flush=True,
            )
        except Exception as exc:  # noqa: BLE001
            print(f"  [FAIL] {name}: {exc}", flush=True)
            all_summaries[name] = {"error": str(exc)}
        finally:
            try:
                del backend
            except NameError:
                pass
            gc.collect()
            if has_torch and torch.cuda.is_available():
                torch.cuda.empty_cache()

    with open(OUT_DIR / "summary.json", "w", encoding="utf-8") as f:
        json.dump(all_summaries, f, ensure_ascii=False, indent=2)

    print(f"\n{'=' * 60}\nP0 多后端基线对比\n{'=' * 60}", flush=True)
    print(f"{'backend':<14}{'CER':>8}{'WER':>8}{'RTF':>8}{'conf':>8}{'ms':>8}", flush=True)
    for name, s in all_summaries.items():
        if "error" in s:
            print(f"{name:<14}{'FAIL':>8}", flush=True)
            continue
        print(
            f"{name:<14}{s['mean_cer']:>8.4f}{s['mean_wer']:>8.4f}"
            f"{s['mean_rtf']:>8.4f}{s['mean_confidence']:>8.3f}"
            f"{s['mean_inference_ms']:>8.0f}",
            flush=True,
        )
    print(f"\n详细预测: {OUT_DIR}/*_predictions.jsonl", flush=True)
    print(f"汇总: {OUT_DIR}/summary.json", flush=True)


if __name__ == "__main__":
    main()
