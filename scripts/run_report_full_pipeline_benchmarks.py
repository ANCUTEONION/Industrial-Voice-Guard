#!/usr/bin/env python3
"""Run report-oriented human-sample full-pipeline benchmarks.

This script keeps the evaluation commands reproducible for the competition
report. It runs the three ASR backends on the 60-sample human manifest and
samples GPU memory with nvidia-smi while each subprocess is active.
"""

from __future__ import annotations

import argparse
import importlib.metadata as metadata
import json
import os
import platform
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
PYTHON_BIN = Path(os.environ.get("PYTHON_BIN", sys.executable))
DEFAULT_MANIFEST = "outputs/sample_programs_test/manifest.jsonl"
DEFAULT_CONFIG = "configs/four_stage_pipeline.yaml"
DEFAULT_OUTPUT_ROOT = "outputs/evaluations/report_human_full_pipeline"
DEFAULT_GPU_INDEX = "1"
SOFTWARE_PACKAGES = [
    "torch",
    "funasr",
    "transformers",
    "peft",
    "faster-whisper",
    "ctranslate2",
    "python-docx",
    "numpy",
    "soundfile",
    "librosa",
    "pyyaml",
    "tqdm",
    "llama-cpp-python",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default=DEFAULT_MANIFEST)
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--output-root", default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--gpu-index", default=DEFAULT_GPU_INDEX)
    parser.add_argument("--cuda-visible-devices", default=DEFAULT_GPU_INDEX)
    parser.add_argument("--sample-interval", type=float, default=0.5)
    parser.add_argument(
        "--evaluation-mode",
        choices=("full_pipeline", "asr_only"),
        default="full_pipeline",
        help="Evaluation mode passed to evaluate_full_pipeline.py.",
    )
    parser.add_argument("--skip-existing", action="store_true")
    return parser.parse_args()


def backend_specs(output_root: Path) -> list[dict[str, Any]]:
    return [
        {
            "backend": "sensevoice",
            "model_name": "sensevoice-human-full-pipeline",
            "output_dir": output_root / "sensevoice",
            "args": [
                "--backend",
                "sensevoice",
                "--model",
                "outputs/models/funasr/sensevoice-industrial-finetune",
                "--checkpoint",
                "model.pt.best",
                "--device",
                "cuda:0",
            ],
        },
        {
            "backend": "paraformer",
            "model_name": "paraformer-human-full-pipeline",
            "output_dir": output_root / "paraformer",
            "args": [
                "--backend",
                "paraformer",
                "--model",
                "outputs/models/funasr/paraformer-industrial-lora",
                "--checkpoint",
                "model.pt.best",
                "--device",
                "cuda:0",
            ],
        },
        {
            "backend": "whisper",
            "model_name": "whisper-human-full-pipeline",
            "output_dir": output_root / "whisper",
            "args": [
                "--backend",
                "whisper",
                "--base-model",
                "models/openai/whisper-medium",
                "--adapter",
                "outputs/models/whisper-medium-funasr-lora",
                "--device",
                "cuda",
            ],
        },
    ]


def query_gpu_used_mib(gpu_index: str) -> int | None:
    result = subprocess.run(
        [
            "nvidia-smi",
            "--id",
            gpu_index,
            "--query-gpu=memory.used",
            "--format=csv,noheader,nounits",
        ],
        cwd=REPO_ROOT,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    if result.returncode != 0:
        return None
    match = re.search(r"\d+", result.stdout)
    return int(match.group(0)) if match else None


def run_one(
    spec: dict[str, Any],
    config: str,
    manifest: str,
    gpu_index: str,
    cuda_visible_devices: str,
    sample_interval: float,
    evaluation_mode: str,
) -> dict[str, Any]:
    output_dir = Path(spec["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / "run.log"

    command = [
        str(PYTHON_BIN),
        "scripts/evaluate_full_pipeline.py",
        "--config",
        config,
        "--manifest",
        manifest,
        "--output-dir",
        str(output_dir),
        "--model-name",
        str(spec["model_name"]),
        "--evaluation-mode",
        evaluation_mode,
        *spec["args"],
    ]
    env = os.environ.copy()
    env["PYTHONNOUSERSITE"] = "1"
    env["CUDA_VISIBLE_DEVICES"] = cuda_visible_devices
    env.setdefault("TMPDIR", str(REPO_ROOT / "outputs" / "tmp"))
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    baseline_mib = query_gpu_used_mib(gpu_index)
    peak_mib = baseline_mib or 0
    started = time.perf_counter()
    with log_path.open("w", encoding="utf-8") as log_file:
        log_file.write("$ " + " ".join(command) + "\n")
        log_file.flush()
        process = subprocess.Popen(
            command,
            cwd=REPO_ROOT,
            env=env,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            text=True,
        )
        while process.poll() is None:
            used_mib = query_gpu_used_mib(gpu_index)
            if used_mib is not None:
                peak_mib = max(peak_mib, used_mib)
            time.sleep(sample_interval)
        used_mib = query_gpu_used_mib(gpu_index)
        if used_mib is not None:
            peak_mib = max(peak_mib, used_mib)
        return_code = process.returncode

    elapsed_seconds = time.perf_counter() - started
    summary_path = output_dir / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
    return {
        "backend": spec["backend"],
        "model_name": spec["model_name"],
        "command": command,
        "output_dir": str(output_dir),
        "summary_path": str(summary_path),
        "log_path": str(log_path),
        "return_code": return_code,
        "elapsed_seconds": elapsed_seconds,
        "gpu_index": gpu_index,
        "cuda_visible_devices": cuda_visible_devices,
        "baseline_gpu_memory_mib": baseline_mib,
        "peak_gpu_memory_mib": peak_mib,
        "estimated_model_gpu_memory_mib": (
            max(0, peak_mib - baseline_mib) if baseline_mib is not None else None
        ),
        "summary_overall": summary.get("overall", {}),
        "summary_by_postprocess": summary.get("by_postprocess", {}),
    }


def collect_environment(gpu_index: str) -> dict[str, Any]:
    packages = {}
    for package in SOFTWARE_PACKAGES:
        try:
            packages[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            packages[package] = "not installed"
    gpu = subprocess.run(
        [
            "nvidia-smi",
            "--id",
            gpu_index,
            "--query-gpu=name,memory.total,driver_version",
            "--format=csv,noheader,nounits",
        ],
        cwd=REPO_ROOT,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    return {
        "python": platform.python_version(),
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "packages": packages,
        "gpu_query": gpu.stdout.strip(),
    }


def main() -> None:
    args = parse_args()
    output_root = REPO_ROOT / args.output_root
    output_root.mkdir(parents=True, exist_ok=True)

    results = []
    for spec in backend_specs(output_root):
        summary_path = Path(spec["output_dir"]) / "summary.json"
        if args.skip_existing and summary_path.exists():
            existing = json.loads(summary_path.read_text(encoding="utf-8"))
            results.append(
                {
                    "backend": spec["backend"],
                    "model_name": spec["model_name"],
                    "output_dir": str(spec["output_dir"]),
                    "summary_path": str(summary_path),
                    "skipped": True,
                    "summary_overall": existing.get("overall", {}),
                }
            )
            continue
        result = run_one(
            spec=spec,
            config=args.config,
            manifest=args.manifest,
            gpu_index=args.gpu_index,
            cuda_visible_devices=args.cuda_visible_devices,
            sample_interval=args.sample_interval,
            evaluation_mode=args.evaluation_mode,
        )
        results.append(result)

    report = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S %z"),
        "config": args.config,
        "manifest": args.manifest,
        "evaluation_mode": args.evaluation_mode,
        "environment": collect_environment(args.gpu_index),
        "results": results,
    }
    output_path = output_root / "benchmark_summary.json"
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(output_path)
    if any(result.get("return_code", 0) != 0 for result in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
