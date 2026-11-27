#!/usr/bin/env python3
"""Prepare the local Qwen GGUF model used by the sensevoice_full profile."""

from __future__ import annotations

import argparse
import importlib.util
import shutil
from dataclasses import dataclass
from pathlib import Path


QWEN_GGUF_REPO_ID = "Qwen/Qwen2.5-1.5B-Instruct-GGUF"
QWEN_Q4_K_M_FILENAME = "qwen2.5-1.5b-instruct-q4_k_m.gguf"
DEFAULT_QWEN_GGUF_PATH = Path("models/qwen2.5-1.5b-instruct-q4_k_m.gguf")


@dataclass(frozen=True)
class QwenLLMStatus:
    ok: bool
    messages: list[str]


def _is_llama_cpp_available() -> bool:
    return importlib.util.find_spec("llama_cpp") is not None


def hf_hub_download(**kwargs) -> str:
    """Lazy wrapper so normal transcription does not require huggingface_hub."""
    from huggingface_hub import hf_hub_download as _download

    return _download(**kwargs)


def preflight_qwen_llm(model_path: str | Path = DEFAULT_QWEN_GGUF_PATH) -> QwenLLMStatus:
    """Return whether llama-cpp-python and the configured GGUF file are ready."""
    messages: list[str] = []
    if not _is_llama_cpp_available():
        messages.append("llama-cpp-python is not installed")

    path = Path(model_path)
    if not path.is_file():
        messages.append("model file is missing")
    elif path.stat().st_size <= 0:
        messages.append("model file is empty")

    return QwenLLMStatus(ok=not messages, messages=messages)


def download_qwen_gguf(
    target_path: str | Path = DEFAULT_QWEN_GGUF_PATH,
    force_download: bool = False,
) -> Path:
    """Download Qwen2.5-1.5B-Instruct Q4_K_M GGUF to the project model path."""
    target = Path(target_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and not force_download:
        if target.resolve() == DEFAULT_QWEN_GGUF_PATH.resolve():
            return target
        raise FileExistsError(
            f"target model file already exists: {target}. "
            "Use --force-download to overwrite a custom target path."
        )

    downloaded = Path(
        hf_hub_download(
            repo_id=QWEN_GGUF_REPO_ID,
            filename=QWEN_Q4_K_M_FILENAME,
            local_dir=str(target.parent),
            force_download=force_download,
        )
    )
    if downloaded.resolve() != target.resolve():
        shutil.copyfile(downloaded, target)
    return target


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare llama-cpp-python/Qwen GGUF for sensevoice_full.",
    )
    parser.add_argument("--model-path", default=str(DEFAULT_QWEN_GGUF_PATH))
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--force-download", action="store_true")
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()

    model_path = Path(args.model_path)
    if args.download:
        output = download_qwen_gguf(model_path, force_download=args.force_download)
        print(f"downloaded: {output}")

    status = preflight_qwen_llm(model_path)
    if status.ok:
        print(f"qwen llm ready: {model_path}")
        return

    for message in status.messages:
        print(f"missing: {message}")
    if not args.preflight_only:
        print("hint: install llama-cpp-python and run this script with --download")
    raise SystemExit(1)


if __name__ == "__main__":
    main()
