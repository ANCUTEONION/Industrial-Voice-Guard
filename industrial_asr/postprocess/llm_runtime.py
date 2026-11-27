"""LLM runtime wrapper around llama-cpp-python."""

from __future__ import annotations

import ctypes
import os
from pathlib import Path
import sys
import time
from typing import Optional


_DLL_DIRECTORY_HANDLES = []
_CUDA_LIBRARY_HANDLES = []


def _prepare_windows_cuda_runtime() -> None:
    """Expose pip-installed CUDA runtime DLLs before importing llama_cpp."""
    if sys.platform != "win32":
        return

    site_packages = Path(sys.prefix) / "Lib" / "site-packages"
    dll_dirs = [
        site_packages / "nvidia" / "cuda_runtime" / "bin",
        site_packages / "nvidia" / "cublas" / "bin",
        site_packages / "torch" / "lib",
    ]
    existing_dirs = [path for path in dll_dirs if path.is_dir()]
    if not existing_dirs:
        return

    current_path = os.environ.get("PATH", "")
    for dll_dir in existing_dirs:
        dll_dir_text = str(dll_dir)
        if hasattr(os, "add_dll_directory"):
            _DLL_DIRECTORY_HANDLES.append(os.add_dll_directory(dll_dir_text))
        if dll_dir_text.lower() not in current_path.lower().split(os.pathsep):
            current_path = dll_dir_text + os.pathsep + current_path
    os.environ["PATH"] = current_path

    # Load in dependency order and keep handles alive for llama.cpp.
    for dll_name in ("cudart64_12.dll", "cublasLt64_12.dll", "cublas64_12.dll"):
        for dll_dir in existing_dirs:
            dll_path = dll_dir / dll_name
            if dll_path.is_file():
                _CUDA_LIBRARY_HANDLES.append(ctypes.WinDLL(str(dll_path)))
                break


def _load_llama_cpp():
    _prepare_windows_cuda_runtime()
    from llama_cpp import Llama  # type: ignore

    return Llama

class LLMRuntime:
    """Local LLM runtime for restricted post-processing."""

    def __init__(
        self,
        model_path: str,
        n_ctx: int = 2048,
        n_threads: int = 4,
        n_gpu_layers: int = 0,
        name: str = "qwen2.5-1.5b-instruct-int4",
        max_tokens: int = 256,
    ):
        self._model_path = model_path
        self._n_ctx = n_ctx
        self._n_threads = n_threads
        self._n_gpu_layers = n_gpu_layers
        self._name = name
        self._max_tokens = max_tokens
        self._llama = None  # lazy

    @property
    def name(self) -> str:
        return self._name

    def _ensure_loaded(self):
        if self._llama is None:
            Llama = _load_llama_cpp()
            self._llama = Llama(
                model_path=self._model_path,
                n_ctx=self._n_ctx,
                n_threads=self._n_threads,
                n_gpu_layers=self._n_gpu_layers,
                verbose=False,
            )
        return self._llama

    def complete(self, prompt: str, max_tokens: Optional[int] = None,
                 temperature: float = 0.1, stop: Optional[list] = None) -> str:
        """Run a completion; raises RuntimeError if llama-cpp-python is unavailable."""
        try:
            llama = self._ensure_loaded()
        except ImportError as e:
            raise RuntimeError(f"llama-cpp-python is not available: {e}") from e

        if max_tokens is None:
            max_tokens = self._max_tokens

        kwargs = {
            "prompt": prompt,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stop": stop or ["\n\n"],
        }
        start = time.time()
        out = llama(**kwargs)
        elapsed = (time.time() - start) * 1000

        text = out["choices"][0]["text"].strip() if out.get("choices") else ""
        return text