"""E2E smoke test for LLMRuntime loading the GGUF model file."""

from pathlib import Path

from industrial_asr.postprocess.llm_runtime import LLMRuntime


GGUF_PATH = Path("models/qwen2.5-1.5b-instruct-q4_k_m.gguf")


def test_gguf_model_file_exists():
    assert GGUF_PATH.exists(), f"GGUF missing at {GGUF_PATH}"
    assert GGUF_PATH.stat().st_size > 500_000_000, "GGUF should be ~1GB"


def test_llm_runtime_can_be_constructed():
    runtime = LLMRuntime(model_path=str(GGUF_PATH), n_ctx=512, n_threads=4, n_gpu_layers=0)
    assert runtime.name == "qwen2.5-1.5b-instruct-int4"


def test_llm_runtime_can_complete_simple_prompt():
    runtime = LLMRuntime(model_path=str(GGUF_PATH), n_ctx=512, n_threads=4, n_gpu_layers=0)
    out = runtime.complete("请回答:1+1=", max_tokens=20)
    assert isinstance(out, str)
    assert len(out) > 0
    assert "2" in out  # LLM 应该能回答 1+1=2