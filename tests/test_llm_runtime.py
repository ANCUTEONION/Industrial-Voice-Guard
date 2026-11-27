"""LLMRuntime wraps llama-cpp-python for local inference."""

from unittest.mock import MagicMock, patch

from industrial_asr.postprocess.llm_runtime import LLMRuntime


def test_runtime_name():
    rt = LLMRuntime(model_path="/tmp/qwen.gguf")
    assert rt.name == "qwen2.5-1.5b-instruct-int4"


def test_runtime_lazy_loads_model():
    with patch(
        "industrial_asr.postprocess.llm_runtime._load_llama_cpp"
    ) as load:
        load.return_value = MagicMock()
        rt = LLMRuntime(model_path="/tmp/qwen.gguf")
        _ = rt._ensure_loaded()
        assert load.called


def test_runtime_complete_returns_text(tmp_path):
    fake_llama_class = MagicMock()
    fake_llama_instance = MagicMock()
    fake_completion = MagicMock()
    fake_completion.__getitem__.return_value = [{"text": "正确输出"}]
    fake_llama_instance.return_value = fake_completion
    fake_llama_class.return_value = fake_llama_instance

    with patch(
        "industrial_asr.postprocess.llm_runtime._load_llama_cpp",
        return_value=fake_llama_class,
    ):
        rt = LLMRuntime(model_path="/tmp/qwen.gguf", n_ctx=512)
        out = rt.complete("测试 prompt")

    assert out == "正确输出"


def test_runtime_falls_back_when_llama_cpp_missing():
    with patch(
        "industrial_asr.postprocess.llm_runtime._load_llama_cpp",
        side_effect=ImportError("llama-cpp-python not installed"),
    ):
        rt = LLMRuntime(model_path="/tmp/qwen.gguf")
        with __import__("pytest").raises(RuntimeError, match="not available"):
            rt.complete("test")


def test_runtime_accepts_max_tokens_kwarg():
    """Configs (e.g. four_stage_pipeline.yaml) pass max_tokens via **kwargs."""
    rt = LLMRuntime(model_path="/tmp/qwen.gguf", max_tokens=512)
    assert rt._max_tokens == 512


def test_runtime_complete_uses_constructor_max_tokens():
    """When caller does not pass max_tokens explicitly, default comes from ctor."""
    fake_llama_class = MagicMock()
    fake_llama_instance = MagicMock()
    fake_completion = MagicMock()
    fake_completion.__getitem__.return_value = [{"text": "ok"}]
    fake_llama_instance.return_value = fake_completion
    fake_llama_class.return_value = fake_llama_instance

    with patch(
        "industrial_asr.postprocess.llm_runtime._load_llama_cpp",
        return_value=fake_llama_class,
    ):
        rt = LLMRuntime(model_path="/tmp/qwen.gguf", max_tokens=128)
        rt.complete("p")

    kwargs = fake_llama_instance.call_args.kwargs
    assert kwargs["max_tokens"] == 128