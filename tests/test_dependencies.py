"""Verify optional dependencies are importable; skip if missing."""


def test_funasr_import():
    try:
        import funasr  # noqa: F401
    except ImportError:
        import pytest
        pytest.skip("funasr not installed (optional for ASR backend)")
    assert True


def test_sherpa_onnx_import():
    try:
        import sherpa_onnx  # noqa: F401
    except ImportError:
        import pytest
        pytest.skip("sherpa_onnx not installed (optional for ASR backend)")
    assert True


def test_llama_cpp_import():
    try:
        import llama_cpp  # noqa: F401
    except ImportError:
        import pytest
        pytest.skip("llama_cpp not installed (optional for LLM corrector)")
    assert True
