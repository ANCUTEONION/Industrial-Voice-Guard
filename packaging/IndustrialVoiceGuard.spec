# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller one-folder build spec for Industrial-Voice-Guard Windows GUI + Mock PLC."""

from pathlib import Path
import sys


package_dir = Path(SPECPATH).resolve()
project_root = package_dir.parent
entry_script = package_dir / "launcher.py"
config_file = project_root / "industrial_asr" / "voice_operator" / "config.yaml"
tts_cache_dir = project_root / "tts_cache"

datas = [(str(config_file), "config")]
if tts_cache_dir.is_dir():
    for wav in sorted(tts_cache_dir.glob("*.wav")):
        datas.append((str(wav), "tts_cache"))

# Include Conda OpenSSL/FFI DLLs when building from a Conda-backed venv
binaries = []
conda_bin = Path(sys.base_prefix) / "Library" / "bin"
for dll_name in ("libcrypto-3-x64.dll", "libssl-3-x64.dll", "ffi-8.dll"):
    candidate = conda_bin / dll_name
    if candidate.is_file():
        binaries.append((str(candidate), "."))

hiddenimports = [
    "industrial_asr.asr_backend.base",
    "industrial_asr.voice_operator.qt_ui",
    "industrial_asr.voice_operator.voice_loop",
    "industrial_asr.voice_operator.opcua_client",
    "industrial_asr.voice_operator.ivso_client",
    "industrial_asr.voice_operator.protocol_schema",
    "industrial_asr.voice_operator.safety_models",
    "industrial_asr.voice_operator.mock_plc_server",
    "industrial_asr.voice_operator.asr_remote",
    "industrial_asr.voice_operator.language_router",
    "industrial_asr.voice_operator.tts_runtime",
    "industrial_asr.voice_operator.win_child_guard",
    "scripts.remote_transcribe_client",
    "scripts.run_mock_plc",
    "pyttsx3.drivers",
    "pyttsx3.drivers.sapi5",
]

excludes = [
    "gradio",
    "fastapi",
    "uvicorn",
    "pytest",
    "IPython",
    "jupyter",
    "notebook",
    "matplotlib",
    "modelscope",
    "huggingface_hub",
    "transformers",
    "onnx",
    "onnxruntime",
    "faster_whisper",
    "ctranslate2",
    "llama_cpp",
    "diskcache",
    "tensorboard",
    "industrial_asr.training",
    "industrial_asr.data",
    "industrial_asr.inference",
    "industrial_asr.knowledge",
    "industrial_asr.pipeline",
    "industrial_asr.asr_backend.sensevoice_backend",
    "industrial_asr.asr_backend.paraformer_backend",
    "industrial_asr.asr_backend.whisper_backend",
    "industrial_asr.asr_backend.onnx_backend",
    "industrial_asr.asr_backend.onnx_frontend",
    "industrial_asr.asr_backend.factory",
    "funasr",
    "torch",
    "torchaudio",
    "librosa",
    "kaldiio",
    "omegaconf",
    "sentencepiece",
    "peft",
    "datasets",
    "accelerate",
]

a = Analysis(
    [str(entry_script)],
    pathex=[str(project_root)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
    optimize=1,
)
pyz = PYZ(a.pure)

# GUI console executable (windowed, no black console)
exe_gui = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="IndustrialVoiceGuard",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=True,
)

# Interactive CLI Mock PLC executable sharing the exact same _internal/ folder (~1 MB overhead)
exe_mock = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="MockPlcServer",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=True,
)

coll = COLLECT(
    exe_gui,
    exe_mock,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="IndustrialVoiceGuard_App",
)
