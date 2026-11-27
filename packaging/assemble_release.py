#!/usr/bin/env python3
# Copyright 2026 Industrial-Voice-Guard Contributors
# Licensed under the Apache License, Version 2.0 (the "License");

"""Assemble clean, portable Windows ONNX release packages (CPU & GPU).

Reuses an existing pre-exported SenseVoice ONNX model + embedded ONNX runtime
directory, injects the freshly built PyInstaller Qt/MockPLC app and clean
open-source runtime code, strips all legacy artifacts, and optionally builds
release ZIP archives with SHA256 checksums.
"""

from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]


def copy_tree_fast(src: Path, dst: Path, *, exclude_dirs: tuple[str, ...] = (), exclude_files: tuple[str, ...] = ()) -> None:
    """Use Windows robocopy when available for fast, reliable large-tree copy."""
    dst.mkdir(parents=True, exist_ok=True)
    if sys.platform == "win32":
        cmd = ["robocopy", str(src), str(dst), "/E", "/MT:16", "/R:1", "/W:1", "/NFL", "/NDL", "/NJH", "/NJS", "/NP"]
        if exclude_dirs:
            cmd.append("/XD")
            cmd.extend(exclude_dirs)
        if exclude_files:
            cmd.append("/XF")
            cmd.extend(exclude_files)
        res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
        # Robocopy exit codes 0-7 indicate success
        if res.returncode >= 8:
            raise RuntimeError(f"robocopy failed (rc={res.returncode}): {res.stdout}\n{res.stderr}")
    else:
        shutil.copytree(src, dst, dirs_exist_ok=True)


def build_package_config(*, mode: str) -> dict:
    """Load clean repo config.yaml and patch portable ONNX sidecar settings."""
    base_cfg_path = REPO_ROOT / "industrial_asr" / "voice_operator" / "config.yaml"
    cfg = yaml.safe_load(base_cfg_path.read_text(encoding="utf-8")) or {}

    cfg.setdefault("opcua", {})
    cfg["opcua"]["endpoint"] = "opc.tcp://127.0.0.1:4840"
    cfg["opcua"]["namespace_uri"] = "urn:industrial-voice-guard:opcua:v1"

    asr = cfg.setdefault("asr", {})
    asr["mode"] = "remote"
    asr["backend"] = "sensevoice_onnx"
    asr["model"] = "../../models/sensevoice-onnx/model.onnx"
    asr["device"] = "cuda" if mode == "gpu" else "cpu"
    asr["ncpu"] = 4
    asr["input_device"] = None
    asr["input_device_name"] = None
    asr.pop("checkpoint", None)

    remote = asr.setdefault("remote", {})
    remote["host"] = "127.0.0.1"
    remote["port"] = 27015
    remote["python_exe"] = "../../runtime/python/python.exe"
    remote["service_script"] = "../../runtime/asr_server.py"
    remote["config"] = None
    return cfg


def write_text_crlf(path: Path, text: str, encoding: str = "utf-8") -> None:
    normalized = text.replace("\r\n", "\n").replace("\n", "\r\n")
    path.write_text(normalized, encoding=encoding)


def write_package_docs_and_launchers(pkg_root: Path, *, mode: str) -> None:
    is_gpu = mode == "gpu"
    variant_zh = "ONNX GPU 加速离线包（含 CPU 备用模式）" if is_gpu else "ONNX CPU 轻量离线包"

    # 1. Built-in Mock PLC launcher (pure ASCII + CRLF for Windows cmd safety)
    mock_bat = (
        "@echo off\n"
        "title Industrial-Voice-Guard Mock PLC Server\n"
        "cd /d \"%~dp0app\"\n"
        "\"MockPlcServer.exe\" --mock-plc\n"
        "pause\n"
    )
    write_text_crlf(pkg_root / "1_Start_Mock_PLC.bat", mock_bat, encoding="ascii")

    # 2. Main Qt Console launcher
    if is_gpu:
        gui_bat = (
            "@echo off\n"
            "setlocal\n"
            "set \"PATH=%~dp0runtime\\cuda;%PATH%\"\n"
            "set \"IVSO_ASR_DEVICE=cuda\"\n"
            "cd /d \"%~dp0app\"\n"
            "start \"\" \"IndustrialVoiceGuard.exe\"\n"
            "endlocal\n"
        )
        cpu_bat = (
            "@echo off\n"
            "setlocal\n"
            "set \"IVSO_ASR_DEVICE=cpu\"\n"
            "cd /d \"%~dp0app\"\n"
            "start \"\" \"IndustrialVoiceGuard.exe\"\n"
            "endlocal\n"
        )
        write_text_crlf(pkg_root / "2_Start_Voice_Console_GPU.bat", gui_bat, encoding="ascii")
        write_text_crlf(pkg_root / "2_Start_Voice_Console_CPU_Fallback.bat", cpu_bat, encoding="ascii")
    else:
        gui_bat = (
            "@echo off\n"
            "setlocal\n"
            "set \"IVSO_ASR_DEVICE=cpu\"\n"
            "cd /d \"%~dp0app\"\n"
            "start \"\" \"IndustrialVoiceGuard.exe\"\n"
            "endlocal\n"
        )
        write_text_crlf(pkg_root / "2_Start_Voice_Console.bat", gui_bat, encoding="ascii")

    # 3. Copy LICENSE & NOTICE
    for doc_name in ("LICENSE", "NOTICE"):
        shutil.copy2(REPO_ROOT / doc_name, pkg_root / doc_name)

    # 4. Clean open-source package README & QuickStart
    launch_lines = (
        "- `2_Start_Voice_Console_GPU.bat`：默认 GPU 加速启动（内置 CUDA 运行时）；\n"
        "- `2_Start_Voice_Console_CPU_Fallback.bat`：无独显或 GPU 异常时强制 CPU 启动。"
        if is_gpu
        else "- `2_Start_Voice_Console.bat`：一键启动工控语音安全控制台（ONNX CPU 离线推理）。"
    )
    readme = f"""# Industrial-Voice-Guard v1.0.0 — Windows 免安装离线包（{variant_zh}）

本交付包为 **Industrial-Voice-Guard** 官方开源预编译离线版（Apache-2.0），内置 PySide6 工业语音安全控制台、内置纯 Python 虚拟 PLC 仿真服务端、免安装 ONNX Runtime 推理引擎与微调后的 SenseVoice 工业语音识别 ONNX 模型，**无需安装 Python 或任何开发环境，断网双击即可完整体验**。

- 开源仓库（GitHub）：https://github.com/ANCUTEONION/Industrial-Voice-Guard
- 开源仓库（HUST Git）：https://git.hust.edu.cn/m202573736/Industrial-Voice-Guard

## 快速体验（无需实体 PLC，2 步跑通）

1. 解压本包到**不含中文与空格**的磁盘路径（如 `D:\\Industrial-Voice-Guard`）。
2. 双击 **`1_Start_Mock_PLC.bat`** 启动内置虚拟 PLC（监听 `opc.tcp://127.0.0.1:4840`）。
   - 在弹出的终端里可随时输入故障注入命令体验安全拦截：`estop on` / `estop off`（急停）、`door open` / `door close`（安全门）、`jam on` / `jam off`（堵料）、`mode manual` / `mode auto`、`status`。
3. 双击启动主控制台：
{launch_lines}
4. 首次启动等待约 5–15 秒加载本地 ONNX 语音模型，待界面显示 `ASR 就绪` 后即可按键说话或使用文本输入演练：
   - 试试说：`现在设备在运行吗？转速多少？`（只读问答，0 写入）
   - 试试说：`启动电机` → `把转速调到85%`（高风险二次确认）→ `确认`
   - 试试说：`不要停止` / `把转速调到150%`（否定与越界零写入拦截）

## 对接现场真实 PLC

编辑 `app/config/config.yaml`，将 `opcua.endpoint` 与 `opcua.namespace_uri` 修改为现场 OPC UA Server 地址后重启控制台即可。

## 目录结构

- `1_Start_Mock_PLC.bat`：启动内置虚拟 PLC OPC UA 仿真服务端；
- `2_Start_Voice_Console*.bat`：启动工控语音安全控制台；
- `app/`：Qt 控制台、虚拟 PLC 可执行程序、外置配置 `config/config.yaml` 与 11 条离线安全播报 WAV（`tts_cache/`）；
- `runtime/`：独立免安装 ASR Sidecar Python 运行时与 ONNX Runtime 依赖；
- `models/sensevoice-onnx/`：工业领域微调导出的 SenseVoice ONNX 模型与分词器；
- `vc_redist.x64.exe`：Microsoft VC++ 运行库（若在极简系统上首次启动报缺 DLL，双击安装一次即可）；
- `LICENSE` / `NOTICE`：Apache-2.0 开源许可证及第三方依赖与模型合规声明。
"""
    write_text_crlf(pkg_root / "README.md", readme, encoding="utf-8")


def assemble_variant(
    *,
    mode: str,
    pyinstaller_app_dir: Path,
    base_dist_dir: Path,
    out_dir: Path,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n[{mode.upper()}] Assembling clean package -> {out_dir}", flush=True)

    # 1. Refresh freshly built PyInstaller app/ cleanly
    app_dst = out_dir / "app"
    if app_dst.exists():
        shutil.rmtree(app_dst)
    copy_tree_fast(pyinstaller_app_dir, app_dst)

    # Ensure 11 offline fixed safety WAVs exist at app/tts_cache/
    tts_dst = app_dst / "tts_cache"
    tts_dst.mkdir(parents=True, exist_ok=True)
    wavs = sorted((REPO_ROOT / "tts_cache").glob("*.wav"))
    if len(wavs) < 11:
        raise RuntimeError(f"Expected >=11 offline safety WAVs in repo tts_cache, found {len(wavs)}")
    for wav in wavs:
        shutil.copy2(wav, tts_dst / wav.name)

    # Write clean portable config.yaml into both app/config and app/_internal/config
    cfg = build_package_config(mode=mode)
    cfg_yaml = yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False)
    for cfg_dir in (app_dst / "config", app_dst / "_internal" / "config"):
        cfg_dir.mkdir(parents=True, exist_ok=True)
        (cfg_dir / "config.yaml").write_text(cfg_yaml, encoding="utf-8")

    # 2. Copy pre-exported ONNX model directory
    copy_tree_fast(base_dist_dir / "models", out_dir / "models")

    # 3. Copy clean ONNX embedded runtime (excluding legacy verify scripts & __pycache__)
    runtime_dst = out_dir / "runtime"
    copy_tree_fast(
        base_dist_dir / "runtime",
        runtime_dst,
        exclude_dirs=("__pycache__", "industrial_asr"),
        exclude_files=("b2_package_verify.py",),
    )

    # Refresh runtime/industrial_asr and runtime/asr_server.py from clean open-source repo
    shutil.copy2(
        REPO_ROOT / "industrial_asr" / "voice_operator" / "asr_server.py",
        runtime_dst / "asr_server.py",
    )
    copy_tree_fast(
        REPO_ROOT / "industrial_asr",
        runtime_dst / "industrial_asr",
        exclude_dirs=("__pycache__",),
    )

    # 4. Copy vc_redist.x64.exe if present
    vc_src = base_dist_dir / "vc_redist.x64.exe"
    if vc_src.is_file():
        shutil.copy2(vc_src, out_dir / "vc_redist.x64.exe")

    # 5. Create empty outputs/ & logs/ folders and write clean launchers/docs
    (out_dir / "outputs").mkdir(exist_ok=True)
    (app_dst / "logs").mkdir(exist_ok=True)
    write_package_docs_and_launchers(out_dir, mode=mode)

    # Calculate final unpacked stats
    total_files = 0
    total_bytes = 0
    for r, _d, fs in os.walk(out_dir):
        for fn in fs:
            total_files += 1
            total_bytes += (Path(r) / fn).stat().st_size
    print(
        f"[{mode.upper()}] Unpacked: {total_files} files | "
        f"{total_bytes / 1024**3:.2f} GB ({total_bytes / 1024**2:.1f} MB)",
        flush=True,
    )
    return out_dir


def zip_and_hash(folder: Path, zip_path: Path, *, compresslevel: int = 1) -> None:
    if zip_path.exists():
        zip_path.unlink()
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in folder.rglob("*") if p.is_file())
    total_bytes = sum(p.stat().st_size for p in files)
    print(
        f"Compressing {folder.name} ({len(files)} files, {total_bytes / 1024**3:.2f} GB) "
        f"-> {zip_path.name} (deflate level={compresslevel}) ...",
        flush=True,
    )
    done_bytes = 0
    next_report_mb = 250
    with zipfile.ZipFile(
        zip_path,
        "w",
        compression=zipfile.ZIP_DEFLATED,
        compresslevel=compresslevel,
        allowZip64=True,
    ) as zf:
        for idx, fp in enumerate(files, 1):
            arc = fp.relative_to(folder.parent)
            zf.write(fp, arc)
            done_bytes += fp.stat().st_size
            done_mb = done_bytes / (1024 * 1024)
            if done_mb >= next_report_mb or idx == len(files):
                pct = (done_bytes / total_bytes * 100.0) if total_bytes else 100.0
                print(
                    f"  progress: {pct:5.1f}% ({done_mb:.0f} / {total_bytes / 1024**2:.0f} MB, {idx}/{len(files)} files)",
                    flush=True,
                )
                next_report_mb = int(done_mb // 250 + 1) * 250
    h = hashlib.sha256()
    with zip_path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    sz = zip_path.stat().st_size
    print(
        f"ARCHIVE READY: {zip_path} | {sz / 1024**3:.2f} GB ({sz / 1024**2:.1f} MB) | "
        f"SHA256={h.hexdigest()}",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Assemble clean Industrial-Voice-Guard ONNX release packages")
    parser.add_argument("--app-dir", required=True, help="PyInstaller dist/IndustrialVoiceGuard_App directory")
    parser.add_argument(
        "--cpu-base",
        default=os.environ.get("IVG_CPU_RUNTIME_BASE", ""),
        help="Path to pre-built ONNX CPU runtime + models base directory",
    )
    parser.add_argument(
        "--gpu-base",
        default=os.environ.get("IVG_GPU_RUNTIME_BASE", ""),
        help="Path to pre-built ONNX GPU runtime + models base directory",
    )
    parser.add_argument(
        "--out-root",
        default=str(REPO_ROOT / "release_artifacts"),
        help="Output directory for assembled release packages",
    )
    parser.add_argument("--modes", nargs="+", choices=["cpu", "gpu"], default=["cpu", "gpu"])
    parser.add_argument("--zip", action="store_true", help="Also produce ZIP archives and SHA256 hashes")
    parser.add_argument("--compresslevel", type=int, default=1, help="ZIP deflate compression level (0-9)")
    args = parser.parse_args()

    app_dir = Path(args.app_dir).resolve()
    out_root = Path(args.out_root).resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    for mode in args.modes:
        raw_base = args.gpu_base if mode == "gpu" else args.cpu_base
        if not raw_base:
            raise SystemExit(
                f"Missing --{mode}-base (or env IVG_{mode.upper()}_RUNTIME_BASE) for mode '{mode}'."
            )
        base_dir = Path(raw_base).resolve()
        pkg_name = f"Industrial-Voice-Guard-v1.0.0-win64-onnx-{mode}"
        pkg_dir = assemble_variant(
            mode=mode,
            pyinstaller_app_dir=app_dir,
            base_dist_dir=base_dir,
            out_dir=out_root / pkg_name,
        )
        if args.zip:
            zip_and_hash(pkg_dir, out_root / f"{pkg_name}.zip", compresslevel=args.compresslevel)


if __name__ == "__main__":
    main()
