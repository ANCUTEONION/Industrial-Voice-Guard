#!/usr/bin/env python3
"""ASR sidecar 服务端 -- 独立进程承载 FunASR/SenseVoice GPU 推理。

主程序(Qt 控制台)通过本机 TCP 调用本服务,两进程崩溃域隔离:ASR 崩溃
不会带走控制界面,控制台可重新拉起本服务。本脚本运行在交付包自带的
embeddable Python(runtime/python)下,与打包构建环境逐字节一致,从而
完全绕开 PyInstaller 对 torch/funasr 的 hook 分析。

协议(帧 = 4 字节小端长度 + UTF-8 JSON):
  请求 {"id":1,"action":"ping"}
  请求 {"id":2,"action":"transcribe","audio_b64":"...","language":null}
  响应 {"id":2,"ok":true,"result":{ASRResult 字段}} / {"ok":false,"error":"..."}

audio_b64 为 16kHz mono float32[-1,1] PCM 的 base64。每请求一条连接,
服务端串行处理,与本地 backend 的 _inference_lock 语义一致。
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import socket
import struct
import sys
import threading
import time
from pathlib import Path

import numpy as np

# 让 runtime python(工作目录任意)都能 import industrial_asr
# 交付包布局: runtime/asr_server.py + runtime/industrial_asr/
# 开发环境布局: industrial_asr/voice_operator/asr_server.py
_THIS_FILE = Path(__file__).resolve()
_PARENTS = _THIS_FILE.parents
# 优先检查同级目录是否有 industrial_asr (交付包布局)
_RUNTIME_DIR = _PARENTS[0]  # runtime/
if (_RUNTIME_DIR / "industrial_asr").is_dir():
    _SEARCH_DIR = _RUNTIME_DIR
else:
    # 回退到开发环境: industrial_asr/voice_operator/asr_server.py
    _SEARCH_DIR = _PARENTS[2]  # project root
if str(_SEARCH_DIR) not in sys.path:
    sys.path.insert(0, str(_SEARCH_DIR))

# 注意: SenseVoiceBackend 的 import 是延迟的(build_backend_from_config 内),
# B2 交付包只带 onnxruntime 链路, 顶层 import funasr/torch 会在包内直接失败。

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 27015
_MAX_FRAME_BYTES = 64 * 1024 * 1024  # 单帧上限,防异常客户端撑爆内存


def _log(message: str, log_file=None) -> None:
    line = "[%s] [asr_server] %s" % (time.strftime("%H:%M:%S"), message)
    print(line, flush=True)
    if log_file:
        try:
            with open(log_file, "a", encoding="utf-8") as handle:
                handle.write(line + "\n")
        except Exception:
            pass


def resolve_runtime_path(path: str, config_dir: Path) -> str:
    """相对路径优先按 config 所在目录解析,再回退 CWD。

    交付包内 config 在 <包>/config/,模型在 <包>/models/,与 config 相对
    定位最稳;开发环境沿袭「项目根当 CWD」的既有习惯。
    """
    candidate = Path(path)
    if candidate.is_absolute():
        return str(candidate)
    via_config = (config_dir / candidate).resolve()
    if via_config.exists():
        return str(via_config)
    return str((Path.cwd() / candidate).resolve())


def _cuda_runtime_ready() -> tuple[bool, str]:
    """实测 CUDA 是否真正可跑 kernel,而不只是设备可见。

    torch.cuda.is_available() 只检查设备枚举:在驱动可用但二进制不含
    当前 GPU 架构时(如 cu126 构建遇到 Blackwell sm_120)仍返回 True,
    首次 kernel 启动才报 "no kernel image is available"。这里跑一次
    微型 kernel 实测,把这类故障提前到启动阶段并触发 CPU 降级。
    """
    try:
        import torch

        if not torch.cuda.is_available():
            return False, "CUDA 设备不可用"
        probe = torch.ones(8, device="cuda")
        result = float((probe * 2).sum().item())
        del probe
        torch.cuda.synchronize()
        if result != 16.0:
            return False, "CUDA kernel 计算结果异常"
        return True, ""
    except Exception as exc:
        return False, "CUDA kernel 探测失败: %s" % exc


def build_backend_from_config(config_path: Path):
    """按主程序同一份 config.yaml 的 asr 段构建 ASR backend。

    backend 字段选择引擎:
    - sensevoice(默认): FunASR + torch(开发环境与 GPU 主包)
    - sensevoice_onnx:  onnxruntime 轻量链路(B2, 无 torch/funasr 依赖)
    """
    import yaml

    with open(config_path, "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle) or {}
    asr_conf = config.get("asr", {}) or {}
    config_dir = config_path.resolve().parent

    backend_kind = str(asr_conf.get("backend", "sensevoice")).strip().lower()
    if backend_kind in ("sensevoice_onnx", "sensevoice-onnx", "onnx"):
        from industrial_asr.asr_backend.onnx_backend import OnnxSenseVoiceBackend

        model = str(asr_conf.get("model", ""))
        if not model:
            raise ValueError("backend=sensevoice_onnx 需要 asr.model 指向 model.onnx")
        model = resolve_runtime_path(model, config_dir)
        # 环境变量覆盖 asr.device: 双 bat 启动器(GPU/CPU)的切换开关;
        # 不设置时行为与纯 config 完全一致, CPU 包零影响。
        env_device = os.environ.get("IVSO_ASR_DEVICE", "").strip().lower()
        if env_device:
            _log("IVSO_ASR_DEVICE=%s 覆盖 config asr.device" % env_device)
        # onnxruntime 的 CUDA EP 不可用时 backend 内部自动回退 CPU
        # (创建异常显式回退; 缺 CUDA DLL 时静默回退, 由 backend 校验),
        # 这里无需 torch 侧的 kernel 实测。
        return OnnxSenseVoiceBackend(
            model=model,
            device=env_device or str(asr_conf.get("device", "cpu")),
            use_itn=asr_conf.get("use_itn", True),
            language=asr_conf.get("language", "zh"),
            ctc_confidence=asr_conf.get("ctc_confidence", True),
            num_threads=int(asr_conf.get("ncpu", 4) or 4),
        )

    # model 传原始值:SenseVoice 的 AutoModel 会自己解析目录/ModelScope
    # ID;但相对路径必须解析为绝对路径,否则 CWD 不同时 FunASR 找不到模型目录。
    from industrial_asr.asr_backend.sensevoice_backend import SenseVoiceBackend

    model_id = str(asr_conf.get("model", "iic/SenseVoiceSmall"))
    model_path = Path(model_id)
    if not model_path.is_absolute() and not model_id.startswith("iic/"):
        # 相对路径按 config 目录解析;与 checkpoint 保持一致。
        model_id = resolve_runtime_path(model_id, config_dir)
    checkpoint = asr_conf.get("checkpoint")
    if checkpoint:
        # checkpoint 是相对模型目录的文件名;backend 内部会按
        # model 目录拼接,但交付包的 model 是相对 config 的路径,
        # backend 从 CWD 解析会失败;这里主动解析成绝对路径。
        checkpoint = resolve_runtime_path(str(checkpoint), config_dir)
    device = str(asr_conf.get("device", "cuda:0"))

    # 无 GPU/驱动异常/架构不匹配机器显式降级,避免现场环境差异导致进程直接崩掉。
    if device.startswith("cuda"):
        try:
            import torch  # noqa: F401
        except Exception as exc:  # pragma: no cover - torch 缺失属部署错误
            raise RuntimeError("torch 导入失败: %s" % exc)
        ready, reason = _cuda_runtime_ready()
        if not ready:
            _log("%s,device 降级为 cpu" % reason)
            device = "cpu"

    return SenseVoiceBackend(
        model=model_id,
        checkpoint=checkpoint,
        device=device,
        use_itn=asr_conf.get("use_itn", True),
        language=asr_conf.get("language", "zh"),
        ncpu=int(asr_conf.get("ncpu", 1) or 1),
        ctc_confidence=asr_conf.get("ctc_confidence", False),
        ctc_max_elements=int(asr_conf.get("ctc_max_elements", 8_000_000) or 0),
    )


def _recv_exact(conn: socket.socket, size: int) -> bytes:
    chunks = []
    remaining = size
    while remaining > 0:
        chunk = conn.recv(min(remaining, 1 << 20))
        if not chunk:
            raise ConnectionError("peer closed mid-frame")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def _read_request(conn: socket.socket) -> dict:
    header = _recv_exact(conn, 4)
    (length,) = struct.unpack("<I", header)
    if length <= 0 or length > _MAX_FRAME_BYTES:
        raise ValueError("bad frame length: %d" % length)
    payload = _recv_exact(conn, length)
    return json.loads(payload.decode("utf-8"))


def _write_response(conn: socket.socket, payload: dict) -> None:
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    conn.sendall(struct.pack("<I", len(data)) + data)


def _result_to_dict(result) -> dict:
    return {
        "text": result.text,
        "has_punctuation": bool(result.has_punctuation),
        "language": result.language,
        "logprob_mean": float(result.logprob_mean),
        "inference_ms": float(result.inference_ms),
        "backend_name": result.backend_name,
        "extras": getattr(result, "extras", {}) or {},
    }


def serve(backend: SenseVoiceBackend, host: str, port: int, log_file=None) -> None:
    lock = threading.Lock()  # 串行化推理,等价本地 _inference_lock
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind((host, port))
    server.listen(4)
    _log("listening on %s:%d" % (host, port), log_file)

    while True:
        try:
            conn, addr = server.accept()
        except OSError as exc:
            _log("accept failed: %s" % exc, log_file)
            continue
        with conn:
            conn.settimeout(300.0)
            try:
                while True:
                    request = _read_request(conn)
                    request_id = request.get("id")
                    action = request.get("action")
                    if action == "ping":
                        _write_response(conn, {
                            "id": request_id, "ok": True,
                            "result": {"backend": backend.name},
                        })
                        continue
                    if action == "shutdown":
                        _write_response(conn, {"id": request_id, "ok": True})
                        _log("shutdown requested by client", log_file)
                        return
                    if action == "transcribe":
                        audio_b64 = request.get("audio_b64") or ""
                        raw = base64.b64decode(audio_b64)
                        audio = np.frombuffer(raw, dtype="<f4").astype(
                            np.float32)
                        if audio.size < 1:
                            raise ValueError("ASR 音频为空")
                        language = request.get("language")
                        started = time.time()
                        with lock:
                            if language:
                                result = backend.transcribe_array_with_language(
                                    audio, str(language))
                            else:
                                result = backend.transcribe_array(audio)
                        _log("transcribe %d samples in %.0f ms -> %r" % (
                            audio.size, (time.time() - started) * 1000.0,
                            result.text), log_file)
                        _write_response(conn, {
                            "id": request_id, "ok": True,
                            "result": _result_to_dict(result),
                        })
                        continue
                    raise ValueError("unknown action: %r" % action)
            except (ConnectionError, socket.timeout) as exc:
                # 对端断开/超时属正常生命周期,继续服务下一个连接
                _log("connection end: %s" % exc, log_file)
            except Exception as exc:
                _log("request error: %s" % exc, log_file)
                try:
                    _write_response(conn, {"id": None, "ok": False,
                                           "error": str(exc)})
                except Exception:
                    pass


def _chdir_to_package_root() -> None:
    """确保 CWD 在交付包根目录,相对模型路径才能正确解析。

    交付包布局:
      IVSO_Voice_v1/           ← 包根(CWD 应在此)
      ├── app/config/config.yaml
      ├── models/sensevoice-industrial-finetune/...
      └── runtime/asr_server.py  (或 runtime/industrial_asr/voice_operator/asr_server.py)

    start.bat 先 cd 到 app/ 再启动 Qt exe,sidecar 子进程继承 CWD=app/,
    导致 models/ 相对路径解析到 app/models/(不存在)。此函数在 main() 入口
    处 chdir 到包根,确保 FunASR AutoModel 能找到本地模型目录。
    """
    cwd = Path.cwd()
    # 交付包: CWD 在 app/ 下,上一级就是包根
    if (cwd / "models").is_dir() and (cwd / "runtime").is_dir():
        # CWD 已经是包根,无需切换
        return
    parent = cwd.parent
    if (parent / "models").is_dir() and (parent / "runtime").is_dir():
        import os
        os.chdir(str(parent))
        _log("chdir to package root: %s" % parent)
        return
    # 开发环境: asr_server.py 在 industrial_asr/voice_operator/,
    # 包根是 project root(CWD 通常是项目根,无需切换)
    # 也可能是从 runtime/ 运行,此时 models/ 在上两级
    grandparent = cwd.parent.parent
    if (grandparent / "models").is_dir() and (grandparent / "runtime").is_dir():
        import os
        os.chdir(str(grandparent))
        _log("chdir to project root: %s" % grandparent)


def main() -> int:
    parser = argparse.ArgumentParser(description="IVSO ASR sidecar server")
    parser.add_argument("--config", required=True, help="config.yaml 路径")
    parser.add_argument("--host", default=DEFAULT_HOST)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--log-file", default=None, help="追加写运行日志")
    parser.add_argument("--runtime-check", action="store_true",
                        help="加载模型做一次哑推理后退出(不监听端口)")
    args = parser.parse_args()

    # ★ 先解析 config 路径(相对路径从原始 CWD 解析),再 chdir。
    #   否则 chdir 到包根后,相对 config 路径会解析到错误位置
    #   (如 config/config.yaml → <pkg>/config/config.yaml 而非 <pkg>/app/config/...).
    config_path = Path(args.config).resolve()
    _chdir_to_package_root()
    _log("starting, config=%s" % config_path, args.log_file)
    backend = build_backend_from_config(config_path)
    started = time.time()
    backend.warmup()
    # 如实记录实际生效的设备(backend 在 CUDA EP 不可用时会改写 _device),
    # 现场从日志即可确认 GPU 是否真正激活。
    _log("model warmup done in %.1fs, device=%s"
         % (time.time() - started, getattr(backend, "_device", "?")), args.log_file)

    if args.runtime_check:
        silence = np.zeros(16000, dtype=np.float32)
        result = backend.transcribe_array(silence)
        _log("runtime-check ok: %r" % result.text, args.log_file)
        return 0

    serve(backend, args.host, args.port, args.log_file)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
