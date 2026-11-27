#!/usr/bin/env python3
"""RemoteASRBackend -- 通过本机 TCP 调用 asr_server.py sidecar 的客户端。

与 SenseVoiceBackend 保持鸭子类型兼容(name / warmup / transcribe_array /
transcribe_array_with_language),因此 voice_loop 与 qt_ui 的调用点零改动。
首次 warmup 连不上时,可按 config 指示自动拉起 sidecar 子进程并轮询等待
模型就绪,实现「双击一个 exe」的交付体验。
"""

from __future__ import annotations

import base64
import json
import os
import socket
import struct
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, Optional

from industrial_asr.asr_backend.base import ASRResult


class RemoteASRBackend:
    """ASR backend proxy: forward PCM to the sidecar over localhost TCP."""

    name = "remote-sensevoice"

    def __init__(
        self,
        remote_conf: Optional[Dict[str, Any]] = None,
        *,
        config_dir: str | Path | None = None,
    ) -> None:
        conf = dict(remote_conf or {})
        self._host = str(conf.get("host", "127.0.0.1"))
        self._port = int(conf.get("port", 27015) or 27015)
        self._request_timeout_s = float(conf.get("request_timeout_s", 60) or 60)
        self._startup_timeout_s = float(conf.get("startup_timeout_s", 180) or 180)
        self._config_dir = Path(config_dir).resolve() if config_dir else Path.cwd()
        self._python_exe = self._resolve_path(conf.get("python_exe"))
        self._service_script = self._resolve_path(conf.get("service_script"))
        self._service_args = list(conf.get("extra_args") or [])
        self._config_path = self._resolve_path(conf.get("config"))
        self._process: Optional[subprocess.Popen] = None
        # Only terminate a process launched by this backend.  A sidecar that
        # was already listening before the UI started may be shared by other
        # clients and must remain alive across a normal UI restart.
        self._owns_process = False

    # ------------------------------------------------------------ path utils

    def _resolve_path(self, value) -> Optional[str]:
        """相对路径按 config 所在目录解析(交付包结构基准)。"""
        if not value:
            return None
        candidate = Path(str(value))
        if candidate.is_absolute():
            return str(candidate)
        return str((self._config_dir / candidate).resolve())

    # ------------------------------------------------------------ transport

    def _connect(self) -> socket.socket:
        conn = socket.create_connection(
            (self._host, self._port), timeout=min(self._request_timeout_s, 10.0))
        conn.settimeout(self._request_timeout_s)
        return conn

    def _request(self, payload: Dict[str, Any],
                 timeout_s: Optional[float] = None) -> Dict[str, Any]:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        conn = self._connect()
        if timeout_s is not None:
            conn.settimeout(timeout_s)
        try:
            conn.sendall(struct.pack("<I", len(data)) + data)
            header = self._recv_exact(conn, 4)
            (length,) = struct.unpack("<I", header)
            if length <= 0 or length > 64 * 1024 * 1024:
                raise RuntimeError("ASR 服务返回异常帧长度: %d" % length)
            body = json.loads(self._recv_exact(conn, length).decode("utf-8"))
        finally:
            conn.close()
        if not body.get("ok"):
            raise RuntimeError("ASR 服务错误: %s" % body.get("error", "未知"))
        return body

    @staticmethod
    def _recv_exact(conn: socket.socket, size: int) -> bytes:
        chunks = []
        remaining = size
        while remaining > 0:
            chunk = conn.recv(min(remaining, 1 << 20))
            if not chunk:
                raise ConnectionError("ASR 服务连接中断")
            chunks.append(chunk)
            remaining -= len(chunk)
        return b"".join(chunks)

    def _ping(self) -> bool:
        try:
            self._request({"id": 0, "action": "ping"})
            return True
        except Exception:
            return False

    # ------------------------------------------------------------ lifecycle

    def warmup(self) -> None:
        """确保 sidecar 存活且由本进程托管(必要时接管/重启已有实例)。

        端口上已有 sidecar 响应时(上次异常退出遗留的孤儿,或调试时手动
        启动的实例),先协议 shutdown 再拉起自有实例:close() 只停自己
        拉起的进程,接管遗留实例才能保证退出后交付包目录可改名
        (2026-09-11 决赛验收要求)。
        """
        if self._ping():
            if self._owns_process and self._process is not None and \
                    self._process.poll() is None:
                return  # 本实例自有的 sidecar 已就绪,无需重启
            try:
                self._request({"id": -1, "action": "shutdown"}, timeout_s=3.0)
            except Exception:
                pass
            # 等旧实例真正释放端口,最多 5 秒;仍存活时继续拉起,新实例
            # 会因端口占用启动即退出并给出明确报错。
            deadline = time.time() + 5.0
            while time.time() < deadline and self._ping():
                time.sleep(0.25)
        self._launch_service()
        deadline = time.time() + self._startup_timeout_s
        last_error = "ASR 服务未在 %.0f 秒内就绪" % self._startup_timeout_s
        while time.time() < deadline:
            if self._process is not None and self._process.poll() is not None:
                raise RuntimeError(
                    "ASR 服务进程启动即退出(exit=%d),详见 runtime 日志"
                    % self._process.returncode)
            if self._ping():
                break
            time.sleep(0.5)
        else:
            raise RuntimeError(last_error)
        # 模型已在 sidecar 内 warmup;客户端无需再做任何加载。

    def _launch_service(self) -> None:
        if not self._python_exe or not self._service_script:
            raise RuntimeError(
                "ASR 服务(%s:%d)未运行,且 config 未配置自动拉起路径"
                % (self._host, self._port))
        if not Path(self._python_exe).is_file():
            raise RuntimeError("ASR 服务 Python 不存在: %s" % self._python_exe)
        if not Path(self._service_script).is_file():
            raise RuntimeError("ASR 服务脚本不存在: %s" % self._service_script)

        config_path = self._config_path or str(
            self._config_dir / "config.yaml")
        log_path = Path(self._config_dir).parent / "logs" / "asr_server.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)

        command = [
            self._python_exe, self._service_script,
            "--config", config_path,
            "--host", self._host,
            "--port", str(self._port),
            "--log-file", str(log_path),
        ] + [str(arg) for arg in self._service_args]

        creationflags = 0
        if os.name == "nt":
            # 主程序为 windowed exe,拉起子进程必须显式抑制控制台闪窗
            creationflags = subprocess.CREATE_NO_WINDOW
        # 子进程 stdout 重定向到文件时默认走本地码页,显式 UTF-8 防日志乱码
        child_env = dict(os.environ)
        child_env["PYTHONIOENCODING"] = "utf-8"
        with open(log_path, "a", encoding="utf-8") as log_handle:
            log_handle.write("\n[launch] %s\n" % " ".join(command))
            self._process = subprocess.Popen(
                command,
                stdout=log_handle,
                stderr=subprocess.STDOUT,
                env=child_env,
                # 不改 cwd:模型路径按 config 目录/CWD 回退链解析,两代
                # 环境的开发习惯(项目根 CWD)与交付包(config 相对)都兼容。
                creationflags=creationflags,
            )
        # 挂进 KILL_ON_JOB_CLOSE 守护 Job:主程序崩溃/被任务管理器强杀时,
        # 内核随 Job 句柄关闭把 sidecar 整树终止,交付包目录不留残留进程
        # (2026-09-11 决赛验收:关闭程序后目录必须能改名)。
        try:
            from industrial_asr.voice_operator.win_child_guard import assign_process
            assign_process(self._process)
        except Exception:
            pass
        self._owns_process = True

    def close(self) -> None:
        """Stop only a sidecar launched by this backend instance.

        A graceful protocol shutdown is attempted first.  If the child is
        wedged (for example inside native model code), use terminate/kill as
        a bounded fallback so a Qt close cannot leave an orphaned GPU process.
        An externally-owned hot sidecar is deliberately not shut down.
        """
        process = self._process
        owns_process = self._owns_process
        if not owns_process or process is None:
            return

        try:
            if process.poll() is None:
                try:
                    self._request({"id": -1, "action": "shutdown"}, timeout_s=3.0)
                except Exception:
                    pass
            try:
                process.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                self._force_stop_process(process)
            except Exception:
                # Some Popen test doubles and older Python implementations do
                # not expose TimeoutExpired consistently; still use the hard
                # stop fallback for an owned child.
                self._force_stop_process(process)
        finally:
            self._process = None
            self._owns_process = False

    @staticmethod
    def _force_stop_process(process: subprocess.Popen) -> None:
        """Best-effort bounded termination, including Windows child trees."""
        try:
            pid = int(process.pid)
        except (AttributeError, TypeError, ValueError):
            pid = None
        if os.name == "nt" and pid is not None:
            try:
                subprocess.run(
                    ["taskkill", "/PID", str(pid), "/T", "/F"],
                    check=False,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=2.0,
                )
            except Exception:
                pass
        try:
            if process.poll() is None:
                process.terminate()
        except Exception:
            pass
        try:
            process.wait(timeout=1.0)
            return
        except Exception:
            pass
        try:
            if process.poll() is None:
                process.kill()
        except Exception:
            pass
        try:
            process.wait(timeout=1.0)
        except Exception:
            pass

    # ------------------------------------------------------------ ASR api

    def _transcribe(self, audio, language: Optional[str]) -> ASRResult:
        import numpy as np

        array = np.asarray(audio, dtype=np.float32).reshape(-1)
        if array.size < 1:
            raise ValueError("ASR 音频为空")
        payload = {
            "id": 1,
            "action": "transcribe",
            "audio_b64": base64.b64encode(
                np.ascontiguousarray(array, dtype=np.float32).tobytes()
            ).decode("ascii"),
        }
        if language:
            payload["language"] = str(language)
        body = self._request(payload)
        result = body.get("result") or {}
        return ASRResult(
            text=str(result.get("text", "")),
            has_punctuation=bool(result.get("has_punctuation", False)),
            language=result.get("language"),
            logprob_mean=float(result.get("logprob_mean", 0.0) or 0.0),
            inference_ms=float(result.get("inference_ms", 0.0) or 0.0),
            backend_name=str(result.get("backend_name", self.name)),
            extras=dict(result.get("extras") or {}),
        )

    def transcribe_array(self, audio) -> ASRResult:
        return self._transcribe(audio, None)

    def transcribe_array_with_language(self, audio, language: str) -> ASRResult:
        return self._transcribe(audio, language)
