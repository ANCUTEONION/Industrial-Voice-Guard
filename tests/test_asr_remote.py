"""RemoteASRBackend / asr_server 帧协议往返测试。

不起真实 SenseVoice 模型:在线程内起一个实现同款帧协议的 mock server,
验证客户端的请求编码、响应解码、错误传播与 shutdown 流程。
"""

import base64
import json
import subprocess
import struct
import threading
from pathlib import Path

import pytest

from industrial_asr.voice_operator.asr_remote import RemoteASRBackend


class _MockServer:
    """按 asr_server.py 的帧协议回放固定结果的本地服务。"""

    def __init__(self, responses):
        self.responses = list(responses)
        self.requests = []
        self._sock = None
        self.port = None
        self._thread = None
        self.shut_down = threading.Event()

    def start(self):
        import socket

        self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind(("127.0.0.1", 0))
        self._sock.listen(1)
        self.port = self._sock.getsockname()[1]
        self._thread = threading.Thread(target=self._serve, daemon=True)
        self._thread.start()
        return self

    def _serve(self):
        conn, _ = self._sock.accept()
        with conn:
            conn.settimeout(5.0)
            while True:
                header = self._recv_exact(conn, 4)
                (length,) = struct.unpack("<I", header)
                request = json.loads(self._recv_exact(conn, length).decode("utf-8"))
                self.requests.append(request)
                response = self.responses.pop(0)
                if response == "CLOSE":
                    conn.close()
                    return
                data = json.dumps(response, ensure_ascii=False).encode("utf-8")
                conn.sendall(struct.pack("<I", len(data)) + data)
                if request.get("action") == "shutdown":
                    self.shut_down.set()
                    return

    @staticmethod
    def _recv_exact(conn, size):
        chunks = []
        remaining = size
        while remaining > 0:
            chunk = conn.recv(min(remaining, 4096))
            if not chunk:
                raise ConnectionError("closed")
            chunks.append(chunk)
            remaining -= len(chunk)
        return b"".join(chunks)

    def close(self):
        try:
            self._sock.close()
        except Exception:
            pass


def _ok_result(text="启动"):
    return {
        "id": 1,
        "ok": True,
        "result": {
            "text": text,
            "has_punctuation": False,
            "language": "zh",
            "logprob_mean": -0.2,
            "inference_ms": 42.0,
            "backend_name": "sensevoice-small",
            "extras": {"conf": 0.9},
        },
    }


@pytest.fixture
def mock_server():
    servers = []

    def _make(responses):
        server = _MockServer(responses).start()
        servers.append(server)
        return server

    yield _make
    for server in servers:
        server.close()


def _backend(port):
    return RemoteASRBackend(
        {"host": "127.0.0.1", "port": port, "request_timeout_s": 5.0})


def test_transcribe_array_roundtrip(mock_server):
    server = mock_server([_ok_result("换向")])
    backend = _backend(server.port)

    import numpy as np

    audio = np.linspace(-0.5, 0.5, 1600, dtype=np.float32)
    result = backend.transcribe_array(audio)

    assert result.text == "换向"
    assert result.backend_name == "sensevoice-small"
    assert result.logprob_mean == pytest.approx(-0.2)
    assert result.extras == {"conf": 0.9}

    request = server.requests[0]
    assert request["action"] == "transcribe"
    decoded = base64.b64decode(request["audio_b64"])
    assert len(decoded) == 1600 * 4  # float32
    assert "language" not in request


def test_transcribe_with_language_passes_hint(mock_server):
    server = mock_server([_ok_result("auto cycle start")])
    backend = _backend(server.port)

    import numpy as np

    result = backend.transcribe_array_with_language(
        np.zeros(160, dtype=np.float32), "en")
    assert result.text == "auto cycle start"
    assert server.requests[0].get("language") == "en"


def test_error_response_raises(mock_server):
    server = mock_server([{"id": 1, "ok": False, "error": "boom"}])
    backend = _backend(server.port)

    import numpy as np

    with pytest.raises(RuntimeError, match="boom"):
        backend.transcribe_array(np.ones(16, dtype=np.float32))


def test_empty_audio_rejected_before_network(mock_server):
    server = mock_server([])
    backend = _backend(server.port)

    import numpy as np

    with pytest.raises(ValueError):
        backend.transcribe_array(np.zeros(0, dtype=np.float32))
    assert server.requests == []


def test_warmup_requires_service_without_launch_config():
    # 未运行的服务 + 未配置自动拉起 -> 明确报错而不是无限等待
    backend = RemoteASRBackend({"host": "127.0.0.1", "port": 59999,
                                "request_timeout_s": 1.0})
    with pytest.raises(RuntimeError, match="未配置自动拉起"):
        backend.warmup()


def test_relative_paths_resolve_against_config_dir(tmp_path):
    backend = RemoteASRBackend(
        {"python_exe": "../runtime/python/python.exe",
         "service_script": "../runtime/asr_server.py"},
        config_dir=tmp_path / "config",
    )
    # config_dir 不需要真实存在:解析只是字符串拼接
    assert backend._python_exe == str(
        (tmp_path / "runtime" / "python" / "python.exe").resolve())
    assert backend._service_script == str(
        (tmp_path / "runtime" / "asr_server.py").resolve())


def test_close_does_not_stop_externally_owned_sidecar(monkeypatch):
    backend = _backend(59998)
    process = object()
    backend._process = process
    backend._owns_process = False

    backend.close()

    assert backend._process is process
    assert backend._owns_process is False


def test_warmup_takes_over_external_sidecar(monkeypatch):
    """端口上已有遗留 sidecar(上次异常退出孤儿):先协议 shutdown 再拉起
    自有实例,保证 close() 一定能停掉它(交付包目录可改名验收)。"""
    backend = _backend(59996)
    calls = {"shutdown": [], "launch": 0}

    def fake_request(payload, timeout_s=None):
        if payload.get("action") == "shutdown":
            calls["shutdown"].append(payload)
            return {"ok": True}

    # 首查 ping 通(发现遗留实例);shutdown 循环里再 ping 一次仍通、
    # 之后转 False(旧实例释放端口)。
    pings = iter([True, True, False])

    monkeypatch.setattr(backend, "_request", fake_request)
    monkeypatch.setattr(backend, "_ping", lambda: next(pings, False))
    # 拉起后模型就绪:launch 时把 ping 切为 True,让 warmup 等待循环结束
    def fake_launch():
        calls["launch"] += 1
        monkeypatch.setattr(backend, "_ping", lambda: True)

    monkeypatch.setattr(backend, "_launch_service", fake_launch)

    backend.warmup()

    assert len(calls["shutdown"]) == 1  # 遗留实例被协议关停
    assert calls["launch"] == 1         # 自有实例被拉起并接管


def test_warmup_owned_alive_sidecar_not_restarted(monkeypatch):
    """自己拉起的 sidecar 已就绪:warmup 幂等,不重启不重复拉起。"""
    backend = _backend(59995)

    class _Alive:
        pid = 111

        @staticmethod
        def poll():
            return None

    backend._process = _Alive()
    backend._owns_process = True

    def fail_request(*_args, **_kwargs):
        raise AssertionError("已就绪的自有 sidecar 不应再发任何请求")

    monkeypatch.setattr(backend, "_ping", lambda: True)
    monkeypatch.setattr(backend, "_request", fail_request)
    monkeypatch.setattr(
        backend, "_launch_service",
        lambda: (_ for _ in ()).throw(AssertionError("不应重新拉起")))

    backend.warmup()  # 应直接返回,不抛不重启


def test_close_force_stops_owned_sidecar_when_graceful_wait_times_out(monkeypatch):
    class HungProcess:
        pid = 12345

        def __init__(self):
            self.returncode = None
            self.wait_calls = 0
            self.terminated = False
            self.killed = False

        def poll(self):
            return self.returncode

        def wait(self, timeout=None):
            self.wait_calls += 1
            if self.wait_calls == 1:
                raise subprocess.TimeoutExpired("asr-sidecar", timeout)
            self.returncode = -15 if self.terminated else -9
            return self.returncode

        def terminate(self):
            self.terminated = True

        def kill(self):
            self.killed = True
            self.returncode = -9

    backend = _backend(59997)
    process = HungProcess()
    backend._process = process
    backend._owns_process = True
    monkeypatch.setattr(backend, "_request", lambda *args, **kwargs: (_ for _ in ()).throw(
        TimeoutError("sidecar unresponsive")))
    # Exercise the portable terminate/kill fallback without invoking the
    # Windows taskkill executable in a unit test.
    monkeypatch.setattr("industrial_asr.voice_operator.asr_remote.os.name", "posix")

    backend.close()

    assert process.terminated or process.killed
    assert backend._process is None
    assert backend._owns_process is False
