# -*- coding: utf-8 -*-
"""win_child_guard(Job Object 守护)行为测试。

决赛验收要求(2026-09-11):程序关闭后交付包目录必须能改名——即不允许
残留 python.exe sidecar。本模块用真实子进程验证 KILL_ON_JOB_CLOSE:
守护 Job 关闭时,挂进 Job 的子进程被内核强制终止。
"""
import subprocess
import sys
import time
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

pytestmark = pytest.mark.skipif(
    sys.platform != "win32", reason="Job Object 仅 Windows 可用")

from industrial_asr.voice_operator import win_child_guard  # noqa: E402


@pytest.fixture(autouse=True)
def _reset_job_state():
    win_child_guard._JOB_HANDLE = None
    yield
    # close_job 已在用例内显式触发;残留句柄统一清掉,避免跨用例串扰
    if win_child_guard._JOB_HANDLE:
        win_child_guard.close_job()
    win_child_guard._JOB_HANDLE = None


def test_job_handle_created_once():
    handle = win_child_guard.job_handle()
    assert handle, "应能创建 KILL_ON_JOB_CLOSE 的守护 Job"
    assert win_child_guard.job_handle() == handle  # 幂等:复用同一句柄


def test_assign_process_kills_child_when_job_closes():
    """核心行为:关掉 Job 句柄 → 挂进 Job 的子进程被内核终止。"""
    handle = win_child_guard.job_handle()
    assert handle

    child = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(60)"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        assert child.poll() is None
        assert win_child_guard.assign_process(child) is True
        # Job 句柄关闭(等价于主进程死亡) → 子进程必须被终止
        assert win_child_guard.close_job() is True
        deadline = time.time() + 5.0
        while time.time() < deadline and child.poll() is None:
            time.sleep(0.1)
        assert child.poll() is not None, "Job 关闭后子进程应被强制终止"
    finally:
        if child.poll() is None:
            child.kill()
            child.wait(timeout=5)


def test_assign_by_pid_only():
    child = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(60)"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        assert win_child_guard.assign_process(pid=child.pid) is True
    finally:
        child.kill()
        child.wait(timeout=5)


def test_assign_invalid_pid_returns_false():
    # Windows pid 空间大,取一个几乎不可能存在的
    assert win_child_guard.assign_process(pid=0x7FFFFFF0) is False
    assert win_child_guard.assign_process() is False  # 无参数


def test_assign_dead_process_returns_false():
    child = subprocess.Popen(
        [sys.executable, "-c", "pass"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    child.wait(timeout=10)
    assert win_child_guard.assign_process(pid=child.pid) is False


def test_close_job_twice_is_safe():
    assert win_child_guard.job_handle()
    assert win_child_guard.close_job() is True
    assert win_child_guard.close_job() is False  # 已关闭,无残留句柄
