"""Windows Job Object 守护:主程序无论以何种方式退出,子进程全树终止。

背景(2026-09-11 决赛验收):程序关闭后交付包目录必须能改名,即不允许
残留任何 python.exe sidecar。closeEvent 的协议 shutdown + taskkill 已
覆盖正常退出,但任务管理器强杀/崩溃路径没有清理机会。把 sidecar 挂进
带 ``JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`` 的 Job Object:主进程死亡时
内核自动关闭 Job 句柄,整棵进程树被强制终止(Chrome/VSCode 同款防孤儿
机制),从机制上保证「关掉程序后文件夹一定可以改名」。

纯 Win32 API + ctypes,不引入新依赖;非 Windows 平台全部安全退化为
no-op。Windows 8+ 支持嵌套 Job,PyInstaller exe 场景同样可用。
"""

from __future__ import annotations

import ctypes
import os
import sys
from ctypes import wintypes
from typing import Optional

# win32 API 常量
_JobObjectExtendedLimitInformation = 9
_JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000
_PROCESS_SET_QUOTA = 0x0100
_PROCESS_TERMINATE = 0x0001

# 句柄状态: None=未初始化, False=本平台不可用, int=已创建的 Job 句柄。
_JOB_HANDLE: Optional[object] = None

_kernel32 = None


class _IO_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("ReadOperationCount", ctypes.c_ulonglong),
        ("WriteOperationCount", ctypes.c_ulonglong),
        ("OtherOperationCount", ctypes.c_ulonglong),
        ("ReadTransferCount", ctypes.c_ulonglong),
        ("WriteTransferCount", ctypes.c_ulonglong),
        ("OtherTransferCount", ctypes.c_ulonglong),
    ]


class _JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
    _fields_ = [
        ("PerProcessUserTimeLimit", ctypes.c_longlong),
        ("PerJobUserTimeLimit", ctypes.c_longlong),
        ("LimitFlags", wintypes.DWORD),
        ("MinimumWorkingSetSize", ctypes.c_size_t),
        ("MaximumWorkingSetSize", ctypes.c_size_t),
        ("ActiveProcessLimit", wintypes.DWORD),
        ("Affinity", ctypes.c_size_t),
        ("PriorityClass", wintypes.DWORD),
        ("SchedulingClass", wintypes.DWORD),
    ]


class _JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
    _fields_ = [
        ("BasicLimitInformation", _JOBOBJECT_BASIC_LIMIT_INFORMATION),
        ("IoInfo", _IO_COUNTERS),
        ("ProcessMemoryLimit", ctypes.c_size_t),
        ("JobMemoryLimit", ctypes.c_size_t),
        ("PeakProcessMemoryUsed", ctypes.c_size_t),
        ("PeakJobMemoryUsed", ctypes.c_size_t),
    ]


def _load_kernel32():
    global _kernel32
    if _kernel32 is not None:
        return _kernel32
    if os.name != "nt" or not sys.platform.startswith("win"):
        _kernel32 = False
        return None
    try:
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.CreateJobObjectW.restype = wintypes.HANDLE
        kernel32.CreateJobObjectW.argtypes = [wintypes.LPVOID, wintypes.LPCWSTR]
        kernel32.SetInformationJobObject.restype = wintypes.BOOL
        kernel32.SetInformationJobObject.argtypes = [
            wintypes.HANDLE, ctypes.c_int, wintypes.LPVOID, wintypes.DWORD]
        kernel32.AssignProcessToJobObject.restype = wintypes.BOOL
        kernel32.AssignProcessToJobObject.argtypes = [
            wintypes.HANDLE, wintypes.HANDLE]
        kernel32.OpenProcess.restype = wintypes.HANDLE
        kernel32.OpenProcess.argtypes = [
            wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel32.CloseHandle.restype = wintypes.BOOL
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        _kernel32 = kernel32
        return kernel32
    except Exception:
        _kernel32 = False
        return None


def _ensure_job():
    """按需创建(一次)带 KILL_ON_JOB_CLOSE 的守护 Job,返回句柄或 None。"""
    global _JOB_HANDLE
    if _JOB_HANDLE is not None:
        return _JOB_HANDLE or None
    kernel32 = _load_kernel32()
    if kernel32 is None:
        _JOB_HANDLE = False
        return None
    try:
        handle = kernel32.CreateJobObjectW(None, None)
        if not handle:
            _JOB_HANDLE = False
            return None
        info = _JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
        info.BasicLimitInformation.LimitFlags = _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if not kernel32.SetInformationJobObject(
                handle, _JobObjectExtendedLimitInformation,
                ctypes.byref(info), ctypes.sizeof(info)):
            kernel32.CloseHandle(handle)
            _JOB_HANDLE = False
            return None
        _JOB_HANDLE = handle
        return handle
    except Exception:
        _JOB_HANDLE = False
        return None


def assign_process(process=None, pid=None) -> bool:
    """把子进程挂进守护 Job;返回是否成功(失败不影响主流程)。

    ``process`` 接受 subprocess.Popen(优先复用其内部进程句柄),
    也可以只给 ``pid``。进程随后死亡/被杀都会自动从 Job 移除;
    主进程退出时 Job 内仍存活的进程会被内核一并终止。
    """
    job = _ensure_job()
    kernel32 = _load_kernel32()
    if not job or kernel32 is None:
        return False
    handle = None
    own_handle = False
    if process is not None:
        raw = getattr(process, "_handle", None)
        if isinstance(raw, int) and raw:
            handle = raw  # Popen 管理生命周期的进程句柄,不可在此关闭
    if not handle:
        target_pid = pid
        if target_pid is None and process is not None:
            target_pid = getattr(process, "pid", None)
        if not target_pid:
            return False
        try:
            handle = kernel32.OpenProcess(
                _PROCESS_SET_QUOTA | _PROCESS_TERMINATE, False, int(target_pid))
        except Exception:
            return False
        if not handle:
            return False
        own_handle = True
    try:
        return bool(kernel32.AssignProcessToJobObject(job, handle))
    except Exception:
        return False
    finally:
        if own_handle and handle:
            try:
                kernel32.CloseHandle(handle)
            except Exception:
                pass


def job_handle():
    """当前守护 Job 句柄(测试与诊断用);不可用时返回 None。"""
    return _ensure_job()


def close_job() -> bool:
    """显式关闭守护 Job(测试用):触发 KILL_ON_JOB_CLOSE 杀掉 Job 内进程。"""
    global _JOB_HANDLE
    kernel32 = _load_kernel32()
    handle = _JOB_HANDLE
    _JOB_HANDLE = None
    if not handle or kernel32 is None or handle is False:
        return False
    try:
        return bool(kernel32.CloseHandle(handle))
    except Exception:
        return False
