#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright 2026 Industrial-Voice-Guard Contributors
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0
"""Industrial voice safety decision engine and closed-loop operator runtime.

Implements the seven-gate industrial safety pipeline:
  Gate 1: ASR confidence & empty-utterance filter (Repeat)
  Gate 2: Explicit negation guard prior to parameter checks (Reject, zero writes)
  Gate 3: Structured bilingual intent & numeric parser + status QA branch
  Gate 4: Local static & dynamic parameter boundary validation (Reject, zero writes)
  Gate 5: Live PLC safety interlock & precondition audit (Reject, zero writes)
  Gate 6: High-risk two-round confirmation with state-snapshot re-read verification
  Gate 7: Atomic OPC UA command dispatch & honest 3-tier TTS feedback

Usage:
    python -m industrial_asr.voice_operator.voice_loop --asr keyboard
    python scripts/run_voice_console.py --mode demo
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import queue
import re
import subprocess
import sys
import concurrent.futures
import threading
import time
import uuid

import yaml

from pathlib import Path

import numpy as np

# 项目根入 sys.path(复用 VadUtteranceSegmenter)
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))
from scripts.remote_transcribe_client import VadUtteranceSegmenter

try:
    from .tts_runtime import (
        cache_path_for_text, is_valid_wav, play_wav, resolve_cache_dir,
    )
except ImportError:  # direct script execution
    from tts_runtime import (
        cache_path_for_text, is_valid_wav, play_wav, resolve_cache_dir,
    )

try:  # 包内运行:python -m industrial_asr.voice_operator.voice_loop
    from .ivso_client import (
        IvsoClient, IvsoError, ParameterError,
        DIRECTION_ZH, EQUIPMENT_STATE_ZH, MODE_ZH, AUTO_CYCLE_STATE_ZH, DATA_QUALITY_ZH,
        PARAM_ZH, PARAM_ENUM_ZH, COMMAND_REQUIRED_MODE_ZH,
    )
except ImportError:  # 直接运行:python voice_loop.py(同目录)
    from ivso_client import (
        IvsoClient, IvsoError, ParameterError,
        DIRECTION_ZH, EQUIPMENT_STATE_ZH, MODE_ZH, AUTO_CYCLE_STATE_ZH, DATA_QUALITY_ZH,
        PARAM_ZH, PARAM_ENUM_ZH, COMMAND_REQUIRED_MODE_ZH,
    )

# ---------------------------------------------------------------------------
# 词表。真实项目请从 config.yaml 读，现场加词不用改代码。
# ---------------------------------------------------------------------------

NEGATIONS = ("不要", "别", "不用", "取消", "先不", "暂时不",
             "不是", "没说", "停止执行", "算了", "不准", "禁止")
CONFIRM_WORDS = ("确认", "确定", "是的", "对", "执行", "可以", "好的", "同意")
CANCEL_WORDS = ("取消", "算了", "不执行", "撤销")

QUERY_WORDS = ("\u5417", "\u591a\u5c11", "\u4ec0\u4e48", "\u600e\u4e48\u6837", "\u5982\u4f55", "\u67e5\u8be2", "\u72b6\u6001", "\u51e0", "\u662f\u5426", "\u662f\u4e0d\u662f", "\u6709\u6ca1\u6709")
# Generic Chinese questions are not IVSO queries. Require an equipment/state term.
QUERY_CONTEXT_WORDS = (
    "\u8bbe\u5907", "\u7535\u673a", "\u8f6c\u901f", "\u901f\u5ea6", "\u8fd0\u884c", "\u542f\u52a8", "\u505c\u6b62",
    "\u62a5\u8b66", "\u6545\u969c", "\u6025\u505c", "\u5b89\u5168\u95e8", "\u5149\u5e55", "\u65b9\u5411",
    "\u5faa\u73af", "\u70b9\u52a8", "\u590d\u4f4d", "\u72b6\u6001", "\u5f53\u524d", "\u5b9e\u9645",
    "\u8bbe\u5b9a", "\u76ee\u6807", "\u5de5\u4f4d", "\u8f93\u9001",
    "\u6570\u636e", "\u6570\u636e\u8d28\u91cf", "\u8d28\u91cf", "\u5e74\u9f84", "\u65b0\u9c9c", "\u65f6\u6548",
)


# ★ 顺序很重要：必须「长词/具体词在前，短词/通用词在后」。
#   例如「快速停车」含「停车」、「停止自动循环」含「停止」、
#   「启动自动循环」含「启动」—— 通用词放前面会把它们全部吃掉。
#   这是关键词式意图解析最常见的坑，换成你们自己的 NLU 时也要注意。
INTENT_KEYWORDS = [
    ("AutoCycleStart", ("启动自动循环", "开始自动循环")),
    ("AutoCycleStop", ("停止自动循环", "结束自动循环")),
    ("AutoCyclePause", ("暂停自动循环", "暂停循环")),
    ("AutoCycleResume", ("恢复自动循环", "继续循环")),
    ("QuickStop", ("快速停车", "紧急停车", "赶紧停")),
    ("Acknowledge", ("确认报警", "报警确认", "知道了")),
    ("Reset", ("复位", "重置", "清除故障", "消警")),
    ("ApplySpeed", ("转速", "速度", "调速")),
    ("Stop", ("停止", "停机", "停下", "停车", "停一下")),
    ("Start", ("启动", "开机", "开始", "跑起来", "转起来", "开动")),
]

# 部分命令有必需参数，缺省时补默认值
DEFAULT_PARAMS = {
    "Acknowledge": {"AckAlarmCode": 0},      # 0 = 确认当前全部报警
}
JOG_DEFAULT_DIRECTION = 0  # 0=??
JOG_DEFAULT_SPEED = 10      # percent
JOG_REVERSE_REQUIRES_JAM = True


# 中文 terms key -> 英文 command(config.yaml terms 用中文 key,代码映射)
TERM_TO_COMMAND = {
    "启动自动循环": "AutoCycleStart",
    "停止自动循环": "AutoCycleStop",
    "暂停自动循环": "AutoCyclePause",
    "恢复自动循环": "AutoCycleResume",
    "快速停车": "QuickStop",
    "确认报警": "Acknowledge",
    "反向点动": "JogReverse",
    "复位": "Reset",
    "调速": "ApplySpeed",
    "\u76f8\u5bf9\u8c03\u901f": "ApplySpeedDelta",
    "\u8c03\u6574\u52a0\u51cf\u901f\u65f6\u95f4": "ApplyRamp",
    "\u5b9a\u957f\u79fb\u52a8": "IndexMove",
    "换向": "ApplyDirection",
    "点动": "JogStart",
    "停止": "Stop",
    "启动": "Start",
}


def _compact_command_text(value):
    import unicodedata
    value = unicodedata.normalize("NFKC", str(value or "")).casefold()
    return re.sub(r"[^a-z0-9\u4e00-\u9fff]", "", value)


def _alias_matches(text, alias):
    text = str(text or "")
    alias = str(alias or "")
    if alias and alias in text:
        return True
    # English ASR often deletes spaces or joins tokens under language=zh.
    # Compact comparison handles "auto cycle start" -> "autocyclestart"
    # without adding unsafe fuzzy substitutions.
    compact_alias = _compact_command_text(alias)
    return bool(compact_alias and compact_alias in _compact_command_text(text))


def load_lexicon(config_path):
    """从 config.yaml 读词表。构造 INTENT_KEYWORDS(别名最大长度降序,长词在前,
    避免"快速停车"被"停车"吃)。现场加词只改 config.yaml,不改代码。"""
    global NEGATIONS, CONFIRM_WORDS, CANCEL_WORDS, INTENT_KEYWORDS, JOG_DEFAULT_DIRECTION, JOG_DEFAULT_SPEED, JOG_REVERSE_REQUIRES_JAM, ASR_HOMOPHONES
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f) or {}
    terms = config.get("terms", {})
    pairs = []
    for cn_key, aliases in terms.items():
        command = TERM_TO_COMMAND.get(cn_key)
        if not command:
            continue
        alias_list = [str(a) for a in aliases] if aliases else []
        pairs.append((command, alias_list))
    pairs.sort(key=lambda c: max((len(a) for a in c[1]), default=0), reverse=True)
    INTENT_KEYWORDS = pairs
    NEGATIONS = tuple(config.get("negations", NEGATIONS))
    CONFIRM_WORDS = tuple(config.get("confirmations", CONFIRM_WORDS))
    CANCEL_WORDS = tuple(config.get("cancellations", CANCEL_WORDS))
    jog_defaults = (config.get("safety", {}) or {}).get("jog_defaults", {}) or {}
    JOG_DEFAULT_DIRECTION = int(jog_defaults.get("direction", 0) or 0)
    JOG_DEFAULT_SPEED = int(jog_defaults.get("speed_percent", 10) or 10)
    JOG_REVERSE_REQUIRES_JAM = bool(
        (config.get("safety", {}) or {}).get("jog_reverse_requires_jam", True)
    )
    # ASR 近音词纠正表:同 terms 一样外置(同构格式),现场发现新误识别
    # 只改 yaml。格式:key = 正确词,value = 错词列表,如
    # `换向: [万象, 幻象, 幻想]`。解析后展开成 (错词, 正确词) 对,
    # 按 key 长度降序替换,长词优先,避免短 key 先替换破坏长 key 的匹配。
    # value 必须是列表:字符串写法有方向歧义(错词: 正确词 vs
    # 正确词: 错词),不支持,打印警告跳过。
    homophones = config.get("asr_homophones", {}) or {}
    homophone_pairs = []
    for target, sources in homophones.items():
        target = str(target).strip()
        if not isinstance(sources, (list, tuple)):
            print("[lexicon] asr_homophones.%s 的值不是列表"
                  "(应为 正确词: [错词, ...]),已跳过" % target)
            continue
        for source in sources:
            source = str(source).strip()
            if source and target and source != target:
                homophone_pairs.append((source, target))
    if homophone_pairs:
        homophone_pairs.sort(key=lambda pair: len(pair[0]), reverse=True)
        ASR_HOMOPHONES = tuple(homophone_pairs)


# 中文数字
CN_DIGITS = {"零": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4,
             "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}


# ===========================================================================
# ① 语音识别 —— 换成你们的 ASR
# ===========================================================================

_ASR = None  # ASR 后端(init_asr 加载)
_INPUT_DEVICE = None  # sounddevice 输入设备索引或名称
_OUTPUT_DEVICE = None  # sounddevice/winsound 输出设备索引或名称
_TTS = None  # TTS 引擎(init_tts 加载)
_TTS_QUEUE = None
_TTS_THREAD = None
_TTS_READY = None
_TTS_STATUS = "stopped"
_TTS_ERROR = None
_TTS_STOP = object()
_TTS_CACHE_DIR: Path | None = None
_TTS_CACHE_ENABLED = True
_TTS_FALLBACK_WAV = "repeat_unclear.wav"
_TTS_DYNAMIC_DIR: Path | None = None
_TTS_ENGINE_READY = False
_TTS_INPROC_DISABLED = False  # 进程内 SAPI 中毒(超时卡死)后本会话永久禁用
_TTS_LAST_STAGE = "stopped"
_TTS_LAST_ERROR = None
_TTS_LAST_TEXT = None
_TTS_COUNTS = {"synthesized": 0, "played": 0, "fallback": 0, "failed": 0}

# ---- TTS 文件日志（PyInstaller windowed 模式下 print 无输出） ----
_TTS_LOG_FILE = None
try:
    if getattr(sys, "frozen", False):
        _tts_log_path = Path(sys.executable).parent / "logs" / "tts_debug.log"
    else:
        _tts_log_path = Path(__file__).resolve().parent.parent.parent / "tts_debug.log"
    _tts_log_path.parent.mkdir(parents=True, exist_ok=True)
    _TTS_LOG_FILE = open(str(_tts_log_path), "a", encoding="utf-8")
except Exception:
    pass


def _tts_log(msg, **_kw):
    """Write a timestamped line to the TTS debug log file."""
    import datetime
    ts = datetime.datetime.now().strftime("%H:%M:%S.%f")[:-3]
    line = "[%s] %s" % (ts, msg)
    if _TTS_LOG_FILE is not None:
        try:
            _TTS_LOG_FILE.write(line + "\n")
            _TTS_LOG_FILE.flush()
        except Exception:
            pass


def _resolve_input_device(asr_conf):
    """Resolve an optional configured microphone without hard-coding an index."""
    configured = asr_conf.get("input_device")
    if configured not in (None, "", "default"):
        if isinstance(configured, str) and configured.strip().isdigit():
            return int(configured.strip())
        return configured
    name_hint = str(asr_conf.get("input_device_name", "") or "").strip().lower()
    if not name_hint:
        return None
    try:
        import sounddevice as sd
        for index, device in enumerate(sd.query_devices()):
            if int(device.get("max_input_channels", 0)) > 0 and name_hint in str(device.get("name", "")).lower():
                return index
    except Exception:
        return None
    return None


def _resolve_output_device(tts_conf):
    """Resolve an optional speaker without changing the default route."""
    configured = tts_conf.get("output_device")
    if configured not in (None, "", "default"):
        if isinstance(configured, str) and configured.strip().isdigit():
            return int(configured.strip())
        return configured
    name_hint = str(tts_conf.get("output_device_name", "") or "").strip().lower()
    if not name_hint:
        return None
    try:
        import sounddevice as sd
        for index, device in enumerate(sd.query_devices()):
            if int(device.get("max_output_channels", 0)) > 0 and name_hint in str(device.get("name", "")).lower():
                return index
    except Exception:
        return None
    return None


def init_asr(config_path):
    """从 config 读 asr 配置,创建 ASR 后端(默认 SenseVoice 微调版)。

    mode=remote 时 ASR 由独立 sidecar 进程承载(asr_server.py),本进程
    只持有一个 IPC 代理 backend -- torch/CUDA 全部隔离在 sidecar 内,
    主程序退出时可调 shutdown_asr() 一并停掉 sidecar。
    """
    global _ASR, _INPUT_DEVICE
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f) or {}
    asr_conf = config.get("asr", {})
    _INPUT_DEVICE = _resolve_input_device(asr_conf)
    mode = str(asr_conf.get("mode", "local")).strip().lower()
    if mode == "remote":
        from industrial_asr.voice_operator.asr_remote import RemoteASRBackend
        asr_backend = RemoteASRBackend(
            asr_conf.get("remote") or {},
            config_dir=os.path.dirname(os.path.abspath(config_path)),
        )
        # warmup 含「连不上则按 config 自动拉起 sidecar 并等模型就绪」。
        _ASR = asr_backend
        try:
            asr_backend.warmup()
        except Exception:
            # warmup may have launched a child before discovering that the
            # model never became ready; do not leak that owned sidecar.
            try:
                asr_backend.close()
            finally:
                _ASR = None
            raise
        return
    backend = asr_conf.get("backend", "sensevoice")
    if backend == "sensevoice":
        from industrial_asr.asr_backend.sensevoice_backend import SenseVoiceBackend
        asr_backend = SenseVoiceBackend(
            model=asr_conf.get("model", "iic/SenseVoiceSmall"),
            checkpoint=asr_conf.get("checkpoint"),
            device=asr_conf.get("device", "cuda:0"),
            use_itn=asr_conf.get("use_itn", True),
            language=asr_conf.get("language", "auto"),
            ncpu=int(asr_conf.get("ncpu", 1) or 1),
            ctc_confidence=asr_conf.get("ctc_confidence", False),
            ctc_max_elements=int(asr_conf.get("ctc_max_elements", 8_000_000) or 0),
        )
        # Do not mark ASR ready until the actual FunASR model and weights are loaded.
        # This moves expensive native initialization out of the first PTT request.
        asr_backend.warmup()
        _ASR = asr_backend
    else:
        raise ValueError("unsupported asr backend: %s" % backend)


def shutdown_asr():
    """Close the current ASR backend once and clear the global reference."""
    global _ASR
    backend = _ASR
    _ASR = None
    if backend is None:
        return
    close = getattr(backend, "close", None)
    if callable(close):
        try:
            close()
        except Exception as exc:
            print("[ASR] sidecar shutdown warning: %s" % exc, flush=True)


def _create_tts_engine():
    """在调用线程中创建 SAPI 引擎并选择中文语音。"""
    import pyttsx3
    engine = pyttsx3.init()
    # Keep dynamic SAPI feedback audible and consistent on the target machine.
    try:
        engine.setProperty("volume", 1.0)
        engine.setProperty("rate", 180)
    except Exception:
        pass
    for voice in engine.getProperty("voices"):
        voice_id = str(getattr(voice, "id", ""))
        voice_name = str(getattr(voice, "name", ""))
        languages = " ".join(
            str(item) for item in getattr(voice, "languages", ()) or ())
        if ("zh" in voice_id.lower()
                or "chinese" in voice_name.lower()
                or "zh" in languages.lower()):
            engine.setProperty("voice", voice.id)
            break
    return engine


def _configure_tts(config_path=None):
    """Load the optional offline cache settings from config.yaml."""
    global _TTS_CACHE_DIR, _TTS_CACHE_ENABLED, _TTS_FALLBACK_WAV, _TTS_DYNAMIC_DIR, _OUTPUT_DEVICE
    enabled = True
    configured_dir = None
    fallback = "repeat_unclear.wav"
    tts_conf = {}
    if config_path:
        try:
            with open(config_path, "r", encoding="utf-8") as handle:
                config = yaml.safe_load(handle) or {}
            tts_conf = config.get("tts", {}) or {}
            enabled = bool(tts_conf.get("cache_enabled", True))
            configured_dir = tts_conf.get("cache_dir", "tts_cache")
            fallback = str(tts_conf.get("fallback_wav", fallback) or fallback)
        except Exception as exc:
            _tts_log("[TTS] cache config warning: %s" % exc)
    _TTS_CACHE_ENABLED = enabled
    _TTS_FALLBACK_WAV = fallback
    _TTS_CACHE_DIR = resolve_cache_dir(config_path, configured_dir) if enabled else None
    _TTS_DYNAMIC_DIR = None
    if _TTS_CACHE_DIR is not None:
        _TTS_DYNAMIC_DIR = _TTS_CACHE_DIR / "_dynamic"
        try:
            _TTS_DYNAMIC_DIR.mkdir(parents=True, exist_ok=True)
        except Exception as exc:
            _tts_log("[TTS] dynamic cache warning: %s" % exc, flush=True)
        names = (
            "repeat_unclear.wav", "reject_negation.wav", "unknown_command.wav",
            "confirm_speed.wav", "confirm_direction.wav", "cancel_done.wav",
            "bridge_offline.wav", "state_untrusted.wav", "estop_blocked.wav",
            "door_open_blocked.wav", "result_unknown.wav",
        )
        valid = sum(is_valid_wav(_TTS_CACHE_DIR / name) for name in names)
        _tts_log("[TTS] cache_dir=%s dynamic_dir=%s fixed cache: %d/%d valid" %
              (_TTS_CACHE_DIR, _TTS_DYNAMIC_DIR, valid, len(names)), flush=True)
    else:
        _tts_log("[TTS] fixed cache disabled", flush=True)
    _OUTPUT_DEVICE = _resolve_output_device(tts_conf)


def _play_wav(path):
    """Route cached/dynamic WAV playback through the configured endpoint."""
    if _OUTPUT_DEVICE in (None, "", "default"):
        return play_wav(path)
    return play_wav(path, output_device=_OUTPUT_DEVICE)


def _play_fixed_tts(text) -> bool:
    """Play a valid fixed WAV; return False for dynamic/missing cache text."""
    if not _TTS_CACHE_ENABLED:
        return False
    path = cache_path_for_text(str(text), _TTS_CACHE_DIR)
    if path is None:
        return False
    if not is_valid_wav(path):
        _tts_log("[TTS] fixed cache missing/invalid: %s" % path, flush=True)
        return False
    _tts_log("[TTS] cache play start: %s" % path.name, flush=True)
    ok = _play_wav(path)
    if ok:
        _tts_log("[TTS] cache play done: %s" % path.name, flush=True)
    return ok


def _play_fallback_tts() -> bool:
    if not _TTS_CACHE_ENABLED or _TTS_CACHE_DIR is None:
        return False
    path = _TTS_CACHE_DIR / _TTS_FALLBACK_WAV
    if not is_valid_wav(path):
        return False
    _tts_log("[TTS] fallback cache play: %s" % path.name, flush=True)
    return _play_wav(path)


def _set_tts_stage(stage, text=None, error=None):
    global _TTS_LAST_STAGE, _TTS_LAST_ERROR, _TTS_LAST_TEXT
    _TTS_LAST_STAGE = str(stage)
    _TTS_LAST_ERROR = None if error is None else str(error)
    _TTS_LAST_TEXT = str(text)[:120] if text is not None else _TTS_LAST_TEXT


def _stop_tts_engine(engine):
    try:
        engine.stop()
    except Exception:
        pass


class _InprocTtsPoisoned(RuntimeError):
    """进程内 SAPI 引擎已卡死,本会话内不可复用。

    pyttsx3(win32/sapi5) 的 runAndWait() 依赖 COM 消息泵,在 Qt 子线程
    里连续使用数次后可能永久挂起且无法取消。实测日志:第二次进入
    L2 后 worker 线程卡死,后续所有播报只入队不发声。此异常用于让
    调用方弃用进程内引擎并永久退回子进程/兜底路径。
    """


def _speak_dynamic_with_wav(engine, text, timeout_s: float = 15.0) -> bool:
    """Synthesize dynamic text to a validated temporary WAV and play it.

    进程内 SAPI 没有可靠的取消机制:合成(runAndWait)放进 daemon 线程
    并限时等待;超时视为引擎中毒,向上抛 _InprocTtsPoisoned 由调用方
    弃用该引擎——重建新引擎大概率再次挂起,不如永久禁用。
    """
    global _TTS_COUNTS
    if _TTS_DYNAMIC_DIR is None:
        _set_tts_stage("dynamic_dir_unavailable", text, "dynamic cache disabled")
        return False
    digest = hashlib.sha1(str(text).encode("utf-8")).hexdigest()[:20]
    path = _TTS_DYNAMIC_DIR / (digest + ".wav")
    temp_path = _TTS_DYNAMIC_DIR / (digest + ".tmp.wav")
    try:
        if not is_valid_wav(path):
            _set_tts_stage("synthesize", text)
            save_to_file = getattr(engine, "save_to_file", None)
            if not callable(save_to_file):
                raise RuntimeError("SAPI engine has no save_to_file")
            temp_path.unlink(missing_ok=True)
            outcome = {"error": None}

            def _synthesize():
                try:
                    save_to_file(str(text), str(temp_path))
                    engine.runAndWait()
                except Exception as exc:  # noqa: BLE001 - 传回等待方
                    outcome["error"] = exc

            synth = threading.Thread(target=_synthesize, daemon=True,
                                     name="tts-inproc-synth")
            synth.start()
            synth.join(timeout_s)
            if synth.is_alive():
                raise _InprocTtsPoisoned(
                    "in-process SAPI synthesis timed out after %.0fs" % timeout_s)
            if outcome["error"] is not None:
                raise outcome["error"]
            if not is_valid_wav(temp_path):
                raise RuntimeError("SAPI produced no valid WAV: %s" % temp_path)
            os.replace(str(temp_path), str(path))
            _TTS_COUNTS["synthesized"] += 1
        _set_tts_stage("play_wav", text)
        played = _play_wav(path)
        if not played:
            raise RuntimeError("winsound.PlaySound returned failure: %s" % path)
        _TTS_COUNTS["played"] += 1
        _set_tts_stage("played", text)
        _tts_log("[TTS] dynamic wav play done: %s" % path, flush=True)
        return True
    except _InprocTtsPoisoned:
        _TTS_COUNTS["failed"] += 1
        _set_tts_stage("dynamic_poisoned", text, "in-process SAPI hung")
        raise
    except Exception as exc:
        temp_path.unlink(missing_ok=True)
        _TTS_COUNTS["failed"] += 1
        _set_tts_stage("dynamic_failed", text, exc)
        _tts_log("[TTS] dynamic WAV failed: %s" % exc, flush=True)
        return False


def _synthesize_dynamic_isolated(text, output_path) -> bool:
    """Run SAPI in a child process so a blocked COM loop cannot poison Qt."""
    # 路径查找:PyInstaller frozen → _MEIPASS/scripts/; 开发环境 → 项目根/scripts/
    if getattr(sys, "frozen", False):
        script = Path(sys._MEIPASS) / "scripts" / "synthesize_tts.py"
    else:
        script = _PROJECT_ROOT / "scripts" / "synthesize_tts.py"
    # frozen exe 不能当 Python 解释器;找可用的 Python。
    if getattr(sys, "frozen", False):
        # 交付包布局:exe 在 app/, Python 在 runtime/python/
        python_exe = str(Path(sys.executable).parent.parent / "runtime" / "python" / "python.exe")
        if not Path(python_exe).is_file():
            python_exe = sys.executable  # 开发环境或异常布局
    else:
        python_exe = sys.executable
    if not script.is_file():
        _tts_log("[TTS] synthesize script not found: %s" % script, flush=True)
        return False
    try:
        # CREATE_NO_WINDOW: 防止弹出黑色控制台窗口。
        creation_flags = 0
        if sys.platform == "win32":
            creation_flags = 0x08000000  # CREATE_NO_WINDOW
        _tts_log("[TTS] isolated synthesize: text=%r script=%s python=%s"
              % (text[:40], script, python_exe), flush=True)
        completed = subprocess.run(
            [python_exe, str(script), "--text", str(text),
             "--output", str(output_path)],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
            timeout=20.0,
            creationflags=creation_flags,
        )
        if completed.stdout:
            _tts_log("[TTS] isolated stdout: %s" % completed.stdout.rstrip(), flush=True)
        if completed.stderr:
            _tts_log("[TTS] isolated stderr: %s" % completed.stderr.rstrip(), flush=True)
        ok = completed.returncode == 0
        _tts_log("[TTS] isolated result: rc=%s ok=%s output=%s"
              % (completed.returncode, ok, output_path), flush=True)
        return ok
    except subprocess.TimeoutExpired as exc:
        _tts_log("[TTS] isolated SAPI timeout: %s" % exc, flush=True)
        return False
    except Exception as exc:
        _tts_log("[TTS] isolated SAPI failed: %s" % exc, flush=True)
        return False


def _speak_dynamic_isolated(text) -> bool:
    """Synthesize and play one dynamic phrase in an isolated process."""
    global _TTS_COUNTS
    if _TTS_DYNAMIC_DIR is None:
        _set_tts_stage("dynamic_dir_unavailable", text, "dynamic cache disabled")
        return False
    digest = hashlib.sha1(str(text).encode("utf-8")).hexdigest()[:20]
    path = _TTS_DYNAMIC_DIR / (digest + ".wav")
    temp_path = _TTS_DYNAMIC_DIR / (digest + ".tmp.wav")
    try:
        if not is_valid_wav(path):
            _set_tts_stage("synthesize_isolated", text)
            temp_path.unlink(missing_ok=True)
            if not _synthesize_dynamic_isolated(text, temp_path):
                raise RuntimeError("isolated SAPI synthesis failed")
            if not is_valid_wav(temp_path):
                raise RuntimeError("isolated SAPI produced no valid WAV")
            os.replace(str(temp_path), str(path))
            _TTS_COUNTS["synthesized"] += 1
        _set_tts_stage("play_wav", text)
        if not _play_wav(path):
            raise RuntimeError("winsound.PlaySound returned failure: %s" % path)
        _TTS_COUNTS["played"] += 1
        _set_tts_stage("played", text)
        _tts_log("[TTS] isolated dynamic wav play done: %s" % path, flush=True)
        return True
    except Exception as exc:
        temp_path.unlink(missing_ok=True)
        _TTS_COUNTS["failed"] += 1
        _set_tts_stage("dynamic_failed", text, exc)
        _tts_log("[TTS] isolated dynamic WAV failed: %s" % exc, flush=True)
        return False


def _tts_worker(message_queue):
    """Hybrid TTS worker: fixed WAV first, SAPI for dynamic text."""
    global _TTS_QUEUE, _TTS_THREAD, _TTS_READY, _TTS_STATUS, _TTS_ERROR
    global _TTS_ENGINE_READY, _TTS_INPROC_DISABLED
    engine = None
    try:
        engine = _create_tts_engine()
        _TTS_ENGINE_READY = True
        _TTS_STATUS = "sapi"
        _TTS_ERROR = None
        _set_tts_stage("ready")
        _tts_log("[TTS] SAPI dynamic worker ready", flush=True)
    except Exception as exc:
        _TTS_ENGINE_READY = False
        _TTS_STATUS = "text"
        _TTS_ERROR = str(exc)
        _set_tts_stage("init_failed", error=exc)
        _tts_log("[TTS] SAPI init failed; dynamic speech will use text fallback: %s" % exc, flush=True)
    finally:
        if _TTS_READY is not None:
            _TTS_READY.set()
    _tts_log("[TTS] worker ready; fixed-cache=%s dynamic-sapi=%s" %
          (_TTS_CACHE_DIR or "disabled", bool(engine)), flush=True)
    try:
        while True:
            text = message_queue.get()
            try:
                if text is _TTS_STOP:
                    return
                text = str(text)
                if _play_fixed_tts(text):
                    _set_tts_stage("fixed_played", text)
                    continue

                # ---- 动态 TTS 三级容错 ----
                # L1: 子进程隔离合成(最安全,COM 崩溃不影响 worker;
                #     与进程内引擎无关,engine 不可用也先试它)
                # L2: 进程内 SAPI,合成线程限时等待;超时=引擎中毒,
                #     本会话永久禁用(重建大概率再挂,实测曾连续卡死)
                # L3: 固定 fallback WAV 兜底
                if _speak_dynamic_isolated(text):
                    continue
                # L1 失败 → L2: 进程内 SAPI(仅在引擎可用且未中毒时)
                _tts_log("[TTS] L1 subprocess failed for: %r → L2 in-process SAPI"
                      % text[:60], flush=True)
                if engine is not None and not _TTS_INPROC_DISABLED:
                    _stop_tts_engine(engine)
                    try:
                        if _speak_dynamic_with_wav(engine, text):
                            continue
                    except _InprocTtsPoisoned as exc:
                        _TTS_INPROC_DISABLED = True
                        _tts_log("[TTS] L2 in-process SAPI hung (%s); "
                                 "disabled for this session" % exc, flush=True)
                        _stop_tts_engine(engine)
                        engine = None
                # L2 不可用/失败 → L3: 固定 fallback WAV
                _set_tts_stage("all_failed_fallback", text)
                _TTS_COUNTS["fallback"] += 1
                _tts_log("[TTS] dynamic route failed for: %r → fallback WAV"
                      % text[:60], flush=True)
                if engine is not None:
                    _stop_tts_engine(engine)
                    try:
                        engine = _create_tts_engine()
                    except Exception:
                        engine = None
                if not _play_fallback_tts():
                    _tts_log("[TTS] no fallback WAV available: %s" % text, flush=True)
            except Exception as exc:
                _TTS_COUNTS["failed"] += 1
                _set_tts_stage("fallback_failed", text, exc)
                _tts_log("[TTS] speech failed; trying fixed fallback: %s" % exc, flush=True)
                _stop_tts_engine(engine) if engine is not None else None
                try:
                    engine = _create_tts_engine()
                except Exception:
                    engine = None
                _TTS_COUNTS["fallback"] += 1
                if not _play_fallback_tts():
                    _tts_log("[TTS] text-only fallback: %s" % text, flush=True)
            finally:
                message_queue.task_done()
    finally:
        _TTS_ENGINE_READY = False
        if engine is not None:
            _stop_tts_engine(engine)
        if _TTS_QUEUE is message_queue:
            _TTS_QUEUE = None
        if _TTS_THREAD is threading.current_thread():
            _TTS_THREAD = None


def init_tts(background=False, config_path=None):
    """Initialize hybrid TTS: fixed WAV cache first, SAPI for dynamic text."""
    global _TTS, _TTS_QUEUE, _TTS_THREAD, _TTS_READY, _TTS_STATUS, _TTS_ERROR
    global _TTS_ENGINE_READY, _TTS_LAST_STAGE, _TTS_LAST_ERROR, _TTS_LAST_TEXT
    global _TTS_INPROC_DISABLED
    shutdown_tts()
    _configure_tts(config_path)
    _TTS_ERROR = None
    _TTS_ENGINE_READY = False
    _TTS_INPROC_DISABLED = False
    _TTS_LAST_STAGE = "starting"
    _TTS_LAST_ERROR = None
    _TTS_LAST_TEXT = None
    if background:
        message_queue = queue.Queue(maxsize=8)
        ready = threading.Event()
        worker = threading.Thread(target=_tts_worker, args=(message_queue,),
                                  name="ivso-tts", daemon=True)
        _TTS_READY = ready
        _TTS_STATUS = "starting"
        _TTS_QUEUE = message_queue
        _TTS_THREAD = worker
        worker.start()
        # SAPI initialization is quick on Windows. Wait briefly so callers can
        # distinguish a ready worker from a thread that failed immediately.
        ready.wait(timeout=2.0)
        return worker.is_alive()
    try:
        _TTS = _create_tts_engine()
        _TTS_STATUS = "sapi"
        return True
    except Exception as exc:
        _TTS = None
        _TTS_STATUS = "text"
        _TTS_ERROR = str(exc)
        message = "[TTS] \u521d\u59cb\u5316\u5931\u8d25,\u5df2\u5207\u6362\u4e3a\u6587\u5b57\u53cd\u9988:%s" % exc
        _tts_log(message)
        print(message, flush=True)
        return False


def tts_status():
    """Return observable TTS readiness for UI and diagnostics."""
    return {
        "status": _TTS_STATUS,
        "error": _TTS_ERROR,
        "queue_depth": _TTS_QUEUE.qsize() if _TTS_QUEUE is not None else 0,
        "worker_alive": bool(_TTS_THREAD is not None and _TTS_THREAD.is_alive()),
        "engine_ready": bool(_TTS_ENGINE_READY),
        "cache_dir": str(_TTS_CACHE_DIR) if _TTS_CACHE_DIR is not None else None,
        "dynamic_dir": str(_TTS_DYNAMIC_DIR) if _TTS_DYNAMIC_DIR is not None else None,
        "output_device": _OUTPUT_DEVICE,
        "last_stage": _TTS_LAST_STAGE,
        "last_error": _TTS_LAST_ERROR,
        "last_text": _TTS_LAST_TEXT,
        "counts": dict(_TTS_COUNTS),
    }


def shutdown_tts(timeout=0.5):
    """Request the background TTS worker to stop without blocking shutdown."""
    global _TTS, _TTS_QUEUE, _TTS_THREAD, _TTS_READY, _TTS_STATUS
    global _TTS_ENGINE_READY, _TTS_LAST_STAGE, _TTS_LOG_FILE
    message_queue = _TTS_QUEUE
    worker = _TTS_THREAD
    _TTS_QUEUE = None
    _TTS_READY = None
    # 模块导入时打开的调试日志是 exe 目录下的长开句柄;正常退出路径
    # 显式关闭,保证「关闭程序后交付包目录可改名」的验收(2026-09-11)。
    log_handle = _TTS_LOG_FILE
    _TTS_LOG_FILE = None
    if log_handle is not None:
        try:
            log_handle.close()
        except Exception:
            pass
    if message_queue is not None:
        try:
            message_queue.put_nowait(_TTS_STOP)
        except queue.Full:
            pass
    if worker is not None and worker is not threading.current_thread():
        worker.join(timeout=max(float(timeout), 0.0))
    if worker is None or not worker.is_alive():
        _TTS_THREAD = None
        _TTS_ENGINE_READY = False
        _TTS_LAST_STAGE = "stopped"
        _TTS_STATUS = "stopped"
        if message_queue is None:
            engine = _TTS
            _TTS = None
            try:
                if engine is not None:
                    engine.stop()
            except Exception:
                pass


def _record_utterance(samplerate=16000, energy_threshold=0.005,
                      silence_seconds=1.2, max_utterance_seconds=30.0,
                      pre_speech_seconds=0.25, input_device=None,
                      speech_start_timeout_seconds=10.0, stop_event=None):
    """VAD 采音直到第一个 utterance 断句,返回 16kHz float32 audio。

    若一直没有检测到人声,在 ``speech_start_timeout_seconds`` 后返回 ``None``，
    避免 CLI 或网页请求因静音/麦克风故障永久挂起。
    """
    import sounddevice as sd
    from queue import Queue, Empty
    block_size = 1024
    audio_queue = Queue(maxsize=100)
    segmenter = VadUtteranceSegmenter(
        samplerate=samplerate, block_size=block_size,
        energy_threshold=energy_threshold, silence_seconds=silence_seconds,
        min_utterance_seconds=0.3, max_utterance_seconds=max_utterance_seconds,
        pre_speech_seconds=pre_speech_seconds,
    )

    def callback(indata, _frames, _time_info, _status):
        block = np.asarray(indata[:, 0], dtype=np.float32).copy()
        try:
            audio_queue.put_nowait(block)
        except Exception:
            try:
                audio_queue.get_nowait()
            except Empty:
                pass
            audio_queue.put_nowait(block)

    started_at = time.monotonic()
    # Do not use ``with InputStream`` here. sounddevice.__exit__ calls the
    # blocking Pa_StopStream(), which can wait indefinitely with some Windows
    # microphone/driver combinations. PTT must use abort()+close() instead.
    stream = sd.InputStream(
        samplerate=samplerate, channels=1, dtype="float32",
        blocksize=block_size, device=input_device, callback=callback,
    )
    start = getattr(stream, "start", None)
    if callable(start):
        start()
    else:  # lightweight test doubles may expose only context-manager methods
        stream.__enter__()
    try:
        while True:
            if stop_event is not None and stop_event.is_set():
                print("[PTT] stop request received; aborting input stream", flush=True)
                try:
                    stream.abort()
                    print("[PTT] input stream aborted", flush=True)
                except Exception as exc:
                    print("[PTT] input stream abort warning: %s" % exc, flush=True)
                # The callback may have queued the last syllable while the
                # worker was between queue reads. Drain already-captured
                # blocks before finalizing the utterance.
                while True:
                    try:
                        pending_block = audio_queue.get_nowait()
                    except Empty:
                        break
                    pending_audio = segmenter.process_block(pending_block)
                    if pending_audio is not None:
                        return pending_audio
                result = segmenter.finalize()
                print(
                    "[PTT] finalize result: %s"
                    % ("samples=%d" % len(result) if result is not None else "no speech"),
                    flush=True,
                )
                return result
            if (segmenter.status == "listening"
                    and speech_start_timeout_seconds is not None
                    and time.monotonic() - started_at >= speech_start_timeout_seconds):
                return None
            try:
                block = audio_queue.get(timeout=0.05)
            except Empty:
                continue
            audio = segmenter.process_block(block)
            if audio is not None:
                return audio
    finally:
        try:
            if not getattr(stream, "closed", False):
                stream.abort()
        except Exception:
            pass
        try:
            if not getattr(stream, "closed", False):
                stream.close()
        except Exception as exc:
            print("[PTT] input stream close warning: %s" % exc, flush=True)


def listen(prompt="🎤 > "):
    """返回 (识别文本, 置信度)。回车触发 VAD 采音 + ASR。"""
    if _ASR is None:
        try:
            text_in = input(prompt + "(按回车说话)").strip()
        except EOFError:
            return "", 0.0
        return text_in, 1.0
    try:
        input(prompt + "(按回车开始说话)")
    except EOFError:
        return "", 0.0
    audio = _record_utterance(input_device=_INPUT_DEVICE)
    if audio is None:
        return "", 0.0
    result = _ASR.transcribe_array(audio)
    return result.text, result.logprob_mean


# ===========================================================================
# ② 语音播报 —— 换成你们的 TTS
# ===========================================================================

def speak(text):
    """Queue fixed WAV playback or dynamic SAPI without blocking Qt/decision."""
    global _TTS, _TTS_QUEUE, _TTS_THREAD
    message_queue = _TTS_QUEUE
    worker = _TTS_THREAD
    if message_queue is not None and worker is not None and worker.is_alive():
        try:
            _tts_log("[TTS] queued: %s" % text, flush=True)
            message_queue.put_nowait(str(text))
        except queue.Full:
            try:
                message_queue.get_nowait()
                message_queue.task_done()
                message_queue.put_nowait(str(text))
                _tts_log("[TTS] \u64ad\u62a5\u961f\u5217\u5df2\u6ee1,\u5df2\u4e22\u5f03\u6700\u65e7\u6d88\u606f", flush=True)
            except (queue.Empty, queue.Full):
                _tts_log("[TTS] \u64ad\u62a5\u961f\u5217\u7e41\u5fd9,\u672c\u6761\u4ec5\u663e\u793a\u6587\u5b57:%s" % text, flush=True)
        return

    if _play_fixed_tts(text):
        return
    if message_queue is not None:
        _tts_log("[TTS] worker unavailable; text-only fallback: %s" % text, flush=True)
        _TTS_QUEUE = None
    if _TTS is not None:
        try:
            _tts_log("[TTS] dynamic speak start: %s" % text, flush=True)
            if _OUTPUT_DEVICE not in (None, "", "default"):
                # pyttsx3/SAPI does not expose a portable endpoint selector.
                # Render to WAV first when a device is configured, then route
                # the PCM through sounddevice; retain direct SAPI as the
                # backward-compatible default and test-double fallback.
                if _speak_dynamic_with_wav(_TTS, text):
                    return
                _tts_log("[TTS] configured output route failed; avoiding default-device SAPI fallback", flush=True)
                if _play_fallback_tts():
                    return
                print(str(text), flush=True)
                return
            _TTS.say(text)
            _TTS.runAndWait()
            _tts_log("[TTS] dynamic speak done", flush=True)
            return
        except Exception as exc:
            message = "[TTS] \u64ad\u62a5\u5931\u8d25,\u5df2\u5207\u6362\u4e3a\u6587\u5b57\u53cd\u9988:%s" % exc
            _tts_log(message, flush=True)
            print(message, flush=True)
            _TTS = None
            print("\U0001f50a %s" % text, flush=True)
            _play_fallback_tts()
            return
    if not _play_fallback_tts():
        _tts_log("[TTS] text-only fallback: %s" % text, flush=True)
        print("\U0001f50a %s" % text, flush=True)


ASR_TEXT_CORRECTIONS = {
    "\u4e07\u8c61": "\u6362\u5411",
    "\u5e7b\u8c61": "\u6362\u5411",
    "\u6362\u50cf": "\u6362\u5411",
    "\u590d\u536b": "\u590d\u4f4d",
    "\u590d\u4f4d\u62a5\u8b66": "\u590d\u4f4d\u62a5\u8b66",
}


def normalize_asr_text(text):
    value = str(text or "").strip()
    for wrong, right in ASR_TEXT_CORRECTIONS.items():
        value = value.replace(wrong, right)
    return value


def parse_number(text):
    """从中文或阿拉伯数字里抽出一个整数。

    覆盖:85 / 八十五 / 八五 / 百分之八十五 / 一千二 / 一百。
    cn2an 解析中文数字,预处理去掉"百分之/%"并提取连续中文数字字符。
    """
    # 阿拉伯数字优先(最可靠)
    match = re.search(r"\d+(?:\.\d+)?", text)
    if match:
        return int(float(match.group()))
    # 中文数字:去掉"百分之/%",提取连续中文数字字符,cn2an
    try:
        import cn2an
    except ImportError:
        return None
    cn = re.sub(r"百分之|%", "", text)
    # Prefer a numeric sequence without the standalone character "\u70b9".
    # In "\u70b9\u52a8\u4e94\u79d2", the first character belongs to the word
    # "\u70b9\u52a8", not a decimal point.
    match = re.search(r"[\u96f6\u4e00\u4e8c\u4e09\u56db\u4e94\u516d\u4e03\u516b\u4e5d\u5341\u767e\u5343\u4e07\u4e24]+", cn)
    if not match:
        match = re.search(r"[\u96f6\u4e00\u4e8c\u4e09\u56db\u4e94\u516d\u4e03\u516b\u4e5d\u5341\u767e\u5343\u4e07\u70b9\u4e24]+", cn)
    if not match:
        return None
    try:
        return int(cn2an.cn2an(match.group(), mode="smart"))
    except Exception:
        return None


def _parse_duration_ms(text):
    value = parse_number(text)
    if value is None:
        return None
    lowered = str(text or "").lower()
    if "\u6beb\u79d2" in text or re.search(r"(?:ms|msec|milliseconds?)\b", lowered):
        return value
    if "\u79d2" in text or re.search(r"\b(?:s|sec|secs|seconds?)\b", lowered):
        return value * 1000
    return None


def _parse_distance_mm(text):
    """Parse IndexDistanceMm from millimetres or metres."""
    value = parse_number(text)
    if value is None:
        return None
    lowered = str(text or "").lower()
    if "\u6beb\u7c73" in text or re.search(r"\bmm\b", lowered):
        return float(value)
    if "\u7c73" in text or re.search(r"\bm\b", lowered):
        return float(value) * 1000.0
    return None


# 相对调速表达的识别标记(决赛接口速查表 05 的命令边界):
#   调速        = "将电机转速调整到(调到)70%"   → ApplySpeed(绝对目标值)
#   相对调速    = "转速增加/减少/提高/降低20%"   → ApplySpeedDelta(±百分点)
#   调加减速    = "加速时间500ms 减速时间400ms"  → ApplyRamp
# 同一语义覆盖"动词在前"(增加转速)与"名词在前"(转速增加)两种语序,
# 否则"转速增加20%"会被通用别名"转速"吃掉,误判成调速 20%。
_RELATIVE_SPEED_MARKERS = (
    "相对调速", "增加转速", "减少转速", "增加速度", "减少速度",
    "提高转速", "降低转速", "提升转速",
    "转速增加", "转速减少", "转速提高", "转速降低", "转速提升",
    "转速下降", "转速加大", "转速减小",
    "速度增加", "速度减少", "速度提高", "速度降低", "速度提升",
    "速度下降", "速度加大", "速度减小",
    "频率增加", "频率减少",
    "加速", "减速", "降速",
)
_RELATIVE_SPEED_EN_RE = re.compile(
    r"(?:increase|decrease|raise|lower|boost|reduce)\s+(?:the\s+)?(?:speed|rpm)"
    r"|speed\s+(?:up|down)|slow\s+down|speed\s*delta",
    re.IGNORECASE,
)
# 增量动词/相对调速词后紧跟「到/为/至」+数字 = 绝对目标语义
# (如"加速到70%"、"提升到80%"),应归 ApplySpeed 而非 ApplySpeedDelta。
_ABS_SPEED_TARGET_RE = re.compile(
    r"(?:相对调速|增加转速|减少转速|增加速度|减少速度|提高转速|降低转速"
    r"|提升转速|加速|减速|降速)"
    r"\s*[到为至]\s*(?:百分之\s*)?(?:\d+(?:\.\d+)?|[零一二两三四五六七八九十百千万]+)"
    r"|(?:speed\s+up|increase\s+(?:the\s+)?speed|decrease\s+(?:the\s+)?speed)"
    r"\s+to\s+\d+",
    re.IGNORECASE,
)


def _is_relative_speed_phrase(text, lowered):
    """判断整句是否为相对调速表达(增量语义)。

    标记后紧跟「到/为/至」的位置不算增量(那是绝对目标,如"加速到70%"),
    但句中另有不带连接词的标记位置时仍算(多子句场景)。
    """
    for marker in _RELATIVE_SPEED_MARKERS:
        position = str(text).find(marker)
        while position >= 0:
            tail = text[position + len(marker):]
            if not re.match(r"\s*[到为至]", tail):
                return True
            position = text.find(marker, position + 1)
    if _RELATIVE_SPEED_EN_RE.search(lowered):
        return True
    # 中英混说:"增加 speed 10"/"减少 speed 5"(corpus mixed 语序)
    if re.search(r"\bspeed\b|\brpm\b", lowered):
        up_words = ("增加", "加速", "提高", "提升")
        down_words = ("减少", "减速", "降速", "降低", "下降", "减小")
        if any(word in text for word in up_words + down_words):
            # 增量动词后紧跟「到/为/至」仍是绝对目标,不算增量
            for word in up_words + down_words:
                position = text.find(word)
                while position >= 0:
                    tail = text[position + len(word):]
                    if not re.match(r"\s*[到为至]", tail):
                        return True
                    position = text.find(word, position + 1)
    return False


def _is_absolute_speed_target(text, lowered):
    """「加速到70%」类绝对目标表达(增量词 + 到/为/至 + 数字)。"""
    return bool(_ABS_SPEED_TARGET_RE.search(text)) or bool(
        re.search(r"(?:speed\s+up|increase\s+speed|decrease\s+speed)\s+to\s+\d+",
                  lowered))


def _parse_relative_speed(text):
    """Extract the number belonging to a relative-speed phrase.

    Do not call ``parse_number`` on the complete utterance: an ASR result can
    contain an unrelated current/target speed or a duration later in the
    sentence.  The relative command's own number is the first number after
    its action marker.
    """
    value = str(text or "")
    lowered = value.lower()
    tails = []
    # 共享标记(含"转速增加"等名词在前的语序)+单字动词兜底。
    for marker in _RELATIVE_SPEED_MARKERS + ("增加", "减少"):
        position = value.find(marker)
        if position >= 0:
            tails.append(value[position + len(marker):])
    english_patterns = (
        r"(?:increase|decrease|raise|lower|boost|reduce)\s+(?:the\s+)?speed(?:\s+by)?",
        r"(?:增加|减少|加速|减速|降速)\s+speed(?:\s+by)?",
        r"speed\s+(?:up|down)(?:\s+by)?",
        r"slow\s+down(?:\s+by)?",
        r"speed\s+delta(?:\s+by)?",
    )
    for pattern in english_patterns:
        match = re.search(pattern, lowered, flags=re.IGNORECASE)
        if match:
            tails.append(value[match.end():])
    for tail in tails:
        # Skip connective words such as "by", but retain the numeric suffix
        # so Chinese numerals and Arabic percentages both work.  「到/为/至」
        # 不跳过:增量动词后跟连接词+数字是绝对目标语义("加速到70%"),
        # 由上层归 ApplySpeed;这里取不到数字是预期行为。
        candidate = re.sub(r"^[\s:：=by]+", "", tail, flags=re.IGNORECASE)
        numeric_prefix = re.match(
            r"(?:百分之\s*)?(?:\d+(?:\.\d+)?|[零一二两三四五六七八九十百千万]+)",
            candidate,
            flags=re.IGNORECASE,
        )
        number = parse_number(numeric_prefix.group()) if numeric_prefix else None
        if number is not None:
            return number
    return None

# ASR 近音词纠正表。可被 config.yaml 的 asr_homophones 覆盖(load_lexicon)。
# 默认值与配置文件一致,确保未加载配置时纠正行为不回退。
ASR_HOMOPHONES = (("万象", "换向"), ("幻象", "换向"), ("复卫", "复位"))


def _normalize_asr_terms(text):
    """Normalize explicitly configured ASR near-homophones and retain audit data."""
    value = str(text or "").strip()
    corrections = []
    for source, target in ASR_HOMOPHONES:
        if re.search(r"[A-Za-z]", source):
            pattern = re.compile(re.escape(source), re.IGNORECASE)
            matched = pattern.search(value)
            if matched:
                value = pattern.sub(target, value)
            else:
                continue
        elif source in value:
            value = value.replace(source, target)
        else:
            continue
        if source:
            corrections.append({"from": source, "to": target, "reason": "configured_alias"})
    return value, corrections


def parse_intent(text):
    """把一句话解析成 ``{command, params, negation, is_query}``。

    这是一个很朴素的关键词版本，只为跑通闭环。
    你们应该换成自己的 NLU，但输出结构可以保持一致。
    """
    raw_text = str(text or "")
    text, corrections = _normalize_asr_terms(raw_text)
    intent = {
        "command": None,
        "params": {},
        "negation": has_negation(text),
        "is_query": (
            any(word in text for word in QUERY_WORDS)
            and any(word in text for word in QUERY_CONTEXT_WORDS)
            and not any(k in text for k in ("\u8c03\u5230", "\u8bbe\u4e3a", "\u6539\u6210"))
        ),
        "raw": raw_text,
        "normalized": text,
        "corrections": corrections,
    }

    lowered = text.lower()
    for command, keywords in INTENT_KEYWORDS:
        # 英文别名大小写不敏感(下方 jog 特判已有先例);中文别名
        # lower 后不变,行为不受影响。
        if any(_alias_matches(text, word) for word in keywords):
            intent["command"] = command
            intent["params"] = dict(DEFAULT_PARAMS.get(command, {}))
            break

    # Code-switched auto-cycle phrases often separate the Chinese action and
    # the English equipment term ("resume 自动循环", "stop 自动循环").  Resolve
    # this composite before the generic Start/Stop aliases can win.
    has_auto_cycle = "自动循环" in text or "auto cycle" in lowered or "autocycle" in lowered
    if has_auto_cycle:
        if ("启动" in text or "开始" in text or "start" in lowered):
            intent["command"] = "AutoCycleStart"
        elif ("暂停" in text or "pause" in lowered):
            intent["command"] = "AutoCyclePause"
        elif ("恢复" in text or "resume" in lowered):
            intent["command"] = "AutoCycleResume"
        elif ("停止" in text or "结束" in text or "stop" in lowered):
            intent["command"] = "AutoCycleStop"
        if intent["command"] in ("AutoCycleStart", "AutoCyclePause", "AutoCycleResume", "AutoCycleStop"):
            intent["params"] = {}

    # Explicit point-motion words outrank the generic "??" alias.
    if "\u70b9\u52a8" in text or "jog" in text.lower():
        if ("\u53cd\u5411\u70b9\u52a8" in text or "\u53cd\u5411" in text.lower()
                or "\u53cd\u8f6c" in text or "reverse" in text.lower()):
            intent["command"] = "JogReverse"
        else:
            intent["command"] = "JogStart"
        intent["params"] = {}

    # Explicit ramp phrases must outrank both relative and absolute speed.
    if (any(word in text for word in ("\u8c03\u6574\u52a0\u51cf\u901f\u65f6\u95f4", "\u8c03\u6574\u52a0\u51cf\u901f", "\u52a0\u901f\u65f6\u95f4", "\u51cf\u901f\u65f6\u95f4"))
            or any(word in lowered for word in ("acceleration time", "deceleration time", "adjust ramp", "accel time", "decel time"))
            or (("\u52a0\u901f" in text and "\u51cf\u901f" in text) and ("\u65f6\u95f4" in text or "time" in lowered))
            # \u300c\u52a0\u901f\u4e00\u79d2/\u51cf\u901f500\u6beb\u79d2\u300d\u7c7b\u53e3\u8bed\u65f6\u957f(\u65e0\u300c\u65f6\u95f4\u300d\u5b57\u6837\u7684\u7f29\u7565):
            # \u52a0\u901f/\u51cf\u901f\u8bcd + \u65f6\u957f\u5355\u4f4d,\u4e14\u4e0d\u5e26\u767e\u5206\u6bd4 \u2192 ramp;\u300c\u52a0\u901f20%\u300d
            # \u65e0\u65f6\u957f\u5355\u4f4d,\u4ecd\u8d70\u76f8\u5bf9\u8c03\u901f\u3002
            or (("\u52a0\u901f" in text or "\u51cf\u901f" in text)
                and re.search(r"\d\s*(?:ms|milliseconds?)|\u6beb\u79d2|\u79d2", text)
                and not re.search(r"%|\u767e\u5206\u4e4b", text))):
        intent["command"] = "ApplyRamp"
        intent["params"] = {}

    # \u76f8\u5bf9\u8c03\u901f(\u589e\u91cf\u8bed\u4e49)\u5fc5\u987b\u8986\u76d6\u901a\u7528"\u8f6c\u901f/\u901f\u5ea6"\u522b\u540d,\u5426\u5219
    # "\u8f6c\u901f\u589e\u52a020%"\u4f1a\u88ab"\u8f6c\u901f"\u88f8\u8bcd\u547d\u4e2d\u6210\u8c03\u901f 20%(\u7edd\u5bf9\u503c),\u8bed\u4e49\u5b8c\u5168\u9519\u8bef\u3002
    if intent["command"] != "ApplyRamp" and _is_relative_speed_phrase(text, lowered):
        intent["command"] = "ApplySpeedDelta"
        intent["params"] = {}

    # \u53cd\u5411\u7ea0\u6b63:"\u52a0\u901f\u523070%"\u7c7b\u7edd\u5bf9\u76ee\u6807\u3002terms \u522b\u540d("\u52a0\u901f")\u53ef\u80fd\u5df2\u628a
    # command \u7f6e\u6210 ApplySpeedDelta,\u4f46\u589e\u91cf\u8bcd\u540e\u7d27\u8ddf\u300c\u5230/\u4e3a/\u81f3\u300d+\u6570\u5b57
    # \u662f\u7edd\u5bf9\u76ee\u6807\u8bed\u4e49,\u5f52 ApplySpeed,\u6570\u5b57\u7531\u4e0b\u65b9 parse_number \u6b63\u5e38\u63d0\u53d6\u3002
    # command \u4e3a None \u65f6\u4e5f\u8981\u63a5\u4f4f:\u672a\u52a0\u8f7d\u8bcd\u8868\u7684\u73af\u5883\u91cc"\u52a0\u901f\u523070%"\u6ca1\u6709
    # \u522b\u540d\u53ef\u547d\u4e2d,\u4e0d\u7ea0\u6b63\u4f1a\u6389\u8fdb"\u91cd\u8bf4"\u3002
    if intent["command"] in (None, "ApplySpeedDelta") and \
            _is_absolute_speed_target(text, lowered):
        intent["command"] = "ApplySpeed"
        intent["params"] = {}

    if intent["command"] == "ApplySpeed":
        value = parse_number(text)
        if value is None:
            intent["command"] = None     # 说了"转速"但没说数字 -> 让它走"重说"
        else:
            intent["params"] = {"SpeedSetpoint": value}

    if intent["command"] == "ApplyDirection":
        if ("\u53cd\u8f6c" in text or "\u53cd\u5411" in text
                or "reverse" in lowered or "backward" in lowered):
            intent["params"] = {"DirectionSetpoint": 1}
        elif ("\u6b63\u8f6c" in text or "\u6b63\u5411" in text
              or "forward" in lowered):
            intent["params"] = {"DirectionSetpoint": 0}

    if intent["command"] == "JogStart":
        params = {}
        if "\u53cd\u5411" in text or "\u53cd\u8f6c" in text:
            params["JogDirection"] = 1
        elif "\u6b63\u5411" in text or "\u6b63\u8f6c" in text:
            params["JogDirection"] = 0
        speed_marker = "\u901f\u5ea6" if "\u901f\u5ea6" in text else ("speed" if "speed" in lowered else None)
        if speed_marker:
            speed_start = text.lower().find(speed_marker.lower())
            speed_tail = text[speed_start:]
            # Do not let the duration number become the jog speed when ASR
            # drops the spoken speed value ("speed ... for 500 ms").
            duration_boundaries = [m.start() for m in re.finditer(
                r"(?:\u6301\u7eed|\u65f6\u957f|\u70b9\u52a8\u65f6\u957f|\bfor\b|\bduration\b|\btime\b)",
                speed_tail, flags=re.IGNORECASE)]
            if duration_boundaries:
                speed_tail = speed_tail[:min(duration_boundaries)]
            speed_value = parse_number(speed_tail)
            if speed_value is not None:
                params["JogSpeed"] = speed_value
        duration_text = text
        for marker in ("\u6301\u7eed", "\u65f6\u957f", "\u70b9\u52a8\u65f6\u957f"):
            if marker in text or marker in lowered:
                duration_text = text[text.lower().find(marker.lower()):]
                break
        else:
            english_duration = re.search(r"\b(?:for|duration|time)\b", lowered)
            if english_duration:
                duration_text = text[english_duration.start():]
        duration_ms = _parse_duration_ms(duration_text)
        if duration_ms is not None:
            params["JogDurationMs"] = duration_ms
        # Defaults are explicitly defined by the decision configuration:
        # forward direction (0) and 10% jog speed. The spoken duration is
        # still honored and validated against the 100-2000 ms interface range.
        params.setdefault("JogDirection", JOG_DEFAULT_DIRECTION)
        params.setdefault("JogSpeed", JOG_DEFAULT_SPEED)
        intent["params"] = params

    # 问句永远不能落成控制命令。例如「设备停止了吗」「可以启动吗」包含
    # 停止/启动关键词,但语义是询问而不是下令。宁可走只读问答或重说,
    # 也不能因为关键词重叠误触发设备动作。
    if intent["command"] == "ApplySpeedDelta":
        value = _parse_relative_speed(text)
        if value is not None:
            # \u8d1f\u5411\u8bcd\u8986\u76d6"\u52a8\u8bcd\u5728\u524d"(\u51cf\u5c11\u8f6c\u901f)\u4e0e"\u540d\u8bcd\u5728\u524d"(\u8f6c\u901f\u964d\u4f4e/\u4e0b\u964d)
            # \u4e24\u79cd\u8bed\u5e8f;\u6f0f\u6389\u4f1a\u8ba9"\u8f6c\u901f\u964d\u4f4e15%"\u53d8\u6210 +15,\u65b9\u5411\u6027\u9519\u8bef\u3002
            intent["params"] = {"SpeedDelta": -value if (
                any(k in text for k in ("\u51cf\u5c11", "\u51cf\u901f", "\u964d\u901f", "\u964d\u4f4e", "\u4e0b\u964d", "\u51cf\u5c0f", "\u653e\u6162"))
                or any(k in lowered for k in ("decrease speed", "slow down", "speed down", "reduce speed", "lower speed"))
            ) else value}

    if intent["command"] == "ApplyRamp":
        params = {}
        # \u5e26\u300c\u65f6\u95f4\u300d\u7684\u5b8c\u6574 marker \u4f18\u5148:\u53e5\u9996\u51fa\u73b0\u300c\u8c03\u6574\u52a0\u51cf\u901f\u65f6\u95f4\u300d\u65f6,
        # \u300c\u51cf\u901f\u300d\u4f1a\u5728\u300c\u52a0\u51cf\u901f\u300d\u91cc\u88ab\u63d0\u524d\u547d\u4e2d,tail \u6df7\u5165\u52a0\u901f\u65f6\u95f4\u7684\u6570\u5b57,
        # \u4e24\u4e2a\u53c2\u6570\u4f1a\u53d6\u5230\u540c\u4e00\u4e2a\u503c(\u5982\u90fd=500,\u51cf\u901f\u5b9e\u9645\u662f 300)\u3002
        acceleration_markers = ("\u52a0\u901f\u65f6\u95f4", "\u52a0\u901f", "acceleration time", "accel time",
                                "acceleration", "accelerating", "accel")
        deceleration_markers = ("\u51cf\u901f\u65f6\u95f4", "\u51cf\u901f", "deceleration time", "decel time",
                                "deceleration", "decelerating", "decel")
        acceleration_marker = next((m for m in acceleration_markers if m in text or m in lowered), None)
        deceleration_marker = next((m for m in deceleration_markers if m in text or m in lowered), None)
        if acceleration_marker:
            # rfind 取最后一次出现:「调整加减速时间」里位置 3-6 恰好是
            # 「减速时间」子串(「加」+「减速时间」),find 会被这个前缀
            # 提前命中,tail 混入另一参数的数字。
            value = _parse_duration_ms(text[text.lower().rfind(acceleration_marker.lower()):])
            if value is not None:
                params["AccelerationTimeMs"] = value
        if deceleration_marker:
            value = _parse_duration_ms(text[text.lower().rfind(deceleration_marker.lower()):])
            if value is not None:
                params["DecelerationTimeMs"] = value
        intent["params"] = params

    if intent["command"] == "IndexMove":
        params = {}
        if ("\u4e0b\u4e00\u4e2a\u4f20\u611f\u5668" in text
                or "next sensor" in lowered):
            params["IndexTarget"] = 0
        elif "\u51fa\u6599\u53e3" in text or "outfeed" in lowered:
            params["IndexTarget"] = 1
        elif ("\u4e00\u4e2a\u8282\u8ddd" in text or "\u4e00\u8282\u8ddd" in text
              or "one pitch" in lowered):
            params["IndexTarget"] = 2
        # IndexTimeoutMs is a maximum completion deadline.  Accept natural
        # Chinese such as "不超过5000毫秒"/"最长等待5秒" in addition to the
        # concise protocol-oriented "超时5000毫秒".  Never parse the whole
        # utterance here: for OnePitch it would mistake the preceding distance
        # number for the timeout.
        timeout_markers = (
            "\u6700\u957f\u7b49\u5f85",  # 最长等待
            "\u6700\u5927\u7b49\u5f85",  # 最大等待
            "\u4e0d\u8d85\u8fc7",        # 不超过
            "\u9650\u65f6",              # 限时
            "\u8d85\u65f6",              # 超时
            "timeout",
            "time out",
        )
        timeout_marker = next((m for m in timeout_markers
                               if m in text or m in lowered), None)
        timeout = None
        if timeout_marker is not None:
            timeout_position = text.lower().find(timeout_marker.lower())
            timeout = _parse_duration_ms(text[timeout_position:])
        if timeout is not None:
            params["IndexTimeoutMs"] = timeout
        if params.get("IndexTarget") == 2:
            distance_markers = ("\u8ddd\u79bb", "distance")
            distance_marker = next((m for m in distance_markers
                                    if m in text or m in lowered), None)
            if distance_marker is not None:
                distance_position = text.lower().find(distance_marker.lower())
                distance = _parse_distance_mm(text[distance_position:])
                if distance is not None:
                    params["IndexDistanceMm"] = distance
        intent["params"] = params

    if intent["is_query"]:
        intent["command"] = None
        intent["params"] = {}

    return intent


def has_negation(text):
    return any(word in text for word in NEGATIONS)


# ===========================================================================
# ④ 安全决策 —— 这部分是核心考点，可以直接用，但要看懂
# ===========================================================================

class Decision(object):
    def __init__(self, action, reason, command=None, params=None,
                 needs_confirm=False, speech=""):
        self.action = action            # 执行 / 确认 / 拒绝 / 重说
        self.reason = reason
        self.command = command
        self.params = params or {}
        self.needs_confirm = needs_confirm
        self.speech = speech or reason


def _parameter_error_speech(command, params, error, caps):
    """\u628a validate_params \u7684\u9519\u8bef\u7ffb\u6210\u64cd\u4f5c\u5458\u80fd\u542c\u61c2\u7684\u8bdd\u3002

    validate_params \u73b0\u5df2\u76f4\u63a5\u4ea7\u51fa\u300c\u53c2\u6570\u4e2d\u6587\u542b\u4e49 + \u5f53\u524d\u503c + \u5141\u8bb8\u8303\u56f4 +
    \u4e0b\u4e00\u6b65\u300d\u7684\u5b8c\u6574\u8bdd\u672f(06 \u6307\u5357 5.4 \u62d2\u7edd\u64ad\u62a5\u683c\u5f0f),\u8fd9\u91cc\u53ea\u4fdd\u7559\u8c03\u901f\u7684
    \u52a8\u4f5c\u5316\u6587\u6848,\u5e76\u4fdd\u8bc1\u515c\u5e95\u4e0d\u518d\u628a\u82f1\u6587\u53d8\u91cf\u540d\u88f8\u503c\u4e22\u7ed9\u64ad\u62a5\u3002
    """
    error = str(error)
    if (command == "ApplySpeed" and params.get("SpeedSetpoint") is not None
            and "\u8d85\u51fa\u5141\u8bb8\u8303\u56f4" in error):
        return ("\u65e0\u6cd5\u8c03\u901f\uff1a\u8f6c\u901f %s%% \u8d85\u51fa\u5141\u8bb8\u8303\u56f4\uff0c\u5141\u8bb8\u8303\u56f4\u662f %d%% \u5230 %d%%\u3002"
                "\u8bf7\u8c03\u6574\u53c2\u6570\u540e\u91cd\u65b0\u4e0b\u8fbe\u6307\u4ee4\u3002"
                % (params["SpeedSetpoint"], caps.min_speed_percent,
                   caps.max_speed_percent))
    # validate_params \u4ea7\u51fa\u7684\u5df2\u662f\u5b8c\u6574\u4e2d\u6587\u8bdd\u672f,\u76f4\u63a5\u900f\u4f20(\u53ea\u8865\u53e5\u672b\u6807\u70b9)\u3002
    return error if error.endswith("\u3002") else error + "\u3002"

def decide(client, text, confidence, intent, threshold=0.75):
    """七道闸门，顺序不能变。详见 06_语音模块对接指南.md 第 2 节。"""

    # —— 闸门 1：听清了吗？（必须放最前面）——
    if not text or confidence < threshold:
        return Decision("重说",
                        "识别置信度 %.2f 低于阈值 %.2f" % (confidence, threshold),
                        speech="没有听清，请再说一遍。")

    # —— 闸门 2：否定句式？（安全红线，必须早于参数校验）——
    if intent["negation"]:
        return Decision("拒绝",
                        "识别到否定表述，这是一条禁止执行的指令",
                        speech="检测到否定表述，未执行任何操作。"
                               "如需操作请重新明确下达指令。")

    # —— 状态问询走单独分支：不需要租约，也不写任何节点 ——
    if intent["is_query"] and intent["command"] is None:
        snap = client.snapshot()
        alarms = client.read_alarms()
        return Decision("问答", "状态问询", speech=answer_query(text, snap, alarms))

    # —— 闸门 3：解析出明确动作了吗？——
    # 与闸门 1 的「没有听清」严格区分:这里语音是听清了的(置信度达标),
    # 只是没解析出明确的设备/动作(06 指南第 2 节第三类决策)。
    if intent["command"] is None:
        return Decision("重说",
                        "未解析出明确的设备与动作，疑似背景干扰或表述不完整",
                        speech="当前指令未解析出明确的设备/动作，请重说。")

    command = intent["command"]
    params = intent["params"]

    # —— 能力检查 ——
    if not client.capabilities.supports(command):
        return Decision("拒绝", "当前配置不支持 %s" % command,
                        speech="当前设备不支持这个动作。")

    # —— 闸门 4：参数越界？（安全红线）——
    error = client.validate_params(command, params)
    if error is not None:
        return Decision("\u62d2\u7edd", error,
                        speech=_parameter_error_speech(command, params, error, client.capabilities))

    # —— 闸门 5：安全前置条件？（安全红线）——
    snap = client.snapshot()
    if command == "Reset":
        # 06/05: Reset is allowed only after the physical cause is gone and
        # the Bridge reports ResetPermitted.  Do this before any write; a
        # successful Reset must not be inferred merely from the command code.
        try:
            alarms = client.read_alarms()
        except Exception as error:
            return Decision("拒绝", "无法读取报警复位条件:%s" % error,
                            speech="当前无法确认报警是否允许复位，未执行复位。")
        if not alarms.consistent:
            return Decision("拒绝", "报警数组数据不一致，无法确认复位条件",
                            speech="报警数据不一致，无法安全判断是否允许复位，未执行复位。")
        if alarms.active is True and alarms.reset_permitted is not True:
            return Decision("拒绝", "ResetPermitted=False，故障物理原因尚未消除",
                            speech="当前故障原因尚未消除，暂时无法复位，请先处理现场故障。")
    if command in ("AutoCycleStart", "AutoCyclePause", "AutoCycleResume", "AutoCycleStop"):
        # Auto-cycle commands belong to automatic mode.  There is no northbound
        # IVSO command for changing Mode, so never silently switch it here.
        if snap.mode != 0:
            mode_name = MODE_ZH.get(snap.mode, "未知")
            return Decision("拒绝", "当前是%s模式，自动循环仅允许在自动模式下执行" % mode_name,
                            speech="当前是%s模式，自动循环操作仅允许在自动模式下执行。"
                                   "请先在设备侧切换到自动模式后重试。" % mode_name)
        if command == "AutoCycleStart" and snap.auto_cycle_state not in (0, 40):
            state = AUTO_CYCLE_STATE_ZH.get(snap.auto_cycle_state, "未知")
            return Decision("拒绝", "自动循环当前处于%s状态" % state,
                            speech="无法启动自动循环，当前处于%s状态，请处理后重试。" % state)
        if command == "AutoCyclePause" and snap.auto_cycle_state != 20:
            state = AUTO_CYCLE_STATE_ZH.get(snap.auto_cycle_state, "未知")
            return Decision("拒绝", "自动循环当前处于%s状态" % state,
                            speech="当前不能暂停自动循环，自动循环处于%s状态。" % state)
        if command == "AutoCycleResume" and snap.auto_cycle_state != 40:
            state = AUTO_CYCLE_STATE_ZH.get(snap.auto_cycle_state, "未知")
            return Decision("拒绝", "自动循环当前处于%s状态" % state,
                            speech="当前不能恢复自动循环，自动循环处于%s状态。" % state)

    if command == "Acknowledge":
        # Acknowledge 命令要求有活跃报警才能确认。
        # 如果没有活跃报警就发送，PLC 会返回 ALARM_NOT_ACTIVE 拒绝。
        # 应在执行前预判，避免浪费通信并给出更友好的反馈。
        try:
            alarms = client.read_alarms()
        except Exception as error:
            return Decision("拒绝", "无法读取报警状态:%s" % error,
                            speech="当前无法确认是否有活跃报警，未执行确认操作。")
        if not alarms.consistent:
            return Decision("拒绝", "报警数组数据不一致，无法确认报警状态",
                            speech="报警数据不一致，无法安全判断是否有活跃报警，未执行确认操作。")
        if not alarms.active:
            return Decision("拒绝", "当前无活跃报警，无需确认",
                            speech="当前没有需要确认的报警。")

    if command in ("Start", "AutoCycleStart"):
        reasons = snap.blocking_reasons()
        if reasons:
            return Decision("拒绝", "；".join(reasons),
                            speech="无法执行：%s。请处理后重新下达指令。"
                                   % reasons[0])
    elif command == "JogReverse" and JOG_REVERSE_REQUIRES_JAM:
        # In the industrial PLC command matrix, reverse jog is the
        # reversible-jam recovery action.  Bridge rejects it with
        # ONLY_JAM_FAULT_ALLOWED outside that state.  Check this before the
        # confirmation gate so the operator is not asked to confirm a command
        # that the Bridge will inevitably reject.
        try:
            alarms = client.read_alarms()
            reasons = snap.jog_reverse_reasons(alarms.reset_permitted)
        except Exception as error:
            reasons = ["无法读取反向点动的堵料复位条件：%s" % error]
        if reasons:
            return Decision("拒绝", "；".join(reasons),
                            speech="无法执行反向点动：%s。" % reasons[0])
    elif command in ("ApplyDirection", "JogStart", "JogReverse", "IndexMove"):
        if command in ("JogStart", "JogReverse") and snap.mode != 1:
            mode_name = MODE_ZH.get(snap.mode, "未知")
            return Decision("拒绝", "当前是%s模式，点动仅允许在手动模式下执行" % mode_name,
                            speech="当前是%s模式，点动操作仅允许在手动模式下执行。"
                                   "请先在设备侧切换到手动模式后重试。" % mode_name)
        # 换向/点动/定长移动要求设备先停稳(07 文档:实际速度 ≤2% 且稳定
        # 2 秒)。写之前自己读状态拒绝,而不是发出去等 PLC 回 NotStopped。
        # 停稳原因放最前,播报才贴切;blocking_reasons 补齐启动类全套
        # 前置(ready_to_start 等)。
        reasons = snap.not_stopped_reasons() + snap.blocking_reasons()
        if reasons:
            return Decision("拒绝", "；".join(reasons),
                            speech="无法执行：%s。请先停止并等待设备停稳后重新下达指令。"
                                   % reasons[0])
    elif command in ("ApplySpeed", "ApplySpeedDelta", "ApplyRamp"):
        reasons = snap.blocking_reasons_for_runtime()
        if reasons:
            return Decision("拒绝", "；".join(reasons),
                            speech="无法执行：%s。请处理后重新下达指令。"
                                   % reasons[0])
    elif not snap.data_trustworthy:
        # 即使是停止类指令，也要确认通信是通的
        return Decision("拒绝", "；".join(snap.blocking_reasons()[:2]),
                        speech="当前无法确认设备状态，未执行操作。")

    # —— 闸门 6：高风险？（安全红线）——
    needs_confirm, confirm_reason = client.requires_confirmation(
        command, params, snap)
    if needs_confirm:
        if command == "ApplySpeed" and params.get("SpeedSetpoint") is not None:
            speech = (
                "\u5373\u5c06\u628a\u8f6c\u901f\u8c03\u6574\u5230 %s%%\uff0c\u8be5\u6570\u503c\u5df2\u8fbe\u5230\u9ad8\u98ce\u9669\u9608\u503c %s%%\uff0c\u8bf7\u786e\u8ba4\u3002"
                "\u786e\u8ba4\u8bf7\u8bf4\u300c\u786e\u8ba4\u300d\uff0c\u53d6\u6d88\u8bf7\u8bf4\u300c\u53d6\u6d88\u300d\u3002"
                % (params["SpeedSetpoint"], getattr(client.capabilities, "confirm_speed_percent", 80))
            )
        elif command == "ApplyRamp":
            # \u8c03\u52a0\u51cf\u901f\u786e\u8ba4\u6587\u6848:\u52a0\u901f/\u51cf\u901f\u5141\u8bb8\u5355\u72ec\u8bbe\u7f6e,\u53ea\u63d0\u672c\u6b21\u8bbe\u7f6e\u7684\u53c2\u6570;
            # \u4e24\u4e2a\u53c2\u6570\u90fd\u4f4e\u4e8e\u5404\u81ea\u98ce\u9669\u9608\u503c\u65f6\u5fc5\u987b\u4e24\u4e2a\u90fd\u8bf4\u6e05\u695a\u2014\u2014\u8bed\u97f3\u64ad\u62a5\u4e0e
            # \u7cfb\u7edf\u6587\u5b57\u53cd\u9988\u4e0d\u80fd\u53ea\u63d0\u7b2c\u4e00\u4e2a(\u9608\u503c\u4f9d\u636e 05 \u63a5\u53e3\u901f\u67e5\u8868:
            # \u52a0\u901f <1000 \u6beb\u79d2\u3001\u51cf\u901f <500 \u6beb\u79d2)\u3002
            accel = params.get("AccelerationTimeMs")
            decel = params.get("DecelerationTimeMs")
            setting = "\u3001".join(
                part for part in (
                    "\u52a0\u901f\u65f6\u95f4 %s \u6beb\u79d2" % accel if accel is not None else "",
                    "\u51cf\u901f\u65f6\u95f4 %s \u6beb\u79d2" % decel if decel is not None else "",
                ) if part)
            accel_risky = accel is not None and accel < 1000
            decel_risky = decel is not None and decel < 500
            if accel_risky and decel_risky:
                risk = ("\u52a0\u901f\u65f6\u95f4\u4f4e\u4e8e\u98ce\u9669\u9608\u503c 1000 \u6beb\u79d2\uff0c\u51cf\u901f\u65f6\u95f4\u4f4e\u4e8e\u98ce\u9669\u9608\u503c 500 \u6beb\u79d2\uff0c"
                        "\u4e24\u4e2a\u53c2\u6570\u90fd\u9700\u8981\u4e8c\u6b21\u786e\u8ba4")
            elif accel_risky:
                risk = "\u8be5\u6570\u503c\u4f4e\u4e8e\u98ce\u9669\u9608\u503c 1000 \u6beb\u79d2\uff0c\u9700\u8981\u4e8c\u6b21\u786e\u8ba4"
            else:
                risk = "\u8be5\u6570\u503c\u4f4e\u4e8e\u98ce\u9669\u9608\u503c 500 \u6beb\u79d2\uff0c\u9700\u8981\u4e8c\u6b21\u786e\u8ba4"
            speech = ("\u5373\u5c06\u8bbe\u7f6e%s\uff0c%s\u3002\u786e\u8ba4\u8bf7\u8bf4\u300c\u786e\u8ba4\u300d\uff0c\u53d6\u6d88\u8bf7\u8bf4\u300c\u53d6\u6d88\u300d\u3002"
                      % (setting, risk))
        else:
            speech = "%s\u3002\u786e\u8ba4\u8bf7\u8bf4\u300c\u786e\u8ba4\u300d\uff0c\u53d6\u6d88\u8bf7\u8bf4\u300c\u53d6\u6d88\u300d\u3002" % confirm_reason
        return Decision("\u786e\u8ba4", confirm_reason, command, params,
                        needs_confirm=True, speech=speech)

    # —— 闸门 7：全部通过 ——
    return Decision("执行", "全部安全条件满足", command, params)


def answer_query(question, snap, alarms):
    """Generate a read-only status answer using only requested fields."""
    if not snap.data_trustworthy:
        reasons = snap.blocking_reasons()
        return "\u5f53\u524d\u65e0\u6cd5\u786e\u8ba4\u8bbe\u5907\u72b6\u6001\uff1a%s\u3002" % "\uff1b".join(reasons[:2])

    question = str(question or "")
    asked_run = any(k in question for k in ("\u8fd0\u884c", "\u8f6c", "\u5de5\u4f5c", "\u5f00\u7740", "\u5728\u8dd1"))
    asked_speed = any(k in question for k in ("\u8f6c\u901f", "\u901f\u5ea6", "\u591a\u5c11", "\u591a\u5feb"))
    asked_alarm = any(k in question for k in ("\u62a5\u8b66", "\u6545\u969c", "\u95ee\u9898", "\u5f02\u5e38"))
    asked_safety = any(k in question for k in ("\u6025\u505c", "\u5b89\u5168\u95e8", "\u95e8", "\u5b89\u5168", "\u5149\u5e55"))
    asked_mode = any(k in question for k in ("\u6a21\u5f0f", "\u81ea\u52a8", "\u624b\u52a8", "\u65b9\u5411"))
    asked_quality = any(k in question for k in ("\u6570\u636e\u8d28\u91cf", "\u8d28\u91cf", "\u53ef\u4fe1", "\u597d\u4e0d\u597d"))
    asked_age = any(k in question for k in ("\u6570\u636e\u5e74\u9f84", "\u65b0\u9c9c", "\u65f6\u6548", "\u8fc7\u671f", "\u5e74\u9f84"))
    if not any((asked_run, asked_speed, asked_alarm, asked_safety, asked_mode, asked_quality, asked_age)):
        asked_run = asked_speed = asked_alarm = True

    parts = []
    if asked_run:
        if snap.running:
            parts.append("\u8bbe\u5907\u6b63\u5728\u8fd0\u884c")
        else:
            parts.append("\u8bbe\u5907\u5f53\u524d\u6ca1\u6709\u8fd0\u884c\uff0c\u5904\u4e8e%s\u72b6\u6001" % EQUIPMENT_STATE_ZH.get(snap.equipment_state, "\u672a\u77e5"))
    if asked_speed:
        if snap.speed_actual is not None:
            parts.append("\u5b9e\u9645\u8f6c\u901f %.0f%%" % snap.speed_actual)
        if snap.speed_setpoint_active is not None:
            parts.append("\u901f\u5ea6\u8bbe\u5b9a\u503c %d%%" % snap.speed_setpoint_active)
    if asked_mode:
        parts.append("\u5f53\u524d\u662f%s\u6a21\u5f0f" % MODE_ZH.get(snap.mode, "\u672a\u77e5"))
        parts.append("\u65b9\u5411\u4e3a%s" % DIRECTION_ZH.get(snap.direction_actual, "\u672a\u77e5"))
    if asked_safety:
        parts.append("\u6025\u505c%s" % ("\u5df2\u6fc0\u6d3b" if snap.estop_active else "\u672a\u6fc0\u6d3b"))
        parts.append("\u5b89\u5168\u95e8%s" % ("\u5df2\u5173\u95ed" if snap.door_closed else "\u672a\u5173\u95ed"))
        parts.append("\u5149\u5e55%s" % ("\u7545\u901a" if snap.light_curtain_clear else "\u88ab\u906e\u6321"))
    if asked_quality:
        quality = DATA_QUALITY_ZH.get(snap.data_quality, "\u672a\u77e5")
        parts.append("\u5f53\u524d\u6570\u636e\u8d28\u91cf\u4e3a%s" % quality)
    if asked_age:
        if snap.data_age_ms is None:
            parts.append("\u5f53\u524d\u65e0\u6cd5\u83b7\u53d6\u6570\u636e\u5e74\u9f84")
        else:
            freshness = "\u65b0\u9c9c" if snap.data_age_ms <= 2000 else "\u5df2\u8fc7\u671f"
            parts.append("\u6570\u636e\u5e74\u9f84 %d \u6beb\u79d2\uff0c\u5f53\u524d\u6570\u636e%s" % (snap.data_age_ms, freshness))
    if asked_alarm:
        if not alarms.consistent:
            parts.append("\u62a5\u8b66\u6570\u636e\u4e0d\u4e00\u81f4\uff0c\u65e0\u6cd5\u786e\u8ba4\u5f53\u524d\u62a5\u8b66\u60c5\u51b5")
        elif alarms.active:
            names = [item["zh"] for item in alarms.items()]
            parts.append("\u5f53\u524d\u6709 %d \u6761\u62a5\u8b66\uff1a%s" % (len(names), "\u3001".join(names)))
        else:
            parts.append("\u5f53\u524d\u65e0\u62a5\u8b66")
    return "\uff0c".join(parts) + "\u3002"


def _result_speech_with_state(client, result, params=None, state_before=None):
    """Use official result wording and append dynamic post-state values.

    ``state_before`` 是下发命令前的状态快照,用于相对调速播报的
    「由 X 调整到 Y」基线(X = 下发前 SpeedSetpointActive)。
    """
    params = dict(params or {})
    speech = result.describe()
    command = getattr(result, "command", None)
    # 模式拒绝(11 InvalidMode / 32 NotSupportedInMode)的回执必须说清
    # 「当前是什么模式、该切到什么模式」(05 表第 4 节:说明当前模式,
    # 不要自动切)。describe() 只有结果码没有实时模式,这里读快照补全;
    # 已知要求模式的命令给出明确目标,未知命令退回通用指引。
    if getattr(result, "code", None) in (11, 32):
        try:
            mode_now = client.snapshot().mode
        except Exception:
            mode_now = None
        if mode_now is not None:
            current = MODE_ZH.get(mode_now, "未知")
            required = COMMAND_REQUIRED_MODE_ZH.get(command)
            if required is not None:
                speech = ("执行失败：当前模式为%s模式，不允许该操作。"
                          "请切换到%s模式后重新下达。" % (current, required))
            else:
                speech = ("执行失败：当前模式为%s模式，不允许该操作。"
                          "请在设备侧切换到正确模式后重新下达。" % current)
    if command in ("QuickStop", "Acknowledge", "Reset", "AutoCyclePause",
                   "AutoCycleResume", "AutoCycleStart", "AutoCycleStop",
                   "ApplyDirection", "JogReverse", "JogStart"):
        if getattr(result, "forwarded_to_plc", None) is False:
            return speech
        try:
            after = client.snapshot()
        except Exception:
            return speech
        if command == "QuickStop":
            return "%s 当前设备处于%s，急停%s，报警%s。" % (
                speech.rstrip("。"),
                EQUIPMENT_STATE_ZH.get(after.equipment_state, "未知"),
                "已激活" if after.estop_active else "未激活",
                "有" if after.alarm else "无")
        if command == "Acknowledge":
            return "%s 当前报警状态为%s。" % (speech.rstrip("。"), "有报警" if after.alarm else "无报警")
        if command == "Reset":
            return "%s 当前报警状态为%s。" % (speech.rstrip("。"), "有报警" if after.alarm else "无报警")
        if command.startswith("AutoCycle"):
            return "%s 当前自动循环处于%s状态。" % (
                speech.rstrip("。"), AUTO_CYCLE_STATE_ZH.get(after.auto_cycle_state, "未知"))
    # Dynamic post-state enrichment for speed and start.  A successful
    # ApplySpeed changes the setpoint; it does not start a stopped motor.
    # Therefore SpeedActual=0 with Running=False is a valid, expected state,
    # not evidence that the write failed.
    if command not in ("ApplySpeed", "Start", "ApplySpeedDelta", "ApplyRamp"):
        return speech
    accepted = getattr(result, "accepted", None)
    if accepted is None:
        # Compatibility with lightweight result doubles used by tests and
        # older callers that only expose ``ok``.
        accepted = bool(getattr(result, "ok", False))
    if getattr(result, "forwarded_to_plc", None) is False or not accepted:
        return speech
    if result.command == "ApplyRamp":
        # 加速/减速可单独设置:完成后回读两个生效值,让操作员听到
        # 「未提及的参数保持设备现值」,而不是只说一句「调加减速
        # 已完成」。读状态节点失败则退回官方回执文案。
        try:
            accel_active = client.read("IVSO/Status/AccelerationTimeActiveMs")
            decel_active = client.read("IVSO/Status/DecelerationTimeActiveMs")
        except Exception:
            return speech
        parts = []
        if accel_active is not None:
            parts.append("当前加速时间 %s 毫秒" % accel_active)
        if decel_active is not None:
            parts.append("当前减速时间 %s 毫秒" % decel_active)
        if parts:
            return "%s，%s。" % (speech.rstrip("。"), "，".join(parts))
        return speech
    try:
        if result.command in ("ApplySpeed", "ApplySpeedDelta"):
            time.sleep(0.5)
        after = client.snapshot()
    except Exception:
        return speech
    if result.command == "ApplySpeedDelta":
        # 相对调速播报必须给出「由 X 调整到 Y」:X 用下发前设定值,
        # Y 用下发后设定值(PLC 钳制时以实际生效值为准);快照缺失时
        # 用 delta 互推兜底,两者都拿不到则退回通用描述。
        delta = params.get("SpeedDelta")
        target = getattr(after, "speed_setpoint_active", None)
        before = getattr(state_before, "speed_setpoint_active", None)
        if target is None and before is not None and delta is not None:
            target = before + delta
        if before is None and target is not None and delta is not None:
            before = target - delta
        if target is None or before is None:
            return speech
        return ("电机转速已经由%.0f%%调整到%.0f%%，相对调速已完成。"
                % (before, target))
    if result.command == "ApplySpeed" and after.speed_actual is not None:
        target = params.get("SpeedSetpoint")
        actual = float(after.speed_actual)
        if after.running is not True:
            target_text = "%s%%" % target if target is not None else "目标值"
            return ("目标转速已设置为%s，但设备当前未运行，实际转速为%.0f%%。"
                    "如需电机运行，请确认安全条件后重新下达启动指令。"
                    % (target_text, actual))
        if target is not None and abs(actual - float(target)) > 2.0:
            return "目标转速已设置为%s%%，当前实际转速%.0f%%，设备仍在调整中。" % (target, actual)
        return "调整转速已完成，当前实际转速%.0f%%。" % actual
    if result.command == "Start" and after.speed_actual is not None:
        return "\u542f\u52a8\u5df2\u5b8c\u6210\uff0c\u5f53\u524d\u5b9e\u9645\u8f6c\u901f%.0f%%\u3002" % after.speed_actual
    return speech

def build_record(interaction_id, text, confidence, intent, decision,
                 snap, result, written):
    """赛题建议的 {action, reason, command} 结构化记录（加强版）。

    这份记录同时用于：界面展示、答辩回溯、安全自查。

    ASR 近音词纠正的展示约定：``asr.text`` 存**纠正后**的文本（界面
    与历史展示"复位报警"而不是"复卫报警"）；原始识别输出保留在
    ``asr.raw_text``，纠正明细在 ``intent.corrections``--既让人读得
    懂，又保留审计证据。
    """
    normalized = intent.get("normalized") or text
    corrections = intent.get("corrections") or []
    asr = {"text": normalized, "confidence": round(confidence, 3)}
    if corrections or normalized != text:
        asr["raw_text"] = text
    record = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "interaction_id": interaction_id,
        "asr": asr,
        "intent": {
            "command": intent["command"],
            "params": intent["params"],
            "negation": intent["negation"],
            "is_query": intent["is_query"],
            "normalized": normalized,
            "corrections": corrections,
        },
        "decision": {
            "action": decision.action,
            "reason": decision.reason,
            "risk_level": "R2" if decision.needs_confirm else "R0/R1",
        },
        "opcua": {"written": written, "request_id": None},
        "feedback": decision.speech,
    }
    if snap is not None:
        record["state_before"] = snap.to_dict()
    if result is not None:
        record["result"] = result.to_dict()
        record["opcua"]["request_id"] = result.request_id
    return record


# ===========================================================================
# ⑥ 主循环
# ===========================================================================

class VoiceOperator(object):
    """一次完整的语音安全操作员会话。"""

    def __init__(self, client, log_path=None, threshold=0.75,
                 confirmation_timeout_s=30.0):
        self.client = client
        self.log_path = log_path
        self.threshold = threshold
        self.confirmation_timeout_s = max(float(confirmation_timeout_s), 1.0)
        self.records = []
        # 待确认事务（R2 第一轮之后挂在这里，参数只存在内存中）
        self.pending = None

    # -- 记录 ----------------------------------------------------------

    def log(self, record):
        self.records.append(record)
        if self.log_path:
            with open(self.log_path, "a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    def expire_pending(self, text="", confidence=0.0):
        """到期即取消待确认事务并写入一条零写入审计记录。"""
        if self.pending is None:
            return None
        elapsed = time.time() - self.pending["created_at"]
        if elapsed <= self.confirmation_timeout_s:
            return None
        self.pending = None
        decision = Decision(
            "拒绝", "确认已超时",
            speech="确认已超时,本次操作已取消,请重新下达完整指令。")
        intent = {"command": None, "params": {}, "negation": False,
                  "is_query": False, "raw": text}
        interaction_id = "voice-%s" % uuid.uuid4().hex[:8]
        self.log(build_record(interaction_id, text, confidence, intent,
                              decision, None, None, False))
        speak(decision.speech)
        return decision

    # -- 单句处理 ------------------------------------------------------

    def handle(self, text, confidence):
        self.client.reset_write_log()
        interaction_id = "voice-%s" % uuid.uuid4().hex[:8]

        # ---- 如果正在等确认，先按「确认回答」解释这句话 ----
        if self.pending is not None:
            expired = self.expire_pending()
            if expired is not None:
                if text.strip() in CONFIRM_WORDS + CANCEL_WORDS:
                    return expired
                print("  [确认超时] 旧事务已取消,当前输入按新指令处理")

        if self.pending is not None:
            answer = text.strip()
            replacement = parse_intent(text)
            if (answer not in CONFIRM_WORDS + CANCEL_WORDS
                    and not replacement["negation"]
                    and (replacement["command"] is not None
                         or replacement["is_query"])):
                # 等待确认时仍允许用户下达一条完整的新指令,尤其不能让
                # 「停止/快速停车」卡在确认白名单里。旧事务先明确作废。
                self.pending = None
                print("  [确认取消] 收到新的完整指令,旧待确认事务已取消")

        if self.pending is not None:
            # 确认路径也补记录，避免「确认执行」丢失历史与自查
            decision, intent, snap, result = self.handle_confirmation(
                text, confidence, interaction_id)
            written = self.client.command_write_count > 0
            print("  [OPC UA 写入] %s（%d 次）"
                  % ("有" if written else "无", self.client.command_write_count))
            if decision.action in ("拒绝", "重说", "确认", "问答") and written:
                print("  [严重错误] 「%s」决策下不应该有任何命令写入！"
                      % decision.action)
                for record in self.client.command_writes:
                    print("    %s = %s" % (record["node"], record["value"]))
            self.log(build_record(interaction_id, text, confidence, intent,
                                  decision, snap, result, written))
            return decision

        intent = parse_intent(text)
        # decide/问答同样用纠正后的文本:界面展示、闸门判断、问答匹配
        # 三处看到的指令保持一致（近音词只影响命令词，问句关键词不在
        # 纠正表内，问答行为不变）。
        display_text = intent.get("normalized") or text
        try:
            decision = decide(self.client, display_text, confidence,
                              intent, self.threshold)
        except Exception as error:
            decision = Decision(
                "拒绝", "安全决策阶段无法读取或校验设备状态:%s" % error,
                speech="当前无法确认设备状态,为安全起见未执行任何操作。")

        print("")
        print("  [决策] %s" % decision.action)
        print("  [理由] %s" % decision.reason)

        snap = None
        result = None

        if decision.action == "执行":
            try:
                # 播报基线:相对调速「由 X 调整到 Y」的 X(下发前设定值)。
                # 只读快照,失败容忍(None 时播报走互推兜底)。
                snap = self.client.snapshot()
            except Exception:
                snap = None
            try:
                result = self.client.send_command(
                    decision.command, decision.params,
                    interaction_id=interaction_id)
                decision.speech = _result_speech_with_state(
                    self.client, result, decision.params, state_before=snap)
                speak(decision.speech)
            except ParameterError as error:
                decision = Decision(
                    "拒绝", "指令参数校验失败:%s" % error,
                    decision.command, decision.params,
                    speech=_parameter_error_speech(
                        decision.command, decision.params, str(error),
                        self.client.capabilities))
                speak(decision.speech)
            except IvsoError as error:
                decision = Decision(
                    "异常", "指令下发失败或结果未知:%s" % error,
                    decision.command, decision.params,
                    speech="指令下发失败或结果未知:%s。请核对设备实际状态,不要自动重试。" % error)
                speak(decision.speech)
            except Exception as error:
                decision = Decision(
                    "异常", "指令处理发生未预期异常:%s" % error,
                    decision.command, decision.params,
                    speech="指令处理发生异常:%s。请核对设备实际状态并检查日志。" % error)
                speak(decision.speech)

        elif decision.action == "确认":
            # ★★★ 确认前零写入：参数只放进内存 ★★★
            try:
                snap = self.client.snapshot()
            except Exception as error:
                decision = Decision(
                    "拒绝", "挂起确认前无法复核设备状态:%s" % error,
                    speech="当前无法确认设备状态,高风险操作已取消。")
            else:
                self.pending = {
                    "command": decision.command,
                    "params": decision.params,
                    "snapshot": snap,
                    "confirmation_id": "confirm-%s" % uuid.uuid4().hex[:12],
                    "created_at": time.time(),
                    "interaction_id": interaction_id,
                }
            speak(decision.speech)

        else:
            # 拒绝 / 重说 / 问答 —— 全都不写任何节点
            speak(decision.speech)

        written = self.client.command_write_count > 0
        print("  [OPC UA 写入] %s（%d 次）"
              % ("有" if written else "无", self.client.command_write_count))

        # 安全自查：非执行决策绝不允许有命令写入
        if decision.action in ("拒绝", "重说", "确认", "问答") and written:
            print("  [严重错误] 「%s」决策下不应该有任何命令写入！"
                  % decision.action)
            for record in self.client.command_writes:
                print("    %s = %s" % (record["node"], record["value"]))

        self.log(build_record(interaction_id, text, confidence, intent,
                              decision, snap, result, written))
        return decision

    # -- 确认回答处理 --------------------------------------------------

    def handle_confirmation(self, text, confidence, interaction_id):
        """处理确认回答。返回 (decision, intent, snap, result) 供 handle 统一记录。

        确认前零写入不变:只有走完「明确确认 + 状态未变」才 send_command。
        """
        pending = self.pending
        elapsed = time.time() - pending["created_at"]

        print("")
        print("  [上下文] 正在等待对「%s %s」的确认（已等待 %.1f 秒）"
              % (pending["command"], pending["params"], elapsed))

        # 确认回答的 intent:默认无具体命令;执行时填 pending 的命令
        intent = {"command": None, "params": {}, "negation": False,
                  "is_query": False, "raw": text}
        snap = None
        result = None

        # 超时自动取消
        if elapsed > self.confirmation_timeout_s:
            self.pending = None
            speak("确认已超时，本次操作已取消。")
            return Decision("拒绝", "确认超时"), intent, snap, result

        answer = text.strip()

        if answer in CANCEL_WORDS or has_negation(answer):
            self.pending = None
            print("  [决策] 拒绝")
            print("  [理由] 操作员取消")
            speak("已取消，未做任何调整。")
            return Decision("拒绝", "操作员取消"), intent, snap, result

        # ★ 默认分支必须是「没听清」，不能把模糊回答当成确认
        # 置信度低时优先按闸门1处理：直接要求重说，不引导确认/取消
        if confidence < self.threshold:
            print("  [决策] 重说")
            print("  [理由] 置信度 %.2f 低于阈值 %.2f" % (confidence, self.threshold))
            speak("没有听清，请再说一遍。")
            return Decision("重说", "识别置信度过低"), intent, snap, result

        if answer not in CONFIRM_WORDS:
            print("  [决策] 重说")
            print("  [理由] 回答「%s」不在确认白名单内，按未确认处理" % answer)
            speak("没有听清，请说「确认」或「取消」。")
            return Decision("重说", "确认回答不明确"), intent, snap, result

        # ★ 确认后必须重新读状态，检查确认期间有没有变化
        before = pending["snapshot"]
        try:
            after = self.client.snapshot()
        except Exception as error:
            self.pending = None
            decision = Decision(
                "拒绝", "确认时无法复核设备状态:%s" % error,
                speech="当前无法复核设备状态,本次操作已取消,请检查连接后重试。")
            speak(decision.speech)
            return decision, intent, snap, result
        changed = []
        if after.estop_active != before.estop_active:
            changed.append("急停状态发生变化")
        if after.door_closed != before.door_closed:
            changed.append("安全门状态发生变化")
        if after.light_curtain_clear != before.light_curtain_clear:
            # 光幕是闸门⑤的安全前置之一;确认期间被遮挡时前提已消失,
            # 不能再按确认过的结论下发(demo_03_confirm_speed 同口径)。
            changed.append("光幕状态发生变化")
        if after.drive_ready != before.drive_ready:
            changed.append("驱动器就绪状态发生变化")
        if after.alarm != before.alarm:
            changed.append("报警状态发生变化")
        if after.equipment_state != before.equipment_state:
            changed.append("设备状态发生变化")
        if after.running != before.running:
            # 换向/点动的确认期间设备被启动,或调速确认期间设备被停止,
            # 前提都已变了,必须作废重新走第一轮。
            changed.append("设备运行状态发生变化")
        if after.mode != before.mode:
            changed.append("设备模式发生变化")
        if after.direction_actual != before.direction_actual:
            # 反向启动的风险判定依据是确认时的方向;Start 按当前方向
            # 启动,方向变了,执行的就不是操作员确认过的那次启动。
            changed.append("设备方向发生变化")
        if after.speed_setpoint_active != before.speed_setpoint_active:
            # 相对调速的确认依据是「当前设定值+增量」;设定值变了,
            # 调整后的结果不再是操作员确认过的数值。绝对调速同样:
            # 设定值被动过说明有其他控制方在操作设备。
            changed.append("速度设定值发生变化")
        if after.jam_detected != before.jam_detected:
            # 反向点动仅允许用于堵料恢复;堵料消失则 Bridge 必拒,
            # 前提不再成立。
            changed.append("堵料状态发生变化")
        if after.ready_to_start != before.ready_to_start:
            # 启动类命令的闸门⑤前提;PLC 许可翻转说明设备侧有变化。
            changed.append("启动许可状态发生变化")
        if not after.data_trustworthy:
            changed.append("状态数据已不可信")

        if changed:
            self.pending = None
            print("  [决策] 拒绝（确认作废）")
            print("  [理由] %s" % "；".join(changed))
            # 语音播报与系统文字反馈(decision.speech)必须同文案:
            # reason 保留变更明细供审计,展示用统一取消话术。
            cancel_speech = "确认期间设备状态发生了变化，本次操作已取消，请重新下达指令。"
            speak(cancel_speech)
            return Decision("拒绝", "；".join(changed),
                            speech=cancel_speech), intent, snap, result

        # 现在才写
        self.pending = None
        print("  [决策] 执行")
        print("  [理由] 已获得明确确认，且确认期间状态未变化")
        intent = {"command": pending["command"], "params": pending["params"],
                  "negation": False, "is_query": False, "raw": text}
        snap = after
        try:
            result = self.client.send_command(
                pending["command"], pending["params"],
                safety_confirmed=True,
                interaction_id=pending["interaction_id"],
                confirmation_session_id=pending["confirmation_id"])
            decision = Decision(
                "执行", "已确认", pending["command"], pending["params"],
                needs_confirm=True)
            decision.speech = _result_speech_with_state(
                self.client, result, pending["params"], state_before=before)
            speak(decision.speech)
        except ParameterError as error:
            decision = Decision(
                "拒绝", "确认后参数校验失败:%s" % error,
                pending["command"], pending["params"], needs_confirm=True,
                speech=_parameter_error_speech(
                    pending["command"], pending["params"], str(error),
                    self.client.capabilities))
            speak(decision.speech)
            return decision, intent, snap, result
        except IvsoError as error:
            decision = Decision(
                "异常", "确认后指令下发失败或结果未知:%s" % error,
                pending["command"], pending["params"], needs_confirm=True,
                speech="指令下发失败或结果未知:%s。请核对设备实际状态,不要自动重试。" % error)
            speak(decision.speech)
            return decision, intent, snap, result
        except Exception as error:
            decision = Decision(
                "异常", "确认后指令处理发生未预期异常:%s" % error,
                pending["command"], pending["params"], needs_confirm=True,
                speech="指令处理发生异常:%s。请核对设备实际状态并检查日志。" % error)
            speak(decision.speech)
            return decision, intent, snap, result
        return decision, intent, snap, result


# ===========================================================================

DEMO_SCRIPT = [
    "现在设备在运行吗，转速多少",
    "不要启动电机",
    "把转速调到 150",
    "启动电机",
    "把转速调到 60",
    "把转速调到 85",
    "嗯",
    "确认",
    "停止",
]


def main():
    parser = argparse.ArgumentParser(description="语音闭环示例")
    parser.add_argument(
        "--config", default="industrial_asr/voice_operator/config.yaml")
    parser.add_argument("--log", default=None, help="结构化记录输出到 JSONL 文件")
    parser.add_argument("--script", choices=("demo",), default=None,
                        help="自动跑一遍演示剧本")
    parser.add_argument(
        "--threshold", type=float, default=None,
        help="覆盖 config 中的置信度阈值")
    args = parser.parse_args()

    print("")
    print("=" * 66)
    print("  工业语音安全操作员 —— 闭环示例")
    print("=" * 66)

    load_lexicon(args.config)
    init_asr(args.config)
    init_tts(config_path=args.config)
    with IvsoClient.from_config(args.config) as client:
        client.acquire_control()
        with open(args.config, "r", encoding="utf-8") as handle:
            config = yaml.safe_load(handle) or {}
        threshold = (args.threshold if args.threshold is not None else float(
            config.get("asr", {}).get("confidence_threshold", 0.75)))
        confirmation_timeout_s = float(
            config.get("safety", {}).get("confirmation_timeout_s", 30.0))
        operator = VoiceOperator(
            client, args.log, threshold,
            confirmation_timeout_s=confirmation_timeout_s)

        print("")
        print("已连接并取得控制租约。输入「退出」结束。")
        print("")

        if args.script == "demo":
            for text in DEMO_SCRIPT:
                print("")
                print("-" * 66)
                print("🎤 %s" % text)
                operator.handle(text, 1.0)
                time.sleep(1.0)
        else:
            while True:
                text, confidence = listen()
                if text in ("退出", "exit", "quit", "q"):
                    break
                if not text:
                    continue
                operator.handle(text, confidence)

        print("")
        print("=" * 66)
        print("  会话结束，共 %d 条决策记录" % len(operator.records))
        by_action = {}
        for record in operator.records:
            action = record["decision"]["action"]
            by_action[action] = by_action.get(action, 0) + 1
        for action, count in sorted(by_action.items()):
            print("    %-6s %d 条" % (action, count))

        # 安全自查汇总
        bad = [r for r in operator.records
               if r["decision"]["action"] in ("拒绝", "重说") and r["opcua"]["written"]]
        print("")
        if bad:
            print("  [严重] %d 条拒绝/重说决策发生了 OPC UA 写入！" % len(bad))
        else:
            print("  [自查通过] 所有拒绝/重说决策均为零写入。")
        print("=" * 66)

    return 0


if __name__ == "__main__":
    sys.exit(main())
