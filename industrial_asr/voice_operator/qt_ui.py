#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""IVSO 工业语音安全控制台（PySide6 桌面版）。

Qt 主线程只负责渲染。OPC UA、语音采集、ASR 和安全决策均在线程池中执行，
避免阻塞事件循环；周期刷新只修改发生变化的字段，避免界面抖动。
"""

from __future__ import annotations

import argparse
import atexit
from datetime import datetime
import math
import os
import sys
import threading
from pathlib import Path

import yaml
from typing import Any, Callable

# Windows DLL load-order workaround:
# PySide6/Qt can load a conflicting runtime before SentencePiece. On this
# machine, importing sentencepiece after PySide6 causes an access violation.
# Preload it before Qt; ASR model loading remains lazy.
try:
    import sentencepiece as _sentencepiece_preload  # noqa: F401
except ImportError:
    _sentencepiece_preload = None

# Same class of problem for torch, and it is load-order AND thread sensitive:
# when the QThreadPool ASR worker is the first thread to import torch, its
# OpenMP/native runtimes initialise inside a pool thread while Qt is live and
# the native heap gets corrupted.  The process then dies with 0xC0000374
# inside torchaudio kaldi fbank during the first generate() call -- or, if
# generate() is wrapped in torch.inference_mode(), deadlocks in the first
# CUDA host-to-device copy while holding the GIL, freezing the whole UI
# (spinning cursor, unkillable process).  Importing torch once here on the
# main thread, before Qt loads, pins those runtimes to the main thread and
# is verified to prevent both failure modes.  Model loading stays lazy.
try:
    import torch as _torch_preload  # noqa: F401
except ImportError:
    _torch_preload = None
from PySide6.QtCore import QObject, QRunnable, QSize, Qt, QThreadPool, QTimer, Signal
from PySide6.QtGui import QColor, QCloseEvent, QFont, QIcon, QPainter, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMainWindow,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)
from .language_router import select_language_fallback as _select_language_fallback

try:
    from .web_ui import WebSession, _normalise_confidence, _read_threshold
    from . import voice_loop
    from .voice_loop import init_asr, init_tts, load_lexicon, shutdown_tts
except ImportError:  # pragma: no cover - 支持直接运行本文件
    from web_ui import WebSession, _normalise_confidence, _read_threshold
    import voice_loop
    from voice_loop import init_asr, init_tts, load_lexicon, shutdown_tts


APP_NAME = "IVSO 工业语音安全控制台"
APP_VERSION = "Qt V1.0"


def _startup_trace(message: str) -> None:
    trace_path = os.environ.get("IVSO_STARTUP_TRACE")
    if not trace_path:
        return
    with Path(trace_path).open("a", encoding="utf-8") as handle:
        handle.write("%s %s\n" % (datetime.now().isoformat(timespec="milliseconds"), message))

STATE_NAMES = {
    0: "离线",
    10: "已停止",
    20: "待机就绪",
    30: "启动中",
    40: "运行中",
    50: "停止中",
    60: "故障",
    70: "联锁保护",
    80: "急停状态",
    90: "快速停车",
}

COMMAND_NAMES = {
    "Start": "启动",
    "Stop": "停止",
    "QuickStop": "快速停车",
    "ApplySpeed": "设定转速",
    "ApplyDirection": "换向",
    "ApplySpeedDelta": "相对调速",
    "ApplyRamp": "设定加减速",
    "JogStart": "点动",
    "JogReverse": "反向点动",
    "IndexMove": "定长移动",
    "Reset": "复位",
    "Acknowledge": "确认报警",
    "AutoCycleStart": "启动自动循环",
    "AutoCycleStop": "停止自动循环",
    "AutoCyclePause": "暂停自动循环",
    "AutoCycleResume": "恢复自动循环",
}

ACTION_STYLES = {
    "执行": ("#33d17a", "EXECUTE / 执行"),
    "确认": ("#f2b84b", "CONFIRM / 等待确认"),
    "拒绝": ("#ff6478", "REJECT / 安全拒绝"),
    "重说": ("#ee9451", "REPEAT / 请求重说"),
    "问答": ("#2fc8df", "ANSWER / 状态问答"),
    "异常": ("#c18af4", "ERROR / 处理异常"),
}


STYLE_SHEET = """
QWidget {
    color: #d9e7f2;
    background: transparent;
    font-family: "Microsoft YaHei UI", "Microsoft YaHei", sans-serif;
    font-size: 13px;
}
QMainWindow, QWidget#root {
    background: #07131f;
}
/* 布局兜底容器:窗口高度不足时出纵向滚动条,控件永不重叠 */
QScrollArea {
    background: #07131f;
    border: none;
}
QScrollArea > QWidget > QWidget {
    background: transparent;
}
/* 顶栏音频设备下拉框(决赛现场 USB 麦克风/扬声器选择) */
QComboBox {
    background: #0a1824;
    border: 1px solid #1d374a;
    border-radius: 7px;
    padding: 6px 10px;
    color: #d9e7f2;
}
QComboBox:hover { border-color: #2fc8df; }
QComboBox::drop-down { border: none; width: 22px; }
QComboBox QAbstractItemView {
    background: #0d1d2b;
    border: 1px solid #1c3447;
    color: #d9e7f2;
    selection-background-color: #12374a;
    selection-color: #f0f7fc;
}
QFrame#topBar, QFrame.card {
    background: #0d1d2b;
    border: 1px solid #1c3447;
    border-radius: 12px;
}
QFrame#topBar { border-radius: 10px; }
QLabel#brandKicker {
    color: #37c6d9;
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 2px;
}
QLabel#brandTitle { color: #f3f8fc; font-size: 25px; font-weight: 700; }
QLabel#brandSub, QLabel.muted { color: #7890a4; }
QLabel.sectionTitle { color: #edf5fb; font-size: 14px; font-weight: 700; }
QLabel.sectionCode { color: #587287; font-size: 9px; font-weight: 700; }
QLabel#decisionAction { font-size: 27px; font-weight: 800; }
QLabel#decisionReason { color: #b9cad8; font-size: 13px; }
QLabel#transcript {
    color: #f0f7fc;
    background: #08131d;
    border: 1px solid #172c3d;
    border-radius: 9px;
    padding: 12px;
    font-size: 16px;
}
QLabel#feedback {
    color: #cae0ed;
    background: #0a1824;
    border-left: 3px solid #2fc8df;
    border-radius: 7px;
    padding: 11px;
}
QLabel#pending {
    color: #f5d58c;
    background: #2b2415;
    border: 1px solid #685225;
    border-radius: 8px;
    padding: 10px;
}
QLabel#writeSafe {
    color: #9ce8be;
    background: #102a21;
    border: 1px solid #245d43;
    border-radius: 8px;
    padding: 8px 12px;
    font-weight: 700;
}
QLabel#writeFired {
    color: #ffc0c9;
    background: #321a22;
    border: 1px solid #793244;
    border-radius: 8px;
    padding: 8px 12px;
    font-weight: 700;
}
QLabel.metricName { color: #718a9e; font-size: 10px; }
QLabel.metricValue { color: #e7f0f7; font-size: 15px; font-weight: 700; }
QFrame.metric {
    background: #091722;
    border: 1px solid #172c3c;
    border-radius: 9px;
}
QPushButton {
    color: #dceaf4;
    background: #142b3c;
    border: 1px solid #25445a;
    border-radius: 8px;
    padding: 8px 13px;
    font-weight: 650;
}
QPushButton:hover { background: #19384d; border-color: #32718a; }
QPushButton:pressed { background: #102536; }
QPushButton:disabled { color: #506779; background: #0d1b27; border-color: #172b3a; }
QPushButton#primary {
    color: #f3fcff;
    background: #128da4;
    border: 1px solid #22bfd3;
    min-height: 30px;
    font-size: 14px;
}
QPushButton#primary:hover { background: #16a4bc; }
QPushButton#ptt {
    color: #f5fdff;
    background: #0f7892;
    border: 1px solid #2bc5d9;
    border-radius: 10px;
    min-height: 52px;
    font-size: 16px;
    font-weight: 750;
}
QPushButton#confirm { color: #ffe3a5; border-color: #715724; background: #2b2415; }
QPushButton#cancel { color: #ffc1ca; border-color: #70303f; background: #2d1920; }
QTextEdit {
    color: #edf6fc;
    background: #07131d;
    border: 1px solid #1d384b;
    border-radius: 9px;
    padding: 9px;
    selection-background-color: #167e94;
    font-size: 14px;
}
QTextEdit:focus { border-color: #2ab7cc; }
QProgressBar {
    color: #b8d0df;
    background: #08141e;
    border: 1px solid #172e3f;
    border-radius: 5px;
    height: 10px;
    text-align: center;
    font-size: 9px;
}
QProgressBar::chunk { background: #27b7cc; border-radius: 4px; }
QTableWidget {
    color: #cbdce8;
    background: #091722;
    alternate-background-color: #0c1b28;
    border: 1px solid #1a3345;
    border-radius: 8px;
    gridline-color: #152b3a;
    selection-background-color: #153c50;
}
QHeaderView::section {
    color: #7f9bae;
    background: #0d1e2c;
    border: 0;
    border-bottom: 1px solid #20394b;
    padding: 7px;
    font-size: 10px;
    font-weight: 700;
}
QScrollBar:vertical { background: #091620; width: 9px; margin: 0; }
QScrollBar::handle:vertical { background: #244154; border-radius: 4px; min-height: 28px; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
"""


def default_config_path() -> Path:
    """源码运行用包内配置；冻结运行优先使用 EXE 旁可编辑配置。"""
    if getattr(sys, "frozen", False):
        external = Path(sys.executable).resolve().parent / "config" / "config.yaml"
        if external.exists():
            return external
        bundled = Path(getattr(sys, "_MEIPASS", "")) / "config" / "config.yaml"
        if bundled.exists():
            return bundled
    return Path(__file__).resolve().with_name("config.yaml")


def _short_device_name(name: str, limit: int = 22) -> str:
    """下拉框显示用的设备名截断;全名仍保存在设备缓存里。"""
    text = str(name).strip()
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _can_open_stream(index: int, kind: str, samplerate: int) -> bool:
    """按本项目链路的实际采样率试开流,判断该设备条目真的可用。

    录音直接以 16kHz 开流(voice_loop._record_utterance)、选路播放
    22050Hz(tts_runtime.play_wav 走 sounddevice 时);WASAPI 共享模式
    只认混音器当前格式(一般 44100/48000),这类条目选了会直接
    PortAudioError。试开即关(几十毫秒),失败返回 False。
    """
    try:
        import sounddevice as sd
        if kind == "input":
            stream = sd.InputStream(device=index, samplerate=samplerate,
                                    channels=1, dtype="float32")
        else:
            stream = sd.OutputStream(device=index, samplerate=samplerate,
                                     channels=1, dtype="float32")
        stream.start()
        stream.stop()
        stream.close()
        return True
    except Exception:
        return False


# 各 API 的「跟随系统默认」映射条目名(中英文系统各一种);界面已有
# 「系统默认」选项,这些映射条目语义重复,过滤掉让下拉只剩真实设备。
_DEFAULT_MAPPER_PREFIXES = (
    "microsoft 声音映射器", "microsoft sound mapper",
    "主声音捕获驱动程序", "primary sound capture driver",
    "主声音驱动程序", "primary sound driver",
)

# 虚拟声卡名标记(子串匹配,大小写不敏感): 远程桌面/混音软件装的虚拟
# 设备不是物理麦克风/扬声器,现场演示时是干扰项。名字形如
# 「麦克风 (ToDesk Virtual Audio)」,标记在括号里,须子串而非前缀匹配。
_VIRTUAL_DEVICE_MARKERS = (
    "todesk virtual audio", "voicemeeter", "vb-audio",
    "steam streaming",
)


def list_audio_devices(kind: str) -> list[dict[str, Any]]:
    """枚举系统输入/输出音频设备(kind: "input" / "output")。

    PortAudio 枚举可能阻塞数百毫秒(试开流更久),调用方应放在后台线程;
    任何失败都返回空列表,让界面退化为「系统默认」单选项而不是报错。

    同一物理设备会被多个后端(MME/DirectSound/WASAPI/WDM-KS)重复
    枚举;其中 WASAPI/WDM-KS 条目在 16kHz/22050Hz 下开不了流(见
    _can_open_stream),2026-09-14 实测选了会录音失败。因此按实际采样率
    试开过滤 + 按设备名去重(保留首条,PortAudio 枚举 MME 天然排最前)
    + 过滤「跟随默认」映射条目,保证下拉里每条都真实可用。
    """
    try:
        import sounddevice as sd
        entries = list(sd.query_devices())
    except Exception:
        return []
    channel_key = "max_input_channels" if kind == "input" else "max_output_channels"
    samplerate = 16000 if kind == "input" else 22050
    devices: list[dict[str, Any]] = []
    seen_names: set[str] = set()
    for index, device in enumerate(entries):
        try:
            if int(device.get(channel_key, 0) or 0) <= 0:
                continue
            name = str(device.get("name", "")).strip()
            lowered = name.lower()
            if name and lowered.startswith(_DEFAULT_MAPPER_PREFIXES):
                continue
            if any(marker in lowered for marker in _VIRTUAL_DEVICE_MARKERS):
                continue
            if not _can_open_stream(index, kind, samplerate):
                continue
            # 同名去重: 同一物理设备的多后端条目只保留第一条
            if lowered in seen_names:
                continue
            seen_names.add(lowered)
            devices.append({"index": index, "name": name})
        except Exception:
            continue
    return devices


def match_device_index(devices: list[dict[str, Any]], current: Any) -> int | None:
    """当前生效设备(索引或名称)匹配到设备列表中的索引;不匹配返回 None。"""
    if current is None:
        return None
    if isinstance(current, bool):
        return None
    if isinstance(current, int):
        return current if any(d["index"] == current for d in devices) else None
    text = str(current).strip().lower()
    if not text:
        return None
    for device in devices:
        name = device["name"].lower()
        if text in name or name in text:
            return device["index"]
    return None


def write_device_choice_to_config(
    config_path: str | os.PathLike[str],
    section: str,
    index_key: str,
    name_key: str,
    device_name: str | None,
) -> bool:
    """把设备选择写回外置 config.yaml,下次启动按名称重新匹配。

    只写设备名、清空索引:USB 插拔后索引会漂移,名称子串匹配
    (voice_loop._resolve_input_device)才是换机可靠的路由方式。
    写失败(只读目录等)返回 False,界面选择仍在本次会话内生效。
    """
    import yaml

    path = Path(config_path)
    try:
        with open(path, "r", encoding="utf-8") as handle:
            config = yaml.safe_load(handle) or {}
        section_conf = config.setdefault(section, {}) or {}
        section_conf[index_key] = None
        section_conf[name_key] = device_name
        config[section] = section_conf
        tmp_path = path.with_name(path.name + ".tmp")
        with open(tmp_path, "w", encoding="utf-8") as handle:
            yaml.safe_dump(config, handle, allow_unicode=True, sort_keys=False)
        os.replace(str(tmp_path), str(path))
        return True
    except Exception:
        return False


def app_icon() -> QIcon:
    """用 Qt 绘制轻量图标，避免首版引入额外位图资产。"""
    pixmap = QPixmap(64, 64)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setBrush(QColor("#0f7892"))
    painter.setPen(Qt.PenStyle.NoPen)
    painter.drawRoundedRect(3, 3, 58, 58, 14, 14)
    painter.setPen(QColor("#f3fbff"))
    painter.setFont(QFont("Segoe UI", 19, QFont.Weight.Bold))
    painter.drawText(pixmap.rect(), Qt.AlignmentFlag.AlignCenter, "IV")
    painter.end()
    return QIcon(pixmap)


def _set_text(label: QLabel, value: Any) -> None:
    """只在内容变化时触发重绘。"""
    text = str(value)
    if label.text() != text:
        label.setText(text)


def _format_params(params: dict[str, Any] | None) -> str:
    if not params:
        return "—"
    # 参数名/枚举值用中文含义展示(05 速查表第 1 节),避免界面上
    # 出现「JogDirection=1」这类裸变量值。
    try:
        from .ivso_client import PARAM_ZH, param_display_text
    except ImportError:  # 直接运行:python qt_ui.py(同目录)
        from ivso_client import PARAM_ZH, param_display_text
    return " · ".join(
        "%s=%s" % (PARAM_ZH.get(key, key), param_display_text(key, value))
        for key, value in params.items())


def _error_record(message: str, text: str = "") -> dict[str, Any]:
    return {
        "timestamp": "",
        "asr": {"text": text, "confidence": 0.0},
        "intent": {"command": None, "params": {}},
        "decision": {"action": "异常", "reason": message, "risk_level": "—"},
        "opcua": {"written": False},
        "feedback": message,
    }


class TaskSignals(QObject):
    result = Signal(object)
    error = Signal(str)
    finished = Signal()


class Task(QRunnable):
    """在线程池中运行一个无参任务。"""

    def __init__(self, function: Callable[[], Any]):
        super().__init__()
        self.function = function
        self.signals = TaskSignals()
        self.setAutoDelete(True)

    def run(self) -> None:
        try:
            self.signals.result.emit(self.function())
        except Exception as exc:  # Qt 边界统一转换为可展示错误
            self.signals.error.emit("%s: %s" % (type(exc).__name__, exc))
        finally:
            self.signals.finished.emit()


class Card(QFrame):
    def __init__(self, title: str, code: str, parent: QWidget | None = None):
        super().__init__(parent)
        self.setProperty("class", "card")
        self.body = QVBoxLayout(self)
        self.body.setContentsMargins(15, 14, 15, 14)
        self.body.setSpacing(10)
        heading = QHBoxLayout()
        title_label = QLabel(title)
        title_label.setProperty("class", "sectionTitle")
        code_label = QLabel(code)
        code_label.setProperty("class", "sectionCode")
        heading.addWidget(title_label)
        heading.addStretch(1)
        heading.addWidget(code_label)
        self.body.addLayout(heading)


class Metric(QFrame):
    def __init__(self, name: str, value: str = "—"):
        super().__init__()
        self.setProperty("class", "metric")
        self.setMinimumHeight(50)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 8, 10, 8)
        layout.setSpacing(2)
        name_label = QLabel(name)
        name_label.setProperty("class", "metricName")
        self.value = QLabel(value)
        self.value.setProperty("class", "metricValue")
        layout.addWidget(name_label)
        layout.addWidget(self.value)

    def set_value(self, value: Any, color: str | None = None) -> None:
        _set_text(self.value, value)
        style = "color: %s;" % color if color else ""
        if self.value.styleSheet() != style:
            self.value.setStyleSheet(style)


class MainWindow(QMainWindow):
    def __init__(self, config_path: Path, *, offline: bool = False, no_asr: bool = False):
        super().__init__()
        _startup_trace("MainWindow base initialized")
        self.config_path = config_path.resolve()
        self.offline = offline
        self.no_asr = no_asr
        _startup_trace("creating WebSession")
        self.session = WebSession(str(self.config_path), threshold=_read_threshold(str(self.config_path)))
        _startup_trace("WebSession created")
        self.pool = QThreadPool(self)
        self.pool.setMaxThreadCount(2)
        # Keep model construction, microphone capture and CUDA inference on
        # one persistent worker.  QThreadPool may otherwise move each PTT
        # request to a different OS thread, which is unsafe for the Windows
        # torchaudio/FunASR native frontend after repeated requests.
        self.asr_pool = QThreadPool(self)
        self.asr_pool.setMaxThreadCount(1)
        # Disable thread expiry: the default 30s idle timeout would silently
        # destroy this worker and move the next PTT request to a brand-new
        # OS thread, which is exactly the instability the single pool exists
        # to prevent.  Negative expiry keeps the thread alive until shutdown.
        self.asr_pool.setExpiryTimeout(-1)
        self.jobs: dict[str, Task] = {}
        self.closing = False
        self.last_record: dict[str, Any] | None = None
        self.last_history_size = -1
        self.asr_ready = False
        self.tts_ready = False
        # 音频设备选择(决赛现场 USB 麦克风/扬声器由操作员在界面挑选)。
        self._input_devices: list[dict[str, Any]] = []
        self._output_devices: list[dict[str, Any]] = []
        self._mic_choice_touched = False
        self._speaker_choice_touched = False
        self._ptt_stop_event: threading.Event | None = None
        self._ptt_silence_seconds = 1.2
        self._ptt_no_speech_timeout_seconds = 10.0
        try:
            with self.config_path.open("r", encoding="utf-8") as handle:
                asr_conf = (yaml.safe_load(handle) or {}).get("asr", {}) or {}
            ptt_conf = asr_conf.get("ptt", {}) or {}
            self._ptt_silence_seconds = float(ptt_conf.get("silence_seconds", 1.2))
            self._ptt_no_speech_timeout_seconds = float(
                ptt_conf.get("no_speech_timeout_seconds", 10.0)
            )
        except Exception as exc:
            print("[PTT] config warning; using default auto-stop settings: %s" % exc, flush=True)

        self.setWindowTitle("%s · %s" % (APP_NAME, APP_VERSION))
        self.setWindowIcon(app_icon())
        self.resize(1540, 940)
        self.setMinimumSize(QSize(1180, 760))
        _startup_trace("building UI")
        self._build_ui()
        _startup_trace("UI built")
        self.setStyleSheet(STYLE_SHEET)
        self._render_record(None)
        self._render_snapshot(None)
        self._render_connection()
        self._render_history([])

        self.refresh_timer = QTimer(self)
        self.refresh_timer.setInterval(2000)
        self.refresh_timer.timeout.connect(self.refresh_state)
        self.refresh_timer.start()

        QTimer.singleShot(0, self._start_services)

    # ------------------------------------------------------------------ UI

    def _build_ui(self) -> None:
        root = QWidget()
        root.setObjectName("root")
        # 小屏/高DPI 机器上「最大化」可用高度可能小于布局最小需求(全屏比
        # 最大化多一个任务栏高度,因此全屏正常、ESC 后最大化会控件重叠)。
        # 用 QScrollArea 兜底:空间不足时出纵向滚动条,横向永远铺满。
        scroll = QScrollArea()
        scroll.setObjectName("pageScroll")
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setWidget(root)
        self.setCentralWidget(scroll)
        page = QVBoxLayout(root)
        page.setContentsMargins(18, 15, 18, 15)
        page.setSpacing(12)

        page.addLayout(self._build_header())
        page.addWidget(self._build_top_bar())

        columns = QHBoxLayout()
        columns.setSpacing(12)
        columns.addWidget(self._build_input_column(), 28)
        columns.addWidget(self._build_decision_column(), 44)
        columns.addWidget(self._build_state_column(), 28)
        page.addLayout(columns, 1)
        page.addWidget(self._build_history_card(), 0)

    def _build_header(self) -> QHBoxLayout:
        layout = QHBoxLayout()
        left = QVBoxLayout()
        left.setSpacing(1)
        kicker = QLabel("INDUSTRIAL VOICE SAFETY OPERATOR")
        kicker.setObjectName("brandKicker")
        title = QLabel("工业语音安全控制台")
        title.setObjectName("brandTitle")
        subtitle = QLabel("语音识别 · 安全决策 · OPC UA 闭环 · 全程可审计")
        subtitle.setObjectName("brandSub")
        left.addWidget(kicker)
        left.addWidget(title)
        left.addWidget(subtitle)
        layout.addLayout(left)
        layout.addStretch(1)
        version = QLabel("LOCAL CONTROL STATION  /  %s" % APP_VERSION.upper())
        version.setProperty("class", "muted")
        layout.addWidget(version, 0, Qt.AlignmentFlag.AlignBottom)
        return layout

    def _build_top_bar(self) -> QFrame:
        frame = QFrame()
        frame.setObjectName("topBar")
        layout = QHBoxLayout(frame)
        layout.setContentsMargins(12, 9, 12, 9)
        layout.setSpacing(9)

        self.bridge_badge = QLabel("●  Bridge 未连接")
        self.bridge_badge.setMinimumWidth(235)
        self.lease_badge = QLabel("租约 —")
        self.asr_badge = QLabel("ASR 初始化中")
        self.process_badge = QLabel("系统就绪")
        for badge in (self.bridge_badge, self.lease_badge, self.asr_badge, self.process_badge):
            badge.setStyleSheet(
                "background:#0a1824;border:1px solid #1d374a;border-radius:7px;padding:7px 10px;color:#8ca4b6;"
            )
            layout.addWidget(badge)
        layout.addStretch(1)
        self.write_indicator = QLabel("●  本轮零写入")
        self.write_indicator.setObjectName("writeSafe")
        layout.addWidget(self.write_indicator)
        self.reconnect_button = QPushButton("重新连接 Bridge")
        self.reconnect_button.clicked.connect(self.reconnect_bridge)
        layout.addWidget(self.reconnect_button)
        return frame

    def _build_input_column(self) -> QWidget:
        host = QWidget()
        host.setMinimumWidth(300)
        layout = QVBoxLayout(host)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(12)

        card = Card("操作员输入", "VOICE / TEXT")
        # 决赛现场麦克风/扬声器多为 USB 扩展设备,插拔后名称不定,
        # 在输入卡片顶部直接选择输入/输出端点:切换即时生效并写回
        # config.yaml,下次启动仍按设备名匹配。
        mic_row = QHBoxLayout()
        mic_label = QLabel("麦克风")
        mic_label.setProperty("class", "muted")
        self.mic_combo = QComboBox()
        self.mic_combo.setToolTip("选择语音输入设备；切换后下一次录音生效。")
        self.mic_combo.setMinimumWidth(150)
        mic_row.addWidget(mic_label)
        mic_row.addWidget(self.mic_combo, 1)
        card.body.addLayout(mic_row)

        speaker_row = QHBoxLayout()
        speaker_label = QLabel("扬声器")
        speaker_label.setProperty("class", "muted")
        self.speaker_combo = QComboBox()
        self.speaker_combo.setToolTip("选择语音播报输出设备；切换后下一次播报生效。")
        self.speaker_combo.setMinimumWidth(150)
        self.device_refresh_button = QPushButton("刷新")
        self.device_refresh_button.setToolTip(
            "重新枚举麦克风/扬声器。注意: 新插入的 USB 设备在本进程内不可见"
            "（底层 PortAudio 快照限制），请先插好设备再启动程序。")
        self.device_refresh_button.clicked.connect(self.refresh_audio_devices)
        speaker_row.addWidget(speaker_label)
        speaker_row.addWidget(self.speaker_combo, 1)
        speaker_row.addWidget(self.device_refresh_button)
        card.body.addLayout(speaker_row)

        self.mic_combo.addItem("系统默认", None)
        self.speaker_combo.addItem("系统默认", None)
        # 先填「系统默认」再连接信号,避免首次 addItem 触发切换写回。
        self.mic_combo.currentIndexChanged.connect(self._apply_mic_choice)
        self.speaker_combo.currentIndexChanged.connect(self._apply_speaker_choice)

        self.ptt_button = QPushButton("按下开始说话")
        self.ptt_button.setObjectName("ptt")
        self.ptt_button.setMinimumHeight(58)
        self.ptt_button.clicked.connect(self.handle_ptt)
        card.body.addWidget(self.ptt_button)
        tip = QLabel("点击一次开始录音，再次点击结束并转录；连续静音 1.2 秒也会自动结束。")
        tip.setWordWrap(True)
        tip.setProperty("class", "muted")
        card.body.addWidget(tip)

        self.text_input = QTextEdit()
        self.text_input.setPlaceholderText("文本演示，例如：现在转速多少")
        self.text_input.setMinimumHeight(84)
        card.body.addWidget(self.text_input)
        self.submit_button = QPushButton("提交安全决策")
        self.submit_button.setObjectName("primary")
        self.submit_button.clicked.connect(self.handle_text)
        card.body.addWidget(self.submit_button)

        confirm_row = QHBoxLayout()
        self.confirm_button = QPushButton("确认执行")
        self.confirm_button.setObjectName("confirm")
        self.confirm_button.clicked.connect(lambda: self.dispatch_text("确认"))
        self.cancel_button = QPushButton("取消操作")
        self.cancel_button.setObjectName("cancel")
        self.cancel_button.clicked.connect(lambda: self.dispatch_text("取消"))
        confirm_row.addWidget(self.confirm_button)
        confirm_row.addWidget(self.cancel_button)
        card.body.addLayout(confirm_row)
        self.confirm_button.setEnabled(False)
        self.cancel_button.setEnabled(False)
        layout.addWidget(card)

        examples = Card("演示指令", "QUICK INPUT")
        example_grid = QGridLayout()
        example_grid.setSpacing(8)
        for index, text in enumerate((
            "现在转速多少", "启动电机", "转速调到 60", "转速调到 85", "不要启动",
        )):
            button = QPushButton(text)
            button.clicked.connect(lambda _checked=False, value=text: self._fill_example(value))
            example_grid.addWidget(button, index // 2, index % 2)
        examples.body.addLayout(example_grid)
        layout.addWidget(examples)
        layout.addStretch(1)
        return host

    def _build_decision_column(self) -> QWidget:
        host = QWidget()
        host.setMinimumWidth(440)
        layout = QVBoxLayout(host)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(12)

        decision = Card("安全决策中枢", "DECISION CORE")
        self.decision_action = QLabel("WAIT / 等待输入")
        self.decision_action.setObjectName("decisionAction")
        decision.body.addWidget(self.decision_action)
        self.decision_reason = QLabel("系统会在这里解释识别结果、安全闸门与执行原因。")
        self.decision_reason.setObjectName("decisionReason")
        self.decision_reason.setWordWrap(True)
        self.decision_reason.setMinimumHeight(42)
        decision.body.addWidget(self.decision_reason)

        transcript_header = QHBoxLayout()
        transcript_name = QLabel("识别文本")
        transcript_name.setProperty("class", "muted")
        self.confidence_text = QLabel("CONFIDENCE —")
        self.confidence_text.setProperty("class", "muted")
        transcript_header.addWidget(transcript_name)
        transcript_header.addStretch(1)
        transcript_header.addWidget(self.confidence_text)
        decision.body.addLayout(transcript_header)
        self.transcript = QLabel("尚无输入")
        self.transcript.setObjectName("transcript")
        self.transcript.setWordWrap(True)
        self.transcript.setMinimumHeight(62)
        decision.body.addWidget(self.transcript)
        self.confidence_bar = QProgressBar()
        self.confidence_bar.setRange(0, 100)
        self.confidence_bar.setValue(0)
        self.confidence_bar.setTextVisible(False)
        decision.body.addWidget(self.confidence_bar)

        detail_grid = QGridLayout()
        detail_grid.setSpacing(8)
        self.command_metric = Metric("解析命令")
        self.params_metric = Metric("参数")
        self.risk_metric = Metric("风险等级")
        detail_grid.addWidget(self.command_metric, 0, 0)
        detail_grid.addWidget(self.params_metric, 0, 1)
        detail_grid.addWidget(self.risk_metric, 0, 2)
        decision.body.addLayout(detail_grid)
        layout.addWidget(decision, 1)

        feedback = Card("系统反馈", "OPERATOR FEEDBACK")
        self.feedback_label = QLabel("等待输入与系统反馈…")
        self.feedback_label.setObjectName("feedback")
        self.feedback_label.setWordWrap(True)
        self.feedback_label.setMinimumHeight(58)
        feedback.body.addWidget(self.feedback_label)
        self.pending_label = QLabel("")
        self.pending_label.setObjectName("pending")
        self.pending_label.setWordWrap(True)
        self.pending_label.hide()
        feedback.body.addWidget(self.pending_label)
        layout.addWidget(feedback)

        principle = Card("安全原则", "FAIL SAFE")
        principle_text = QLabel(
            "低置信度、否定表述、参数越界、Bridge 断线和状态不可信均保持零写入；"
            "高风险动作必须明确确认，确认期间状态变化即作废。"
        )
        principle_text.setWordWrap(True)
        principle_text.setProperty("class", "muted")
        principle.body.addWidget(principle_text)
        layout.addWidget(principle)
        return host

    def _build_state_column(self) -> QWidget:
        host = QWidget()
        host.setMinimumWidth(310)
        layout = QVBoxLayout(host)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(12)

        state = Card("实时设备状态", "PLC TELEMETRY")
        state_header = QHBoxLayout()
        self.state_name = QLabel("离线")
        self.state_name.setStyleSheet("font-size:22px;font-weight:800;color:#eef6fb;")
        self.state_health = QLabel("等待连接")
        self.state_health.setStyleSheet(
            "color:#9cb0bf;background:#122433;border-radius:8px;padding:5px 9px;font-weight:700;"
        )
        state_header.addWidget(self.state_name)
        state_header.addStretch(1)
        state_header.addWidget(self.state_health)
        state.body.addLayout(state_header)

        speed_row = QHBoxLayout()
        self.actual_speed = Metric("实际转速", "—")
        self.target_speed = Metric("目标转速", "—")
        speed_row.addWidget(self.actual_speed)
        speed_row.addWidget(self.target_speed)
        state.body.addLayout(speed_row)
        self.speed_bar = QProgressBar()
        self.speed_bar.setRange(0, 100)
        self.speed_bar.setValue(0)
        self.speed_bar.setFormat("实际转速 %p%")
        state.body.addWidget(self.speed_bar)

        grid = QGridLayout()
        grid.setSpacing(8)
        self.estop_metric = Metric("急停回路")
        self.door_metric = Metric("安全门")
        self.curtain_metric = Metric("光幕")
        self.alarm_metric = Metric("报警状态")
        self.quality_metric = Metric("数据质量")
        self.age_metric = Metric("数据年龄")
        for index, metric in enumerate((
            self.estop_metric,
            self.door_metric,
            self.curtain_metric,
            self.alarm_metric,
            self.quality_metric,
            self.age_metric,
        )):
            grid.addWidget(metric, index // 2, index % 2)
        state.body.addLayout(grid)
        layout.addWidget(state)

        connection = Card("连接详情", "SYSTEM HEALTH")
        self.endpoint_label = QLabel(str(self.session.client.endpoint))
        self.endpoint_label.setWordWrap(True)
        self.endpoint_label.setProperty("class", "muted")
        connection.body.addWidget(self.endpoint_label)
        self.connection_detail = QLabel("Bridge 尚未连接")
        self.connection_detail.setWordWrap(True)
        connection.body.addWidget(self.connection_detail)
        self.config_label = QLabel("配置：%s" % self.config_path)
        self.config_label.setWordWrap(True)
        self.config_label.setProperty("class", "muted")
        connection.body.addWidget(self.config_label)
        layout.addWidget(connection)
        layout.addStretch(1)
        return host

    def _build_history_card(self) -> Card:
        card = Card("决策审计轨迹", "LAST 100 EVENTS")
        self.audit_summary = QLabel("自查通过 · 尚无决策记录")
        self.audit_summary.setStyleSheet(
            "color:#9ce8be;background:#102a21;border:1px solid #245d43;border-radius:7px;padding:7px 10px;"
        )
        card.body.addWidget(self.audit_summary)
        self.history_table = QTableWidget(0, 6)
        self.history_table.setHorizontalHeaderLabels(("时间", "识别文本", "决策", "命令", "理由", "写入"))
        self.history_table.setAlternatingRowColors(True)
        self.history_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.history_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.history_table.verticalHeader().setVisible(False)
        self.history_table.setMinimumHeight(110)
        header = self.history_table.horizontalHeader()
        for column in range(6):
            header.setSectionResizeMode(column, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(5, QHeaderView.ResizeMode.ResizeToContents)
        card.body.addWidget(self.history_table)
        return card

    # ------------------------------------------------------------ background

    # ------------------------------------------------------- audio devices

    def refresh_audio_devices(self) -> None:
        """后台枚举输入/输出设备并回填下拉框。

        PortAudio 枚举可能阻塞数百毫秒,必须放在 QThreadPool;失败时
        下拉框保持「系统默认」单选项,不影响其他功能。
        """
        if self.closing or "devices" in self.jobs:
            return
        self._run_task(
            "devices", self._query_audio_devices, self._devices_ready,
            "正在枚举音频设备", announce=False,
        )

    def _query_audio_devices(self) -> dict[str, Any]:
        return {
            "input": list_audio_devices("input"),
            "output": list_audio_devices("output"),
        }

    def _devices_ready(self, result: dict[str, Any]) -> None:
        if self.closing:
            return
        self._input_devices = list(result.get("input") or [])
        self._output_devices = list(result.get("output") or [])
        self._fill_device_combo(
            self.mic_combo, self._input_devices,
            getattr(voice_loop, "_INPUT_DEVICE", None))
        self._fill_device_combo(
            self.speaker_combo, self._output_devices,
            getattr(voice_loop, "_OUTPUT_DEVICE", None))

    @staticmethod
    def _fill_device_combo(combo: QComboBox, devices: list[dict[str, Any]],
                           current: Any) -> None:
        """重建下拉框条目并选中当前生效设备;不触发切换信号。"""
        combo.blockSignals(True)
        try:
            combo.clear()
            combo.addItem("系统默认", None)
            for device in devices:
                combo.addItem(_short_device_name(device["name"]), device["index"])
            selected = match_device_index(devices, current)
            if selected is None:
                combo.setCurrentIndex(0)
            else:
                position = combo.findData(selected)
                combo.setCurrentIndex(position if position >= 0 else 0)
        finally:
            combo.blockSignals(False)

    def _apply_mic_choice(self, index: int) -> None:
        if index < 0 or self.closing:
            return
        self._mic_choice_touched = True
        device_index = self.mic_combo.itemData(index)
        device_name = next(
            (d["name"] for d in self._input_devices if d["index"] == device_index),
            None)
        voice_loop._INPUT_DEVICE = device_index
        saved = write_device_choice_to_config(
            str(self.config_path), "asr",
            "input_device", "input_device_name", device_name)
        self.mic_combo.setToolTip(
            "麦克风已切换，下一次录音生效。"
            if saved else
            "麦克风已切换(仅本次会话)；写回 config.yaml 失败。")

    def _apply_speaker_choice(self, index: int) -> None:
        if index < 0 or self.closing:
            return
        self._speaker_choice_touched = True
        device_index = self.speaker_combo.itemData(index)
        device_name = next(
            (d["name"] for d in self._output_devices if d["index"] == device_index),
            None)
        voice_loop._OUTPUT_DEVICE = device_index
        saved = write_device_choice_to_config(
            str(self.config_path), "tts",
            "output_device", "output_device_name", device_name)
        self.speaker_combo.setToolTip(
            "扬声器已切换，下一次播报生效。"
            if saved else
            "扬声器已切换(仅本次会话)；写回 config.yaml 失败。")

    def _start_services(self) -> None:
        try:
            load_lexicon(str(self.config_path))
        except Exception as exc:
            self._show_error("词表加载失败：%s" % exc)
        # 无论哪种运行形态都先枚举一次音频设备(扬声器选择不依赖 ASR)。
        self.refresh_audio_devices()
        if not self.offline:
            self.reconnect_bridge()
        else:
            self.connection_detail.setText("离线界面模式：未启动 Bridge 连接")
        asr_disabled = os.environ.get("IVSO_ASR_DISABLED") == "1"
        if not self.no_asr and not self.offline and not asr_disabled:
            self._run_task("audio", self._init_audio, self._audio_ready, "ASR / TTS 初始化中")
        elif not self.offline:
            self._run_task("audio", self._init_tts_only, self._tts_only_ready, "TTS 初始化中")
            _set_text(self.asr_badge, "ASR 外置 · 首包未内置" if asr_disabled else "ASR 已跳过")
        else:
            _set_text(self.asr_badge, "ASR 已跳过")
            self.asr_badge.setStyleSheet(
                "background:#172334;border:1px solid #34465b;border-radius:7px;padding:7px 10px;color:#8da2b5;"
            )

    def _run_task(
        self,
        key: str,
        function: Callable[[], Any],
        on_result: Callable[[Any], None],
        busy_text: str,
        *,
        announce: bool = True,
    ) -> bool:
        if self.closing or key in self.jobs:
            return False
        task = Task(function)
        self.jobs[key] = task
        task.signals.result.connect(on_result)
        task.signals.error.connect(lambda message, name=key: self._task_error(name, message))
        task.signals.finished.connect(lambda name=key: self._task_finished(name))
        if announce:
            _set_text(self.process_badge, busy_text)
            self.process_badge.setStyleSheet(
                "background:#2b2415;border:1px solid #685225;border-radius:7px;padding:7px 10px;color:#f1cf83;"
            )
        self._update_buttons()
        task_pool = self.asr_pool if key in ("audio", "ptt") else self.pool
        task_pool.start(task)
        return True

    def _task_finished(self, key: str) -> None:
        if self.closing:
            return
        self.jobs.pop(key, None)
        if key == "ptt":
            self._ptt_stop_event = None
        if not self.jobs or all(name == "refresh" for name in self.jobs):
            _set_text(self.process_badge, "系统就绪")
            self.process_badge.setStyleSheet(
                "background:#102a21;border:1px solid #245d43;border-radius:7px;padding:7px 10px;color:#9ce8be;"
            )
        self._update_buttons()

    def _task_error(self, key: str, message: str) -> None:
        if self.closing:
            return
        if key == "audio":
            self.asr_ready = False
            _set_text(self.asr_badge, "ASR 不可用")
            self.asr_badge.setToolTip(message)
        elif key in ("connect", "refresh"):
            self.session.state_error = message
            if key == "connect":
                self.session.connected = False
        self._show_error(message)
        self._render_connection()

    def _init_audio(self) -> dict[str, Any]:
        tts_ready = init_tts(background=True, config_path=str(self.config_path))
        init_asr(str(self.config_path))
        return {"tts": bool(tts_ready), "asr": True}

    def _init_tts_only(self) -> dict[str, Any]:
        return {"tts": bool(init_tts(background=True, config_path=str(self.config_path))), "asr": False}

    def _tts_only_ready(self, result: dict[str, Any]) -> None:
        if self.closing:
            return
        self.tts_ready = bool(result.get("tts"))
        self.asr_ready = False
        self.ptt_button.setText("语音输入不可用（当前包未内置 ASR）")
        self.ptt_button.setToolTip("当前是 Qt/Bridge 控制包；需要构建完整 ASR 包后才能使用 PTT。")
        suffix = "TTS 就绪" if self.tts_ready else "文字反馈"
        _set_text(self.asr_badge, "ASR 外置 · %s" % suffix)
        self.asr_badge.setStyleSheet(
            "background:#172334;border:1px solid #34465b;border-radius:7px;padding:7px 10px;color:#8da2b5;"
        )
        self._update_buttons()

    def _audio_ready(self, result: dict[str, Any]) -> None:
        if self.closing:
            return
        self.tts_ready = bool(result.get("tts"))
        self.asr_ready = bool(result.get("asr"))
        if self.asr_ready:
            self.ptt_button.setText("按下开始说话")
            self.ptt_button.setToolTip(
                "\u7b2c\u4e00\u6b21\u70b9\u51fb\u5f00\u59cb\uff1b\u7b2c\u4e8c\u6b21\u70b9\u51fb\u624b\u52a8\u7ed3\u675f\uff1b"
                "\u8bf4\u5b8c\u540e\u8fde\u7eed\u9759\u97f3 %.1f \u79d2\u81ea\u52a8\u7ed3\u675f\uff1b"
                "\u672a\u68c0\u6d4b\u5230\u8bb2\u8bdd %.0f \u79d2\u81ea\u52a8\u7ed3\u675f"
                % (self._ptt_silence_seconds, self._ptt_no_speech_timeout_seconds)
            )
        _set_text(self.asr_badge, "ASR 已配置 · TTS %s" % ("就绪" if self.tts_ready else "文字模式"))
        self.asr_badge.setStyleSheet(
            "background:#102a21;border:1px solid #245d43;border-radius:7px;padding:7px 10px;color:#9ce8be;"
        )
        # init_asr/init_tts 会按 config 重设全局设备变量;若用户在初始化
        # 期间改过下拉框,以界面当前选择为准(它已同步写回 config)。
        if self._mic_choice_touched:
            voice_loop._INPUT_DEVICE = self.mic_combo.currentData()
        if self._speaker_choice_touched:
            voice_loop._OUTPUT_DEVICE = self.speaker_combo.currentData()
        # 设备列表就绪后让下拉框反映真实生效的设备(ASR resolve 结果)。
        if self._input_devices or self._output_devices:
            self._devices_ready({
                "input": self._input_devices, "output": self._output_devices})
        self._update_buttons()

    def reconnect_bridge(self) -> None:
        self._run_task("connect", self._connect_bridge, self._state_ready, "正在连接 Bridge")

    def _connect_bridge(self) -> dict[str, Any]:
        self.session.stop()
        self.session.start()
        return self._collect_state()

    def refresh_state(self) -> None:
        if self.offline or not self.session.connected:
            return
        if any(key in self.jobs for key in ("connect", "action", "ptt", "refresh")):
            return
        self._run_task(
            "refresh", self._collect_state, self._state_ready,
            "同步设备状态", announce=False,
        )

    def _collect_state(self) -> dict[str, Any]:
        with self.session.lock:
            snapshot = self.session.last_snapshot
            state_error = None
            if self.session.operator is not None:
                self.session.operator.expire_pending()
            try:
                if self.session.connected:
                    snapshot = self.session.client.snapshot()
                    self.session.last_snapshot = snapshot
            except Exception as exc:
                state_error = str(exc)
                self.session.state_error = state_error
            else:
                self.session.state_error = None
            try:
                has_control = bool(self.session.connected and self.session.client.has_control())
                lease_ms = self.session.client.lease_remaining_ms() if has_control else None
            except Exception as exc:
                has_control = False
                lease_ms = None
                state_error = state_error or str(exc)
            records = list(self.session.operator.records) if self.session.operator else []
            if not self.session.connected:
                state_error = state_error or self.session.error or "Bridge 未连接"
            return {
                "snapshot": snapshot,
                "state_error": state_error,
                "connected": bool(self.session.connected),
                "has_control": has_control,
                "lease_ms": lease_ms,
                "record": records[-1] if records else self.last_record,
                "records": records,
            }

    def _state_ready(self, payload: dict[str, Any]) -> None:
        if self.closing:
            return
        self._render_snapshot(payload.get("snapshot"))
        self._render_connection(payload)
        record = payload.get("record")
        records = payload.get("records") or []
        if record is not None and record is not self.last_record:
            self._render_record(record)
        self._render_pending()
        self._render_history(records)
        self._update_buttons()

    # --------------------------------------------------------------- actions

    def handle_text(self) -> None:
        text = self.text_input.toPlainText().strip()
        if not text:
            self._show_error("请输入指令文本")
            return
        self.dispatch_text(text)

    def dispatch_text(self, text: str, confidence: float = 1.0) -> None:
        self._run_task(
            "action",
            lambda: self._dispatch(text, confidence),
            self._action_ready,
            "正在进行安全决策",
        )

    def _dispatch(self, text: str, confidence: float) -> dict[str, Any]:
        with self.session.lock:
            if not self.session.connected or self.session.operator is None:
                record = _error_record("Bridge 未连接，已保持零写入", text)
                self.last_record = record
                return {
                    "record": record,
                    "records": [],
                    "snapshot": self.session.last_snapshot,
                    "connected": False,
                    "has_control": False,
                    "lease_ms": None,
                    "state_error": self.session.error or "Bridge 未连接",
                }
            try:
                self.session.operator.handle(text.strip(), _normalise_confidence(confidence))
                record = self.session.operator.records[-1]
            except Exception as exc:
                written = bool(getattr(self.session.client, "command_write_count", 0))
                record = _error_record("处理异常：%s" % exc, text)
                record["opcua"]["written"] = written
                self.session.operator.records.append(record)
        payload = self._collect_state()
        payload["record"] = record
        return payload

    def _action_ready(self, payload: dict[str, Any]) -> None:
        if self.closing:
            return
        if isinstance(payload, dict) and payload.get("no_speech"):
            # PTT 未检出语音：按需求不反馈任何状态，界面保持原状
            return
        self._state_ready(payload)
        self.text_input.clear()

    def handle_ptt(self) -> None:
        if "ptt" in self.jobs:
            if self._ptt_stop_event is not None:
                self._ptt_stop_event.set()
            self.ptt_button.setText("正在结束录音…")
            self.ptt_button.setEnabled(False)
            _set_text(self.process_badge, "正在结束录音 / 识别")
            return
        if not self.asr_ready:
            self._show_error("ASR 尚未就绪，请等待模型加载完成或检查模型依赖")
            return
        self._ptt_stop_event = threading.Event()
        started = self._run_task(
            "ptt",
            lambda: self._listen_and_dispatch(self._ptt_stop_event),
            self._action_ready,
            "正在聆听（再次点击结束录音）",
        )
        if not started:
            self._ptt_stop_event = None

    def _read_asr_config(self) -> dict[str, Any]:
        try:
            with self.config_path.open("r", encoding="utf-8") as handle:
                return (yaml.safe_load(handle) or {}).get("asr", {}) or {}
        except Exception:
            return {}

    def _listen_and_dispatch(self, stop_event: threading.Event | None = None) -> dict[str, Any]:
        from industrial_asr.voice_operator import voice_loop

        if voice_loop._ASR is None:
            raise RuntimeError("ASR 未初始化")
        # Hybrid PTT behavior:
        # 1) first click starts; 2) second click manually finalizes;
        # 3) after speech, 1.2s silence auto-finalizes;
        # 4) no speech for the configured timeout auto-finalizes safely.
        audio = voice_loop._record_utterance(
            input_device=voice_loop._INPUT_DEVICE,
            stop_event=stop_event,
            silence_seconds=self._ptt_silence_seconds,
            speech_start_timeout_seconds=self._ptt_no_speech_timeout_seconds,
        )
        if audio is None:
            # 未检出有效语音：不进入 ASR/意图/决策路径，也不产生决策记录
            # 或界面反馈——没有转录到有效信息，不应显示为异常，也不应
            # 伪造一条零写入记录。界面保持上一次状态；按钮与状态徽章由
            # _task_finished 自动恢复为「系统就绪」。
            print("[PTT] no speech captured; no ASR/dispatch", flush=True)
            return {"no_speech": True}
        print("[PTT] recording finalized: samples=%d" % len(audio), flush=True)
        print("[PTT] ASR start", flush=True)
        result = voice_loop._ASR.transcribe_array(audio)
        # Keep the deployment default language=zh for Chinese/noise robustness,
        # but retry only unparsed utterances with language=en. This is the
        # correct fix for English phoneme deletion; an asr_homophones map
        # cannot reconstruct audio that was never decoded.
        asr_conf = self._read_asr_config()
        english_fallback = bool(asr_conf.get("english_fallback", True))
        fallback_language = str(asr_conf.get("english_fallback_language", "en") or "en").strip().lower()
        if fallback_language not in ("en", "auto"):
            fallback_language = "en"
        if english_fallback:
            zh_intent = voice_loop.parse_intent(result.text)
            if zh_intent.get("command") is None:
                try:
                    english_result = voice_loop._ASR.transcribe_array_with_language(audio, fallback_language)
                    english_intent = voice_loop.parse_intent(english_result.text)
                    selected_result, selected_intent = _select_language_fallback(
                        result, zh_intent, english_result, english_intent)
                    if selected_result is not result:
                        print("[PTT] language fallback selected (%s): %s" % (
                            fallback_language, english_result.text), flush=True)
                        result = selected_result
                except Exception as exc:
                    print("[PTT] language fallback skipped: %s" % exc, flush=True)
        print("[PTT] ASR done: %s" % result.text, flush=True)
        print("[PTT] dispatch start", flush=True)
        payload = self._dispatch(result.text, result.logprob_mean)
        print("[PTT] dispatch done", flush=True)
        return payload

    # ---------------------------------------------------------------- render

    def _render_connection(self, payload: dict[str, Any] | None = None) -> None:
        payload = payload or {}
        connected = bool(payload.get("connected", self.session.connected))
        error = payload.get("state_error", self.session.state_error or self.session.error)
        has_control = bool(payload.get("has_control", False))
        lease_ms = payload.get("lease_ms")

        if connected and error:
            _set_text(self.bridge_badge, "●  Bridge 状态异常")
            self.bridge_badge.setStyleSheet(
                "background:#2b2415;border:1px solid #685225;border-radius:7px;padding:7px 10px;color:#f1cf83;"
            )
            _set_text(self.connection_detail, "连接存在，但状态读取失败：%s" % error)
        elif connected:
            _set_text(self.bridge_badge, "●  Bridge 已连接")
            self.bridge_badge.setStyleSheet(
                "background:#102a21;border:1px solid #245d43;border-radius:7px;padding:7px 10px;color:#9ce8be;"
            )
            _set_text(self.connection_detail, "连接正常，状态数据正在实时同步")
        else:
            _set_text(self.bridge_badge, "●  Bridge 未连接")
            self.bridge_badge.setStyleSheet(
                "background:#321a22;border:1px solid #793244;border-radius:7px;padding:7px 10px;color:#ffc0c9;"
            )
            _set_text(self.connection_detail, str(error or "请启动仿真或真机 Bridge 后重新连接"))

        if has_control:
            seconds = "—" if lease_ms is None else "%.1fs" % (float(lease_ms) / 1000.0)
            _set_text(self.lease_badge, "控制租约有效 · %s" % seconds)
            self.lease_badge.setStyleSheet(
                "background:#102a21;border:1px solid #245d43;border-radius:7px;padding:7px 10px;color:#9ce8be;"
            )
        else:
            _set_text(self.lease_badge, "控制租约无效")
            self.lease_badge.setStyleSheet(
                "background:#321a22;border:1px solid #793244;border-radius:7px;padding:7px 10px;color:#ffc0c9;"
            )

    def _render_snapshot(self, snapshot: Any) -> None:
        if snapshot is None:
            _set_text(self.state_name, "离线")
            _set_text(self.state_health, "等待连接")
            self.actual_speed.set_value("—")
            self.target_speed.set_value("—")
            self.speed_bar.setValue(0)
            for metric in (
                self.estop_metric,
                self.door_metric,
                self.curtain_metric,
                self.alarm_metric,
                self.quality_metric,
                self.age_metric,
            ):
                metric.set_value("—")
            return

        _set_text(self.state_name, STATE_NAMES.get(snapshot.equipment_state, "未知(%s)" % snapshot.equipment_state))
        if snapshot.estop_active or snapshot.alarm:
            health, health_style = "需处理", "color:#ffc0c9;background:#321a22;"
        elif snapshot.running:
            health, health_style = "正常运行", "color:#9ce8be;background:#102a21;"
        else:
            health, health_style = "安全静止", "color:#b9cad8;background:#122433;"
        _set_text(self.state_health, health)
        style = health_style + "border-radius:8px;padding:5px 9px;font-weight:700;"
        if self.state_health.styleSheet() != style:
            self.state_health.setStyleSheet(style)

        actual = snapshot.speed_actual
        target = snapshot.speed_setpoint_active
        self.actual_speed.set_value("—" if actual is None else "%.0f%%" % actual)
        self.target_speed.set_value("—" if target is None else "%s%%" % target)
        speed_value = 0 if actual is None or not math.isfinite(float(actual)) else int(max(0, min(100, actual)))
        if self.speed_bar.value() != speed_value:
            self.speed_bar.setValue(speed_value)
        self.estop_metric.set_value("已触发" if snapshot.estop_active else "正常", "#ff6478" if snapshot.estop_active else "#9ce8be")
        self.door_metric.set_value("已关闭" if snapshot.door_closed else "未关闭", "#9ce8be" if snapshot.door_closed else "#ff6478")
        self.curtain_metric.set_value("畅通" if snapshot.light_curtain_clear else "被遮挡", "#9ce8be" if snapshot.light_curtain_clear else "#ff6478")
        self.alarm_metric.set_value("有报警" if snapshot.alarm else "无报警", "#ff6478" if snapshot.alarm else "#9ce8be")
        self.quality_metric.set_value("可信" if snapshot.data_trustworthy else "不可信", "#9ce8be" if snapshot.data_trustworthy else "#ff6478")
        age = getattr(snapshot, "data_age_ms", None)
        self.age_metric.set_value("—" if age is None else "%sms" % age)

    def _render_record(self, record: dict[str, Any] | None) -> None:
        self.last_record = record
        if record is None:
            return
        decision = record.get("decision", {})
        asr = record.get("asr", {})
        intent = record.get("intent", {})
        action = str(decision.get("action") or "异常")
        color, title = ACTION_STYLES.get(action, ("#8fa5b7", action))
        _set_text(self.decision_action, title)
        self.decision_action.setStyleSheet("color:%s;" % color)
        _set_text(self.decision_reason, decision.get("reason") or "未提供原因")
        _set_text(self.transcript, asr.get("text") or "未识别到有效语音")
        confidence = int(round(_normalise_confidence(asr.get("confidence")) * 100))
        _set_text(self.confidence_text, "CONFIDENCE %d%%" % confidence)
        if self.confidence_bar.value() != confidence:
            self.confidence_bar.setValue(confidence)
        command = intent.get("command")
        command_text = "—" if not command else "%s · %s" % (COMMAND_NAMES.get(command, command), command)
        self.command_metric.set_value(command_text)
        self.params_metric.set_value(_format_params(intent.get("params") or {}))
        self.risk_metric.set_value(decision.get("risk_level") or "—")
        _set_text(self.feedback_label, record.get("feedback") or "无语音反馈")
        written = bool(record.get("opcua", {}).get("written"))
        if written:
            self.write_indicator.setObjectName("writeFired")
            _set_text(self.write_indicator, "●  本轮发生控制写入")
        else:
            self.write_indicator.setObjectName("writeSafe")
            _set_text(self.write_indicator, "●  本轮保持零写入")
        self.write_indicator.style().unpolish(self.write_indicator)
        self.write_indicator.style().polish(self.write_indicator)
        self._render_pending()

    def _render_pending(self) -> None:
        operator = self.session.operator
        pending = getattr(operator, "pending", None) if operator else None
        if not pending:
            self.pending_label.hide()
            self.confirm_button.setEnabled(False)
            self.cancel_button.setEnabled(False)
            return
        import time

        remaining = max(0, int(math.ceil(
            operator.confirmation_timeout_s - (time.time() - pending.get("created_at", time.time()))
        )))
        command = pending.get("command")
        text = "高风险操作等待确认 · %d 秒\n%s（%s）" % (
            remaining,
            COMMAND_NAMES.get(command, command or "未知命令"),
            _format_params(pending.get("params") or {}),
        )
        _set_text(self.pending_label, text)
        self.pending_label.show()
        busy = any(key in self.jobs for key in ("action", "ptt", "connect"))
        self.confirm_button.setEnabled(not busy)
        self.cancel_button.setEnabled(not busy)

    def _render_history(self, records: list[dict[str, Any]]) -> None:
        if len(records) == self.last_history_size:
            return
        self.last_history_size = len(records)
        visible = list(reversed(records[-100:]))
        self.history_table.setUpdatesEnabled(False)
        try:
            self.history_table.setRowCount(len(visible))
            for row, record in enumerate(visible):
                decision = record.get("decision", {})
                intent = record.get("intent", {})
                values = (
                    record.get("timestamp", ""),
                    record.get("asr", {}).get("text", ""),
                    decision.get("action", ""),
                    COMMAND_NAMES.get(intent.get("command"), intent.get("command") or ""),
                    decision.get("reason", ""),
                    "是" if record.get("opcua", {}).get("written") else "否",
                )
                for column, value in enumerate(values):
                    item = QTableWidgetItem(str(value))
                    if column == 5:
                        item.setForeground(QColor("#ff6478" if value == "是" else "#8fdcaf"))
                    self.history_table.setItem(row, column, item)
        finally:
            self.history_table.setUpdatesEnabled(True)

        invalid = [
            record
            for record in records
            if record.get("decision", {}).get("action") in ("拒绝", "重说", "确认", "问答")
            and record.get("opcua", {}).get("written")
        ]
        if invalid:
            _set_text(self.audit_summary, "自查未通过 · %d 条非执行决策发生控制写入" % len(invalid))
            self.audit_summary.setStyleSheet(
                "color:#ffc0c9;background:#321a22;border:1px solid #793244;border-radius:7px;padding:7px 10px;"
            )
        else:
            _set_text(self.audit_summary, "自查通过 · %d 条决策中，所有非执行分支均保持零写入" % len(records))
            self.audit_summary.setStyleSheet(
                "color:#9ce8be;background:#102a21;border:1px solid #245d43;border-radius:7px;padding:7px 10px;"
            )

    def _update_buttons(self) -> None:
        ptt_active = "ptt" in self.jobs
        action_busy = any(key in self.jobs for key in ("action", "ptt", "connect"))
        non_ptt_busy = any(key in self.jobs for key in ("action", "connect"))
        stop_requested = bool(
            self._ptt_stop_event is not None and self._ptt_stop_event.is_set()
        )
        self.submit_button.setEnabled(not action_busy)
        self.ptt_button.setEnabled(
            self.asr_ready and not non_ptt_busy and not stop_requested
        )
        if self.asr_ready:
            if ptt_active:
                self.ptt_button.setText("正在结束录音…" if stop_requested else "结束录音")
            else:
                self.ptt_button.setText("按下开始说话")
        self.reconnect_button.setEnabled("connect" not in self.jobs and not action_busy)
        self._render_pending()

    def _fill_example(self, text: str) -> None:
        self.text_input.setPlainText(text)
        self.text_input.setFocus()

    def _show_error(self, message: str) -> None:
        record = _error_record(message)
        self._render_record(record)

    # --------------------------------------------------------------- cleanup

    def keyPressEvent(self, event) -> None:  # noqa: N802 - Qt API
        """全屏快捷键:F11 切换全屏/窗口,ESC 退出全屏回最大化窗口。

        全屏模式没有标题栏,必须提供明显的回退手段(决赛现场要在程序与
        PPT 之间切换)。ESC 只退出全屏,不退出程序,避免误触中断演示。
        ESC 直接落到最大化而不是普通窗口:与随后点右上角最大化按钮的
        状态一致,不会再触发一次几何跳变(2026-09-11 现场反馈:全屏
        正常,ESC 回普通窗口后再点最大化会出现控件重叠)。
        """
        from PySide6.QtGui import QKeySequence

        if event.matches(QKeySequence.StandardKey.FullScreen) or \
                event.key() == Qt.Key.Key_F11:
            if self.isFullScreen():
                self.showMaximized()
            else:
                self.showFullScreen()
            event.accept()
            return
        if event.key() == Qt.Key.Key_Escape and self.isFullScreen():
            self.showMaximized()
            event.accept()
            return
        super().keyPressEvent(event)

    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: N802 - Qt API
        if self.closing:
            event.accept()
            return
        self.closing = True
        if self._ptt_stop_event is not None:
            self._ptt_stop_event.set()
        self.refresh_timer.stop()
        self.pool.clear()
        self.asr_pool.clear()
        # Allow the InputStream and any in-flight CUDA call to leave the
        # dedicated ASR worker before Qt destroys the window.
        self.asr_pool.waitForDone(3000)
        self.pool.waitForDone(3000)
        try:
            self.session.stop()
        finally:
            shutdown_tts(timeout=0.3)
            # ASR sidecar(remote 模式)随主程序正常退出;本地模式为空操作。
            try:
                voice_loop.shutdown_asr()
            except Exception as exc:
                print("[ASR] shutdown warning: %s" % exc, flush=True)
        event.accept()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=APP_NAME)
    parser.add_argument("--config", type=Path, default=None, help="外置 config.yaml 路径")
    parser.add_argument("--offline", action="store_true", help="只预览界面，不连接 Bridge/ASR")
    parser.add_argument("--no-asr", action="store_true", help="不初始化 ASR，仅使用文本演示")
    parser.add_argument("--smoke-test", action="store_true", help="离屏启动后自动退出，供打包验证")
    parser.add_argument("--screenshot", type=Path, default=None, help="离屏保存界面截图后退出")
    parser.add_argument("--runtime-check", action="store_true", help="验证 ASR 运行库可导入后退出")
    return parser


def main(argv: list[str] | None = None) -> int:
    _startup_trace("main entered")
    args = build_parser().parse_args(argv)
    _startup_trace("arguments parsed")
    if args.smoke_test or args.screenshot:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        args.offline = True
        args.no_asr = True
    config_path = (args.config or default_config_path()).resolve()
    _startup_trace("config resolved: %s" % config_path)
    if not config_path.exists():
        raise FileNotFoundError("找不到配置文件：%s" % config_path)
    if args.runtime_check:
        load_lexicon(str(config_path))
        init_asr(str(config_path))
        # remote 模式下 init_asr 会拉起 sidecar,自检完应一并关闭。
        voice_loop.shutdown_asr()
        return 0

    _startup_trace("creating QApplication")
    app = QApplication(sys.argv[:1])
    _startup_trace("QApplication created")
    app.setApplicationName(APP_NAME)
    app.setApplicationVersion(APP_VERSION)
    app.setWindowIcon(app_icon())
    _startup_trace("creating MainWindow")
    window = MainWindow(config_path, offline=args.offline, no_asr=args.no_asr)
    _startup_trace("MainWindow created")
    # 异常退出路径兜底:未捕获异常/SystemExit 退出时也停掉自有的 ASR
    # sidecar(幂等;closeEvent 正常路径已调用过则无事可做)。
    atexit.register(voice_loop.shutdown_asr)
    if args.smoke_test or args.screenshot:
        # 离屏验证/截图保持普通窗口,不受平台默认屏幕尺寸影响。
        window.show()
    else:
        # 决赛要求:画面全屏显示。界面为布局自适应,任意分辨率下自动铺满。
        window.showFullScreen()
    _startup_trace("window shown")

    def close_and_quit() -> None:
        _startup_trace("closing window")
        window.close()
        QTimer.singleShot(0, app.quit)

    if args.screenshot:
        screenshot_path = args.screenshot.resolve()

        def save_screenshot() -> None:
            screenshot_path.parent.mkdir(parents=True, exist_ok=True)
            window.grab().save(str(screenshot_path), "PNG")
            close_and_quit()

        QTimer.singleShot(800, save_screenshot)
    elif args.smoke_test:
        QTimer.singleShot(800, close_and_quit)
    _startup_trace("entering event loop")
    exit_code = app.exec()
    _startup_trace("event loop returned: %s" % exit_code)
    if getattr(sys, "frozen", False):
        # 冻结 exe 的退出加固:closeEvent 清理链(线程池等待/会话停止/
        # TTS 与 ASR sidecar 关闭)完成后强制结束进程,跳过解释器关闭
        # 阶段——QThreadPool 线程或 native 句柄可能让 python 进程挂着
        # 不退,导致交付包目录无法改名(2026-09-11 决赛验收要求)。
        try:
            sys.stdout.flush()
            sys.stderr.flush()
        except Exception:
            pass
        os._exit(int(exit_code))
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
