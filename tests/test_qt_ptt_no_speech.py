# -*- coding: utf-8 -*-
"""PTT 未检出语音时的界面行为回归测试。

场景：按住说话但全程静音（VAD 未检出人声）。
期望：不进入 ASR/决策路径、不产生决策记录或历史条目、
不显示异常（旧版曾显示乱码「??????????????」）、按钮自动恢复。
"""
import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# 注意导入顺序必须与真实应用入口(qt_ui)一致：先导入 qt_ui，
# 让其预载 sentencepiece/torch 再加载 PySide6；voice_loop 的依赖链
# （sounddevice/numpy 等 DLL）若先加载会导致 sentencepiece 崩溃。
from industrial_asr.voice_operator import qt_ui  # noqa: E402
from industrial_asr.voice_operator import voice_loop  # noqa: E402


def test_ptt_no_speech_keeps_ui_silent():
    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QApplication

    original_record = voice_loop._record_utterance
    original_asr = voice_loop._ASR
    # 未检出语音时 _ASR 仅做非空检查，不会被真正调用
    voice_loop._ASR = object()
    voice_loop._record_utterance = lambda **kwargs: None

    app = QApplication.instance() or QApplication([])
    config = REPO_ROOT / "industrial_asr" / "voice_operator" / "config.yaml"
    window = qt_ui.MainWindow(config, offline=True)
    try:
        window.asr_ready = True
        result = {}

        def start():
            result["before_action"] = window.decision_action.text()
            result["before_reason"] = window.decision_reason.text()
            result["before_transcript"] = window.transcript.text()
            result["before_rows"] = window.history_table.rowCount()
            window.handle_ptt()

        def check():
            try:
                # PTT 任务应已结束且按钮恢复
                assert "ptt" not in window.jobs
                assert window.ptt_button.isEnabled()
                assert window.ptt_button.text() == "按下开始说话"
                # 界面保持原状：无决策变化、无乱码问号、无历史条目
                assert window.decision_action.text() == result["before_action"]
                assert window.decision_reason.text() == result["before_reason"]
                assert window.transcript.text() == result["before_transcript"]
                assert "?" not in window.decision_reason.text()
                assert "？" not in window.decision_reason.text()
                assert window.history_table.rowCount() == result["before_rows"]
                result["ok"] = True
            finally:
                window.close()
                app.quit()

        QTimer.singleShot(100, start)
        QTimer.singleShot(1500, check)
        QTimer.singleShot(6000, app.quit)  # 硬性兜底，避免测试挂死
        app.exec()
        assert result.get("ok"), "静音 PTT 周期未按预期静默结束"
    finally:
        voice_loop._record_utterance = original_record
        voice_loop._ASR = original_asr


def test_close_event_is_idempotent():
    """Repeated close notifications do not repeat teardown or raise."""
    from PySide6.QtGui import QCloseEvent
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    config = REPO_ROOT / "industrial_asr" / "voice_operator" / "config.yaml"
    window = qt_ui.MainWindow(config, offline=True, no_asr=True)
    try:
        first = QCloseEvent()
        second = QCloseEvent()
        window.closeEvent(first)
        window.closeEvent(second)
        assert first.isAccepted()
        assert second.isAccepted()
        assert window.closing is True
    finally:
        window.deleteLater()
        app.processEvents()
        app.quit()
