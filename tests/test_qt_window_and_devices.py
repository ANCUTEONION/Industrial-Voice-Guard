# -*- coding: utf-8 -*-
"""决赛三项可用性修复的回归测试(2026-09-11 现场反馈)。

1. 全屏→ESC→最大化不再出现控件重叠:中央区改为 QScrollArea 兜底,
   ESC 退出全屏直接落到最大化状态(与随后点右上角最大化一致);
2. 麦克风/扬声器可在「操作员输入」卡片中选择:后台枚举设备、
   切换即时生效(voice_loop 全局变量)并写回 config.yaml;
3. 设备匹配/写回的纯函数行为。
"""
import os
import shutil
import sys
from pathlib import Path

import pytest
import yaml

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# 注意导入顺序必须与真实应用入口(qt_ui)一致：先导入 qt_ui，
# 让其预载 sentencepiece/torch 再加载 PySide6；voice_loop 的依赖链
# （sounddevice/numpy 等 DLL）若先加载会导致 sentencepiece 崩溃。
from industrial_asr.voice_operator import qt_ui  # noqa: E402
from industrial_asr.voice_operator import voice_loop  # noqa: E402

_CONFIG = REPO_ROOT / "industrial_asr" / "voice_operator" / "config.yaml"


def _make_window(tmp_path, *, no_asr=True):
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    config = tmp_path / "config.yaml"
    shutil.copy(_CONFIG, config)
    window = qt_ui.MainWindow(config, offline=True, no_asr=no_asr)
    return app, window


def _dispose(app, window):
    window.closing = True
    window.deleteLater()
    app.processEvents()


# -- 问题 1: 全屏退出与布局兜底 ------------------------------------------------


def test_central_widget_is_scroll_area(tmp_path):
    """中央区包在 QScrollArea 里:小屏/最大化高度不足时出滚动条而不是重叠。"""
    from PySide6.QtWidgets import QScrollArea
    from PySide6.QtCore import Qt

    app, window = _make_window(tmp_path)
    try:
        central = window.centralWidget()
        assert isinstance(central, QScrollArea)
        assert central.widgetResizable()
        # 横向永远铺满(不允许横向滚动),只有纵向兜底
        assert central.horizontalScrollBarPolicy() == \
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        assert central.widget() is not None
    finally:
        _dispose(app, window)


def test_escape_exits_fullscreen_to_maximized(tmp_path):
    """ESC 退出全屏直接落到最大化——与用户随后点右上角最大化按钮的结果
    一致,不再经历一次「普通小窗口」几何跳变(重叠问题的触发路径)。"""
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    app, window = _make_window(tmp_path)
    try:
        window.showFullScreen()
        app.processEvents()
        assert window.isFullScreen()
        QTest.keyClick(window, Qt.Key.Key_Escape)
        app.processEvents()
        assert not window.isFullScreen()
        assert window.isMaximized()
    finally:
        window.close()
        _dispose(app, window)


def test_f11_toggles_fullscreen_and_back_to_maximized(tmp_path):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    app, window = _make_window(tmp_path)
    try:
        window.show()
        app.processEvents()
        QTest.keyClick(window, Qt.Key.Key_F11)
        app.processEvents()
        assert window.isFullScreen()
        # F11 再按一次:退出全屏也落到最大化(与 ESC 行为一致)
        QTest.keyClick(window, Qt.Key.Key_F11)
        app.processEvents()
        assert not window.isFullScreen()
        assert window.isMaximized()
    finally:
        window.close()
        _dispose(app, window)


# -- 问题 2: 设备选择 -----------------------------------------------------------


def test_device_combos_present_with_default(tmp_path):
    """麦克风/扬声器下拉框存在,首项为「系统默认」。"""
    app, window = _make_window(tmp_path)
    try:
        assert window.mic_combo is not None
        assert window.speaker_combo is not None
        assert window.mic_combo.itemText(0) == "系统默认"
        assert window.mic_combo.itemData(0) is None
        assert window.speaker_combo.itemData(0) is None
    finally:
        _dispose(app, window)


def test_fill_device_combo_selects_current_without_signal(tmp_path):
    """回填设备列表时按当前生效设备选中,且不触发切换写回。"""
    app, window = _make_window(tmp_path)
    try:
        devices = [
            {"index": 0, "name": "麦克风阵列 (Realtek Audio)"},
            {"index": 3, "name": "USB Audio Device"},
        ]
        window._fill_device_combo(window.mic_combo, devices, 3)
        assert window.mic_combo.count() == 3  # 系统默认 + 2 设备
        assert window.mic_combo.currentData() == 3
        assert window.mic_combo.currentText().startswith("USB Audio Device")
        # 回填(blockSignals)不得标记用户已选择/触发写回
        assert window._mic_choice_touched is False
        # 当前设备不在列表里(USB 拔掉) → 退回系统默认
        window._fill_device_combo(window.mic_combo, devices, 99)
        assert window.mic_combo.currentData() is None
        # 名称字符串(voice_loop resolve 的另一种返回形态)也能匹配
        window._fill_device_combo(
            window.mic_combo, devices, "usb audio device")
        assert window.mic_combo.currentData() == 3
    finally:
        _dispose(app, window)


def test_apply_mic_choice_updates_global_and_config(tmp_path):
    """用户切换麦克风:全局设备变量即时更新,且设备名写回 config。"""
    app, window = _make_window(tmp_path)
    original = voice_loop._INPUT_DEVICE
    try:
        window._input_devices = [
            {"index": 0, "name": "麦克风阵列 (Realtek Audio)"},
            {"index": 3, "name": "USB Audio Device"},
        ]
        window._fill_device_combo(
            window.mic_combo, window._input_devices, None)
        window.mic_combo.setCurrentIndex(2)  # 选 USB Audio Device

        assert voice_loop._INPUT_DEVICE == 3
        assert window._mic_choice_touched is True
        with open(window.config_path, "r", encoding="utf-8") as handle:
            config = yaml.safe_load(handle)
        asr_conf = config.get("asr") or {}
        assert asr_conf.get("input_device_name") == "USB Audio Device"
        # 索引字段必须清空:USB 插拔后索引漂移,名称才是稳定路由
        assert asr_conf.get("input_device") is None
        # 其余配置字段不被破坏
        assert asr_conf.get("confidence_threshold") is not None

        # 切回系统默认:写回 null
        window.mic_combo.setCurrentIndex(0)
        assert voice_loop._INPUT_DEVICE is None
        with open(window.config_path, "r", encoding="utf-8") as handle:
            config = yaml.safe_load(handle)
        assert (config.get("asr") or {}).get("input_device_name") is None
    finally:
        voice_loop._INPUT_DEVICE = original
        _dispose(app, window)


def test_apply_speaker_choice_updates_global_and_config(tmp_path):
    app, window = _make_window(tmp_path)
    original = voice_loop._OUTPUT_DEVICE
    try:
        window._output_devices = [
            {"index": 1, "name": "扬声器 (Realtek High Definition Audio)"},
            {"index": 5, "name": "USB PnP Sound Device"},
        ]
        window._fill_device_combo(
            window.speaker_combo, window._output_devices, None)
        window.speaker_combo.setCurrentIndex(2)

        assert voice_loop._OUTPUT_DEVICE == 5
        with open(window.config_path, "r", encoding="utf-8") as handle:
            config = yaml.safe_load(handle)
        tts_conf = config.get("tts") or {}
        assert tts_conf.get("output_device_name") == "USB PnP Sound Device"
        assert tts_conf.get("output_device") is None
    finally:
        voice_loop._OUTPUT_DEVICE = original
        _dispose(app, window)


def test_audio_ready_respects_user_choice_after_init(tmp_path):
    """ASR 初始化会按 config 重设全局设备;若用户在初始化期间改过下拉框,
    界面当前选择优先(它已同步写回 config,两者一致)。"""
    app, window = _make_window(tmp_path)
    original_in = voice_loop._INPUT_DEVICE
    original_out = voice_loop._OUTPUT_DEVICE
    try:
        window._input_devices = [{"index": 0, "name": "USB Mic"}]
        window._output_devices = [{"index": 1, "name": "USB Speaker"}]
        # 初始回填:旧全局值 7 不在设备列表 → 系统默认
        window._fill_device_combo(window.mic_combo, window._input_devices, 7)
        window._fill_device_combo(
            window.speaker_combo, window._output_devices, 8)
        # 用户在界面上选择具体设备(触发 _apply_*_choice:
        # touched=True、config 已写回、全局变量已指向该设备)
        window.mic_combo.setCurrentIndex(1)
        window.speaker_combo.setCurrentIndex(1)
        # 模拟后台 init_asr 按 config 旧值把全局变量覆盖回 7/8
        voice_loop._INPUT_DEVICE = 7
        voice_loop._OUTPUT_DEVICE = 8

        window._audio_ready({"tts": True, "asr": True})

        assert voice_loop._INPUT_DEVICE == 0
        assert voice_loop._OUTPUT_DEVICE == 1
    finally:
        voice_loop._INPUT_DEVICE = original_in
        voice_loop._OUTPUT_DEVICE = original_out
        _dispose(app, window)


def test_audio_ready_without_user_choice_keeps_init_result(tmp_path):
    """用户没动过下拉框:ASR resolve 的结果原样生效(不覆盖 config 默认)。"""
    app, window = _make_window(tmp_path)
    original_in = voice_loop._INPUT_DEVICE
    original_out = voice_loop._OUTPUT_DEVICE
    try:
        voice_loop._INPUT_DEVICE = 7
        voice_loop._OUTPUT_DEVICE = 8
        window._input_devices = [{"index": 0, "name": "USB Mic"}]
        window._output_devices = []

        window._audio_ready({"tts": True, "asr": True})

        assert voice_loop._INPUT_DEVICE == 7
        assert voice_loop._OUTPUT_DEVICE == 8
        # combo 反映真实生效设备(index=7 不在列表 → 系统默认)
        assert window.mic_combo.currentData() is None
    finally:
        voice_loop._INPUT_DEVICE = original_in
        voice_loop._OUTPUT_DEVICE = original_out
        _dispose(app, window)


# -- 设备辅助纯函数 -------------------------------------------------------------


def test_match_device_index():
    devices = [
        {"index": 0, "name": "麦克风阵列 (Realtek Audio)"},
        {"index": 3, "name": "USB Audio Device"},
    ]
    assert qt_ui.match_device_index(devices, None) is None
    assert qt_ui.match_device_index(devices, 3) == 3
    assert qt_ui.match_device_index(devices, 99) is None  # 索引不存在
    assert qt_ui.match_device_index(devices, "USB Audio Device".lower()) == 3
    assert qt_ui.match_device_index(devices, "realtek") == 0
    assert qt_ui.match_device_index(devices, "不存在的设备") is None
    assert qt_ui.match_device_index(devices, "") is None
    assert qt_ui.match_device_index(devices, True) is None  # bool 不当索引用
    assert qt_ui.match_device_index([], 3) is None


def test_short_device_name():
    assert qt_ui._short_device_name("USB Audio") == "USB Audio"
    long_name = "麦克风阵列 (Realtek(R) Audio) for Lenovo laptop"
    shortened = qt_ui._short_device_name(long_name, limit=22)
    assert len(shortened) == 22
    assert shortened.endswith("…")
    assert shortened[:-1] in long_name


def test_list_audio_devices_filters_by_direction(monkeypatch):
    """方向过滤 + 试开过滤 + 同名去重 + 映射条目剔除;枚举失败返回空列表。

    真实背景(2026-09-14 实测): WASAPI/WDM-KS 条目以 16kHz/22050Hz
    开流直接 PortAudioError,选了会录音失败,必须从下拉里滤掉。
    """
    fake_devices = [
        # 0: 「跟随系统默认」映射条目 -> 前缀过滤(界面已有「系统默认」)
        {"name": "Microsoft 声音映射器 - Input", "max_input_channels": 2, "max_output_channels": 0},
        # 1: 真实麦克风(MME 条目) -> 保留
        {"name": "麦克风阵列", "max_input_channels": 2, "max_output_channels": 0},
        # 2: 真实扬声器 -> 输出侧保留
        {"name": "扬声器", "max_input_channels": 0, "max_output_channels": 2},
        # 3: 与 1 同名的另一后端条目(如 DirectSound) -> 同名去重
        {"name": "麦克风阵列", "max_input_channels": 2, "max_output_channels": 0},
        # 4: 试开失败的条目(如 WASAPI 共享模式拒 16kHz) -> 剔除
        {"name": "坏条目(WASAPI)", "max_input_channels": 2, "max_output_channels": 2},
        # 5: 双向耳麦 -> 两侧都保留
        {"name": "耳麦(双向)", "max_input_channels": 1, "max_output_channels": 1},
    ]

    class _FakeStream:
        def __init__(self, ok: bool):
            if not ok:
                raise RuntimeError("PortAudioError: Invalid sample rate")

        def start(self):
            pass

        def stop(self):
            pass

        def close(self):
            pass

    class _FakeSD:
        OK_INPUT = {1, 3, 5}
        OK_OUTPUT = {2, 5}

        @staticmethod
        def query_devices():
            return fake_devices

        @staticmethod
        def InputStream(device=None, **_kw):
            return _FakeStream(device in _FakeSD.OK_INPUT)

        @staticmethod
        def OutputStream(device=None, **_kw):
            return _FakeStream(device in _FakeSD.OK_OUTPUT)

    monkeypatch.setitem(sys.modules, "sounddevice", _FakeSD)
    inputs = qt_ui.list_audio_devices("input")
    outputs = qt_ui.list_audio_devices("output")
    # 0 映射滤掉 / 3 同名去重 / 4 试开失败剔除
    assert [d["index"] for d in inputs] == [1, 5]
    assert [d["index"] for d in outputs] == [2, 5]

    class _BrokenSD:
        @staticmethod
        def query_devices():
            raise OSError("PortAudio not initialized")

    monkeypatch.setitem(sys.modules, "sounddevice", _BrokenSD)
    assert qt_ui.list_audio_devices("input") == []


def test_write_device_choice_roundtrip(tmp_path):
    config_path = tmp_path / "config.yaml"
    shutil.copy(_CONFIG, config_path)

    assert qt_ui.write_device_choice_to_config(
        config_path, "asr", "input_device", "input_device_name",
        "USB Audio Device") is True
    with open(config_path, "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    assert config["asr"]["input_device_name"] == "USB Audio Device"
    assert config["asr"]["input_device"] is None
    # 其它段落原样保留
    assert config["asr"]["confidence_threshold"] is not None
    assert "tts" in config

    # 写回 None(切回系统默认)
    assert qt_ui.write_device_choice_to_config(
        config_path, "tts", "output_device", "output_device_name", None) is True
    with open(config_path, "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    assert config["tts"]["output_device_name"] is None


def test_write_device_choice_bad_path_returns_false(tmp_path):
    assert qt_ui.write_device_choice_to_config(
        tmp_path / "missing" / "config.yaml",
        "asr", "input_device", "input_device_name", "x") is False


@pytest.mark.parametrize("kind", ["input", "output"])
def test_query_audio_devices_task_shape(tmp_path, kind, monkeypatch):
    """后台任务返回 {input: [...], output: [...]} 结构。"""
    app, window = _make_window(tmp_path)
    try:
        def fake_list(direction):
            return [{"index": 1, "name": "dev-%s" % direction}]

        monkeypatch.setattr(qt_ui, "list_audio_devices", fake_list)
        result = window._query_audio_devices()
        assert result == {
            "input": [{"index": 1, "name": "dev-input"}],
            "output": [{"index": 1, "name": "dev-output"}],
        }
    finally:
        _dispose(app, window)
