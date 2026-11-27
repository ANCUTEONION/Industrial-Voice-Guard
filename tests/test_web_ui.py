"""Tests for web_ui (P3 Gradio 界面).

覆盖:
* 纯格式化函数(写入指示灯 / PLC 状态 / 决策 / 反馈 / 待确认 / 历史 / 自查 / 连接状态)
* _dispatch 集成:文本输入 -> VoiceOperator.handle -> 各界面组件新值
  - 执行(停止)-> 有命令写入 -> 指示灯红
  - 拒绝(否定句)-> 零写入 -> 指示灯绿(背景干扰测试的核心断言)
  - 重说(低置信度)-> 零写入 -> 指示灯绿
  - ★ 两轮确认流程:第一轮确认(零写入+pending)-> 第二轮执行(写入+记录补全)
* 写入指示灯布尔语义(是否触发命令,而非写入次数)
* 文本提交后清空输入框(handle_text 返回 8 个,末尾"")
* 零写入自查:拒绝/重说/确认/问答 决策不得有命令写入

不测真实 Gradio 渲染与麦克风(用 mock client)。
"""

from __future__ import annotations

import os
import threading
import time
import types

import pytest

from industrial_asr.voice_operator.ivso_client import StatusSnapshot
from industrial_asr.voice_operator.voice_loop import VoiceOperator, load_lexicon
from industrial_asr.voice_operator import web_ui

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_CONFIG = os.path.join(_REPO, "industrial_asr", "voice_operator", "config.yaml")


# -- 共享 fixture ----------------------------------------------------------

@pytest.fixture(scope="module", autouse=True)
def _lexicon():
    """加载真实词表,确保 INTENT_KEYWORDS 反映 config.yaml。"""
    load_lexicon(_CONFIG)


def _snap(**overrides):
    """构造状态快照,默认'运行中且安全'。"""
    values = {
        "IVSO/Bridge/BridgeState": 10,
        "IVSO/Bridge/SouthboundConnected": True,
        "IVSO/Bridge/SouthboundWatchdogOk": True,
        "IVSO/Bridge/SouthboundDataAgeMs": 0,
        "IVSO/Status/DataQuality": 2,
        "IVSO/Status/EquipmentState": 40,
        "IVSO/Status/Running": True,
        "IVSO/Status/ReadyToStart": False,
        "IVSO/Status/SpeedActual": 60.0,
        "IVSO/Status/SpeedSetpointActive": 60,
        "IVSO/Status/EStopActive": False,
        "IVSO/Status/DoorClosed": True,
        "IVSO/Status/LightCurtainClear": True,
        "IVSO/Status/DriveReady": True,
        "IVSO/Status/Alarm": False,
    }
    path_by_attr = {attr: path for attr, path in StatusSnapshot.FIELDS}
    for attr, val in overrides.items():
        values[path_by_attr[attr]] = val
    return StatusSnapshot(values)


class _FakeCaps:
    min_speed_percent = 10
    max_speed_percent = 100

    def supports(self, _cmd):
        return True


class _MockResult:
    request_id = 1

    def describe(self):
        return "操作已完成。"

    def to_dict(self):
        return {"command": "Stop", "code": 0}


class _MockAlarms:
    consistent = True
    active = False

    def items(self):
        return []


class _MockClient:
    """VoiceOperator.handle 用到的最小 mock client。

    send_command 记一次命令写入(供指示灯/自查判定)。
    requires_confirmation 对 ApplySpeed>=80% 返回确认,便于测两轮确认流程。
    """

    endpoint = "opc.tcp://127.0.0.1:4840"

    def __init__(self, snap):
        self._snap = snap
        self.capabilities = _FakeCaps()
        self.command_writes = []
        self.command_write_count = 0

    def reset_write_log(self):
        self.command_writes = []
        self.command_write_count = 0

    def snapshot(self):
        return self._snap

    def validate_params(self, _command, _params):
        return None

    def requires_confirmation(self, command, params, _snap):
        if command == "ApplySpeed" and params.get("SpeedSetpoint", 0) >= 80:
            return (True, "目标转速达高风险阈值")
        return (False, "")

    def read_alarms(self):
        return _MockAlarms()

    def send_command(self, command, _params, **_kw):
        self.command_writes.append(
            {"node": "IVSO/Commands/%s" % command, "value": True})
        self.command_write_count = len(self.command_writes)
        return _MockResult()


def _session(snap=None):
    """构造一个已连接的 SimpleNamespace 会话(接 mock client)。"""
    client = _MockClient(snap or _snap())
    return types.SimpleNamespace(
        connected=True,
        client=client,
        operator=VoiceOperator(client, log_path=None, threshold=0.75),
        error=None,
        lock=threading.RLock(),
        state_error=None,
        last_snapshot=snap,
    )


# -- 写入指示灯(布尔语义)--------------------------------------------------

def test_write_indicator_false_is_green():
    html = web_ui.format_write_indicator(False)
    assert "零写入" in html
    assert "ivso-light-green" in html


def test_write_indicator_true_is_red():
    html = web_ui.format_write_indicator(True)
    assert "已下发" in html
    assert "ivso-light-red" in html


# -- PLC 状态 --------------------------------------------------------------

def test_format_state_disconnected():
    md = web_ui.format_state(None)
    assert "未连接" in md


def test_format_state_running():
    md = web_ui.format_state(_snap())
    assert "运行中" in md
    assert "60%" in md  # 实际转速
    assert "未激活" in md  # 急停


# -- 决策 / 反馈 / 待确认 ---------------------------------------------------

def test_format_decision_none():
    assert "等待输入" in web_ui.format_decision(None)


def test_format_decision_record():
    record = {
        "asr": {"text": "启动电机", "confidence": 0.9},
        "intent": {"command": "Start", "params": {}},
        "decision": {"action": "执行", "reason": "全部安全条件满足", "risk_level": "R0/R1"},
    }
    md = web_ui.format_decision(record)
    assert "执行" in md
    assert "Start" in md
    assert "90.0" in md  # 置信度百分比


def test_format_feedback_none():
    assert "等待输入" in web_ui.format_feedback(None)


def test_format_feedback_record():
    md = web_ui.format_feedback({"feedback": "操作已完成。"})
    assert "操作已完成" in md


def test_format_pending_none():
    assert web_ui.format_pending(None) == ""


def test_format_pending_waiting():
    op = types.SimpleNamespace(
        pending={"command": "ApplySpeed", "params": {"SpeedSetpoint": 85}})
    md = web_ui.format_pending(op)
    assert "等待确认" in md
    assert "ApplySpeed" in md


# -- 连接状态 --------------------------------------------------------------

def test_format_status_connected():
    md = web_ui.format_status(_session())
    assert "已连接" in md


def test_format_status_disconnected():
    session = _session()
    session.connected = False
    session.error = "Bridge 未启动"
    md = web_ui.format_status(session)
    assert "未连接" in md


# -- 历史 / 自查 -----------------------------------------------------------

def test_format_history_newest_first():
    records = [
        {"timestamp": "t1", "asr": {"text": "a"}, "intent": {"command": "Start"},
         "decision": {"action": "执行", "reason": ""}, "opcua": {"written": True}},
        {"timestamp": "t2", "asr": {"text": "b"}, "intent": {"command": None},
         "decision": {"action": "重说", "reason": ""}, "opcua": {"written": False}},
    ]
    rows, headers = web_ui.format_history(records)
    assert headers == ["时间", "识别文本", "决策", "命令", "理由", "写入"]
    assert rows[0][0] == "t2"  # 最新在上
    assert rows[0][1] == "b"


def test_selfcheck_pass():
    records = [
        {"decision": {"action": "拒绝"}, "opcua": {"written": False}},
        {"decision": {"action": "重说"}, "opcua": {"written": False}},
    ]
    assert "自查通过" in web_ui.format_selfcheck(records)


def test_selfcheck_fail_on_reject_write():
    """拒绝决策发生写入 -> 自查未通过(红线)。"""
    records = [
        {"decision": {"action": "拒绝"}, "opcua": {"written": True}},
    ]
    assert "未通过" in web_ui.format_selfcheck(records)


# -- _dispatch 集成(核心:指示灯随决策变色)-------------------------------

def test_dispatch_returns_seven_outputs():
    session = _session()
    out = web_ui._dispatch(session, "停止", 1.0)
    assert len(out) == 7  # 决策/反馈/灯/pending/历史/自查/状态


def test_dispatch_execute_lights_red():
    """停止(运行中)-> 执行 -> 有命令写入 -> 指示灯红。"""
    session = _session()
    out = web_ui._dispatch(session, "停止", 1.0)
    assert "执行" in out[0]
    assert "已下发" in out[2]  # 红
    assert "零写入" not in out[2]


def test_dispatch_reject_zero_write_green():
    """否定句'不要启动' -> 拒绝 -> 零写入 -> 指示灯绿(背景干扰核心断言)。"""
    session = _session()
    out = web_ui._dispatch(session, "不要启动", 0.95)
    assert "拒绝" in out[0]
    assert "零写入" in out[2]  # 绿
    assert "已下发" not in out[2]
    # 自查通过:拒绝且零写入
    assert "自查通过" in out[5]


def test_dispatch_low_confidence_resay_green():
    """低置信度 -> 重说 -> 零写入 -> 指示灯绿。"""
    session = _session()
    out = web_ui._dispatch(session, "", 0.3)
    assert "重说" in out[0]
    assert "零写入" in out[2]
    assert "自查通过" in out[5]


def test_dispatch_disconnected_no_crash():
    """未连接时 _dispatch 不崩,返回错误提示 + 绿灯。"""
    session = _session()
    session.connected = False
    session.error = "Bridge 未启动"
    out = web_ui._dispatch(session, "停止", 1.0)
    assert "未连接" in out[6]  # 状态
    assert "零写入" in out[2]  # 绿(没写入)


# -- ★ 两轮确认流程(Fix 1 核心回归)--------------------------------------

def test_dispatch_confirm_then_execute():
    """两轮确认:第一轮确认(零写入+pending)-> 第二轮执行(写入+记录补全)。

    修复前:第二轮 records 不增加,out[0] 仍显示'确认',但灯变红 -> 矛盾。
    修复后:第二轮 records+1,out[0] 显示'执行',pending 清空。
    """
    session = _session()
    # 第一轮:把转速调到 85 -> 确认(确认前零写入,pending 挂起)
    out1 = web_ui._dispatch(session, "把转速调到 85", 1.0)
    assert "确认" in out1[0]
    assert "零写入" in out1[2]       # 灯绿(确认前不写)
    assert "等待确认" in out1[3]     # pending 卡显示
    assert session.operator.pending is not None

    # 第二轮:确认 -> 执行(有写入,历史与自查补全)
    out2 = web_ui._dispatch(session, "确认", 1.0)
    assert "执行" in out2[0]         # 决策卡显示执行(修复前仍是'确认')
    assert "已下发" in out2[2]       # 灯红
    assert "等待确认" not in out2[3]  # pending 清空
    assert session.operator.pending is None
    # 历史补全:两条记录,最新是执行且 written=True
    assert len(session.operator.records) == 2
    assert session.operator.records[-1]["decision"]["action"] == "执行"
    assert session.operator.records[-1]["opcua"]["written"] is True
    assert session.operator.records[-1]["intent"]["command"] == "ApplySpeed"
    assert session.operator.records[-1]["decision"]["risk_level"] == "R2"


def test_new_command_replaces_pending_confirmation():
    """等待确认时收到完整的新指令，应取消旧事务并处理新指令。"""
    session = _session()
    web_ui._dispatch(session, "把转速调到 85", 1.0)
    assert session.operator.pending is not None

    result = web_ui._dispatch(session, "停止", 1.0)

    assert session.operator.pending is None
    assert "执行" in result[0]
    assert session.operator.records[-1]["intent"]["command"] == "Stop"


# -- ASR 近音词纠正展示(复卫报警 -> 复位报警)---------------------------

def test_dispatch_homophone_display_and_audit():
    """「复卫报警」-> 意图 Reset 正确,界面/历史展示纠正后文本,审计保留原文。

    修复前:asr.text 存原始"复卫报警",界面与历史都显示错误文本,
    只有意图解析对了。
    """
    session = _session()
    out = web_ui._dispatch(session, "复卫报警", 1.0)

    record = session.operator.records[-1]
    # 意图正确
    assert record["intent"]["command"] == "Reset"
    # 展示纠正后文本
    assert record["asr"]["text"] == "复位报警"
    # 审计保留原始识别输出与纠正明细
    assert record["asr"]["raw_text"] == "复卫报警"
    assert {"from": "复卫", "to": "复位"} in [
        {"from": c["from"], "to": c["to"]} for c in record["intent"]["corrections"]
    ]
    # 决策卡片(界面)显示纠正后文本,不出现错误文本
    assert "复位报警" in out[0]
    assert "复卫" not in out[0]


def test_dispatch_no_homophone_keeps_record_format():
    """无近音纠正时 asr 记录不带 raw_text,与既有格式兼容。"""
    session = _session()
    web_ui._dispatch(session, "停止", 1.0)
    record = session.operator.records[-1]
    assert record["asr"]["text"] == "停止"
    assert "raw_text" not in record["asr"]
    assert record["intent"]["corrections"] == []


def test_periodic_refresh_expires_pending_and_audits():
    session = _session()
    session.operator.confirmation_timeout_s = 1.0
    web_ui._dispatch(session, "把转速调到 85", 1.0)
    session.operator.pending["created_at"] = time.time() - 2.0

    output = web_ui.refresh_periodic(session)

    assert len(output) == 8
    assert session.operator.pending is None
    assert session.operator.records[-1]["decision"]["action"] == "拒绝"
    assert session.operator.records[-1]["decision"]["reason"] == "确认已超时"
    assert session.operator.records[-1]["opcua"]["written"] is False


def test_periodic_refresh_skips_all_unchanged_components():
    session = _session()
    first = web_ui.refresh_periodic(session)
    second = web_ui.refresh_periodic(session)

    assert len(first) == 8
    assert all(value == {"__type__": "update"} for value in second)


def test_periodic_refresh_only_updates_changed_state():
    session = _session()
    web_ui.refresh_periodic(session)
    session.client._snap = _snap(speed_actual=61.0)

    output = web_ui.refresh_periodic(session)

    assert "61%" in output[0]
    assert all(value == {"__type__": "update"} for value in output[1:])


def test_dispatch_tts_failure_still_records(monkeypatch):
    class BrokenTTS:
        def say(self, _text):
            raise RuntimeError("SAPI unavailable")

    monkeypatch.setattr("industrial_asr.voice_operator.voice_loop._TTS", BrokenTTS())
    session = _session()

    result = web_ui._dispatch(session, "不要启动", 1.0)

    assert "拒绝" in result[0]
    assert len(session.operator.records) == 1
    assert session.operator.records[0]["decision"]["action"] == "拒绝"


def test_dispatch_command_error_not_reported_as_execute(monkeypatch):
    from industrial_asr.voice_operator.ivso_client import IvsoError

    session = _session()
    monkeypatch.setattr(
        session.client, "send_command",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(IvsoError("结果超时")),
    )

    result = web_ui._dispatch(session, "停止", 1.0)

    assert "异常" in result[0]
    assert "执行" not in result[0]
    assert session.operator.records[-1]["decision"]["action"] == "异常"


def test_dispatch_state_read_error_is_safe_reject(monkeypatch):
    session = _session()
    monkeypatch.setattr(
        session.client, "snapshot",
        lambda: (_ for _ in ()).throw(RuntimeError("Bridge disconnected")),
    )

    result = web_ui._dispatch(session, "启动", 1.0)

    assert "拒绝" in result[0]
    assert "零写入" in result[2]
    assert session.operator.records[-1]["opcua"]["written"] is False


def test_build_ui_smoke():
    demo = web_ui.build_ui(_session())
    assert demo is not None


# -- 文本输入清空 ----------------------------------------------------------

def test_handle_text_clears_input():
    """handle_text 返回 8 个值,末尾为空串(清空文本框)。"""
    session = _session()
    out = web_ui.handle_text(session, "停止")
    assert len(out) == 8
    assert out[7] == ""


def test_handle_text_empty_returns_error():
    session = _session()
    out = web_ui.handle_text(session, "")
    assert len(out) == 8
    assert out[7] == ""
    assert "请输入" in out[0]
