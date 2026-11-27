"""确认后重新回读系统状态节点的安全测试(05 接口速查表所有需确认指令)。

要求(2026-09-10):所有需要二次确认的指令,在收到「确认」后必须重新
回读一次系统状态节点,与挂起确认时的快照逐项对比;任一前提相关信号
变化则播报「确认期间设备状态发生了变化,本次操作已取消,请重新下达
指令。」并作废事务(零写入),而不是继续执行。

覆盖 05 速查表全部 7 类需确认指令:
  Start(反向启动) / ApplySpeed(>=80) / ApplyDirection(总是) /
  JogReverse(总是) / ApplySpeedDelta(结果>=80) / ApplyRamp(加速<1000
  或减速<500) / JogStart(反向或时长>1000ms)。

对比信号(与 voice_loop.handle_confirmation 保持一致):
  急停/安全门/光幕/驱动器就绪/报警/设备状态/运行/模式/方向/
  速度设定值/堵料/启动许可/数据可信。
"""

from __future__ import annotations

import os
import time
from types import SimpleNamespace

import pytest

from industrial_asr.voice_operator.ivso_client import IvsoClient, StatusSnapshot
from industrial_asr.voice_operator.voice_loop import VoiceOperator, load_lexicon

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_CONFIG = os.path.join(_REPO, "industrial_asr", "voice_operator", "config.yaml")

CANCEL_SPEECH = "确认期间设备状态发生了变化，本次操作已取消，请重新下达指令。"


@pytest.fixture(scope="module", autouse=True)
def _lexicon():
    load_lexicon(_CONFIG)


def _snap(**overrides):
    """构造快照。默认「运行中且安全」(运行中类命令的合法前置)。"""
    values = {
        "IVSO/Bridge/BridgeState": 10,
        "IVSO/Bridge/SouthboundConnected": True,
        "IVSO/Bridge/SouthboundWatchdogOk": True,
        "IVSO/Bridge/SouthboundDataAgeMs": 0,
        "IVSO/Status/DataQuality": 2,
        "IVSO/Status/EquipmentState": 40,
        "IVSO/Status/Running": True,
        "IVSO/Status/Mode": 0,
        "IVSO/Status/DirectionActual": 0,
        "IVSO/Status/SpeedActual": 60.0,
        "IVSO/Status/SpeedSetpointActive": 60,
        "IVSO/Status/ReadyToStart": False,
        "IVSO/Status/EStopActive": False,
        "IVSO/Status/DoorClosed": True,
        "IVSO/Status/LightCurtainClear": True,
        "IVSO/Status/DriveReady": True,
        "IVSO/Status/JamDetected": False,
        "IVSO/Status/Alarm": False,
    }
    path_by_attr = {attr: path for attr, path in StatusSnapshot.FIELDS}
    for attr, val in overrides.items():
        values[path_by_attr[attr]] = val
    return StatusSnapshot(values)


def _stopped_snap(**overrides):
    """「已停止且就绪」快照(启动/换向/点动类命令的合法前置)。"""
    overrides.setdefault("mode", 1)
    return _snap(
        equipment_state=10,
        running=False,
        speed_actual=0.0,
        speed_setpoint_active=10,
        ready_to_start=True,
        **overrides,
    )


def _jam_snap(**overrides):
    """「可逆堵料故障」快照(反向点动的合法前置)。"""
    return _stopped_snap(alarm=True, jam_detected=True, **overrides)


class _ConfirmClient:
    """snapshot() 依序弹出快照;参数校验与高风险判定委托真实
    IvsoClient 逻辑(不连 OPC UA);send_command 记录写入。"""

    def __init__(self, snaps):
        self._snaps = list(snaps)
        self._real = object.__new__(IvsoClient)
        self._real._capabilities = SimpleNamespace(confirm_speed_percent=80)
        self.capabilities = SimpleNamespace(confirm_speed_percent=80)
        self.capabilities.supports = lambda _cmd: True
        self.command_writes = []
        self.command_write_count = 0
        self._alarm_reset_permitted = True

    def snapshot(self):
        return self._snaps.pop(0)

    def read_alarms(self):
        snap = self._snaps[0] if self._snaps else None
        return SimpleNamespace(
            consistent=True,
            active=getattr(snap, "alarm", False),
            reset_permitted=self._alarm_reset_permitted,
        )

    def read(self, path):
        values = {"IVSO/Status/AccelerationTimeActiveMs": 800,
                  "IVSO/Status/DecelerationTimeActiveMs": 600}
        return values.get(path)

    def reset_write_log(self):
        self.command_writes = []
        self.command_write_count = 0

    def validate_params(self, command, params):
        return self._real.validate_params(command, params)

    def requires_confirmation(self, command, params, snapshot=None):
        return self._real.requires_confirmation(command, params, snapshot)

    def send_command(self, command, params, **kwargs):
        self.command_writes.append((command, params, kwargs))
        self.command_write_count = len(self.command_writes)
        result = SimpleNamespace(
            command=command, code=0, mechanical_outcome=1, origin=0,
            forwarded_to_plc=True, accepted=True, blocked_reason="",
            ok=True, request_id=1)
        result.describe = lambda: "%s已完成。" % command
        result.to_dict = lambda: {"command": command, "code": 0}
        return result


def _operator(client):
    return VoiceOperator(client, log_path=None, threshold=0.75)


def _pending(command, params, snapshot):
    return {
        "command": command,
        "params": params,
        "snapshot": snapshot,
        "confirmation_id": "confirm-test",
        "created_at": time.time(),
        "interaction_id": "voice-test",
    }


# 05 速查表全部 7 类需确认指令:命令 / 参数 / 合法前置快照 / 确认期间
# 发生变化的一个前提相关信号(字段名, 变化后的值)。
CONFIRM_CASES = [
    # Start 反向启动需确认;确认期间方向被切换 -> 前提消失
    ("Start", {}, _stopped_snap(direction_actual=1), ("direction_actual", 0)),
    # ApplySpeed >=80 需确认;确认期间光幕被遮挡
    ("ApplySpeed", {"SpeedSetpoint": 85}, _snap(),
     ("light_curtain_clear", False)),
    # ApplyDirection 总是需确认;确认期间驱动器掉就绪
    ("ApplyDirection", {"DirectionSetpoint": 1}, _stopped_snap(),
     ("drive_ready", False)),
    # JogReverse 总是需确认;确认期间堵料被清除 -> Bridge 必拒
    ("JogReverse", {}, _jam_snap(), ("jam_detected", False)),
    # ApplySpeedDelta 结果>=80 需确认;确认期间设定值被改 ->
    # 调整后的结果不再是确认过的数值
    ("ApplySpeedDelta", {"SpeedDelta": 30}, _snap(speed_setpoint_active=60),
     ("speed_setpoint_active", 70)),
    # ApplyRamp 加速<1000 需确认;确认期间启动许可翻转
    ("ApplyRamp", {"AccelerationTimeMs": 800}, _snap(),
     ("estop_active", True)),
    # JogStart 反向需确认;确认期间安全门被打开
    ("JogStart", {"JogDirection": 1, "JogSpeed": 10, "JogDurationMs": 500},
     _stopped_snap(), ("door_closed", False)),
]


def _mutate(snap, field, value):
    """复制快照并改一个字段。"""
    path_by_attr = {attr: path for attr, path in StatusSnapshot.FIELDS}
    values = {path: getattr(snap, attr) for attr, path in StatusSnapshot.FIELDS}
    values[path_by_attr[field]] = value
    return StatusSnapshot(values)


@pytest.mark.parametrize(
    "command,params,before,change",
    CONFIRM_CASES,
    ids=[case[0] for case in CONFIRM_CASES],
)
def test_confirmation_reread_cancels_on_state_change(command, params, before, change):
    """确认后重读状态:任一前提信号变化 -> 作废 + 零写入 + 指定播报。"""
    field, value = change
    after = _mutate(before, field, value)
    # snapshot 序列:确认回答时 handle_confirmation 重读一次(after)
    client = _ConfirmClient([after])
    operator = _operator(client)
    operator.pending = _pending(command, params, before)

    decision = operator.handle("确认", 0.99)

    assert decision.action == "拒绝"
    assert decision.speech == CANCEL_SPEECH
    assert operator.pending is None
    assert client.command_writes == []  # 作废路径零写入


@pytest.mark.parametrize(
    "command,params,before,change",
    CONFIRM_CASES,
    ids=[case[0] for case in CONFIRM_CASES],
)
def test_confirmation_reread_executes_when_unchanged(command, params, before, change):
    """确认后重读状态:状态未变 -> 以 safety_confirmed=True 下发执行。"""
    # after 与 before 同值(重新构造等价快照,避免同一对象掩盖对比缺失)
    after = _mutate(before, change[0], getattr(before, change[0]))
    # snapshot 序列:handle_confirmation 重读一次 + 执行后播报可能再读
    client = _ConfirmClient([after, after, after])
    operator = _operator(client)
    operator.pending = _pending(command, params, before)

    decision = operator.handle("确认", 0.99)

    assert decision.action == "执行"
    assert operator.pending is None
    assert len(client.command_writes) == 1
    sent_command, sent_params, sent_kwargs = client.command_writes[0]
    assert sent_command == command
    assert sent_params == params
    assert sent_kwargs.get("safety_confirmed") is True  # 确认过才带安全位


def test_confirmation_cancel_by_operator_zero_writes():
    """确认轮回答「取消」:同样零写入(回归保护)。"""
    before = _snap()
    client = _ConfirmClient([])
    operator = _operator(client)
    operator.pending = _pending("ApplySpeed", {"SpeedSetpoint": 85}, before)

    decision = operator.handle("取消", 0.99)

    assert decision.action == "拒绝"
    assert client.command_writes == []


def test_confirmation_end_to_end_apply_speed_via_voice():
    """端到端(语音短语):把转速调到85 -> 确认轮 -> 期间急停被按下 ->
    第二轮「确认」作废并播报指定文案。"""
    running = _snap()                              # 闸门⑤读
    before_hang = _snap()                          # 挂起确认前复核
    estop_pressed = _mutate(_snap(), "estop_active", True)  # 确认后重读
    client = _ConfirmClient([running, before_hang, estop_pressed])
    operator = _operator(client)

    first = operator.handle("把转速调到85", 0.95)
    assert first.action == "确认"
    assert first.command == "ApplySpeed"
    assert operator.pending is not None

    second = operator.handle("确认", 0.99)
    assert second.action == "拒绝"
    assert second.speech == CANCEL_SPEECH
    assert client.command_writes == []


def test_confirmation_end_to_end_ramp_executes():
    """端到端:加速时间800毫秒 -> 确认 -> 状态未变 -> 执行。"""
    running = _snap()
    before_hang = _snap()
    after = _snap()
    client = _ConfirmClient([running, before_hang, after, after, after])
    operator = _operator(client)

    first = operator.handle("加速时间800毫秒", 0.95)
    assert first.action == "确认"
    assert first.command == "ApplyRamp"
    assert first.params == {"AccelerationTimeMs": 800}

    second = operator.handle("确认", 0.99)
    assert second.action == "执行"
    assert len(client.command_writes) == 1
    assert client.command_writes[0][0] == "ApplyRamp"
