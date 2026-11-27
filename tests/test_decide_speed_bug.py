"""Tests for voice_loop decide() gate 5 speed-control bug fix.

验证修复:设备运行中(equipment_state=40, ready_to_start=False)时,
ApplySpeed 不被误拒(走 blocking_reasons_for_runtime,不查 ready_to_start);
Start 仍查完整 blocking_reasons(含 ready_to_start);急停/报警仍拦运行中动作。

追加验证:换向/点动/定长移动要求设备先停稳(07 文档),运行中在写之前
拒绝(零写入),而不是发出去等 PLC 回 ResultCode=13 NotStopped。
"""

from __future__ import annotations

import os
from types import SimpleNamespace

import pytest

from industrial_asr.voice_operator.ivso_client import StatusSnapshot
from industrial_asr.voice_operator.voice_loop import decide, load_lexicon, VoiceOperator

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_CONFIG = os.path.join(_REPO, "industrial_asr", "voice_operator", "config.yaml")


@pytest.fixture(scope="module", autouse=True)
def _lexicon():
    """加载真实词表,handle()/parse_intent 才能识别换向与确认词。"""
    load_lexicon(_CONFIG)


def _snap(**overrides):
    """构造状态快照。默认为'运行中且安全'状态。

    用 attr 名覆盖(自动反查 FIELDS 里的 node path)。
    data_age_ms=0 确保 data_trustworthy=True(避开 STALE_DATA_MS 阈值不确定性)。
    """
    values = {
        "IVSO/Bridge/BridgeState": 10,
        "IVSO/Bridge/SouthboundConnected": True,
        "IVSO/Bridge/SouthboundWatchdogOk": True,
        "IVSO/Bridge/SouthboundDataAgeMs": 0,
        "IVSO/Status/DataQuality": 2,
        "IVSO/Status/EquipmentState": 40,   # 运行中
        "IVSO/Status/Running": True,
        "IVSO/Status/Mode": 0,              # 自动模式
        "IVSO/Status/SpeedActual": 60.0,
        "IVSO/Status/ReadyToStart": False,  # 运行中正常为 False(原 bug 据此误拒)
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


def _stopped_snap(**overrides):
    """构造'已停止且就绪'快照(停稳类命令的合法前置)。"""
    overrides.setdefault("mode", 1)  # 点动默认在手动模式
    return _snap(
        equipment_state=10,
        running=False,
        speed_actual=0.0,
        ready_to_start=True,
        **overrides,
    )


class _FakeCaps:
    min_speed_percent = 10
    max_speed_percent = 100

    def supports(self, _cmd):
        return True


class _FakeClient:
    """最小 mock client,只实现 decide() 用到的方法。"""

    def __init__(self, snap, confirm_always=False):
        self._snap = snap
        self._confirm_always = confirm_always
        self.capabilities = _FakeCaps()

    def read_alarms(self):
        return SimpleNamespace(
            consistent=True,
            active=self._snap.alarm,
            reset_permitted=True,
        )

    def snapshot(self):
        return self._snap

    def validate_params(self, _command, _params):
        return None  # 无越界

    def requires_confirmation(self, command, _params, _snap):
        if self._confirm_always:
            return True, "%s 属于高风险动作" % command
        return (False, "")  # 不确认,让闸门⑤/⑦决定


def _intent(command, params=None):
    return {
        "command": command,
        "params": params or {},
        "negation": False,
        "is_query": False,
        "raw": "",
    }


def test_apply_speed_running_not_rejected():
    """运行中调速(60%)不应被 ready_to_start=False 误拒 -> 走执行。"""
    snap = _snap()  # 运行中, ready_to_start=False
    client = _FakeClient(snap)
    decision = decide(
        client, "把转速调到60", 0.95, _intent("ApplySpeed", {"SpeedSetpoint": 60})
    )
    assert decision.action != "拒绝", f"调速被误拒: {decision.reason}"
    assert decision.action == "执行"


def test_start_running_rejected_by_ready_to_start():
    """运行中下 Start 仍应被拒(启动类查 ready_to_start)。"""
    snap = _snap()  # ready_to_start=False
    client = _FakeClient(snap)
    decision = decide(client, "启动", 0.95, _intent("Start"))
    assert decision.action == "拒绝"
    assert "不允许" in decision.reason  # "PLC 当前不允许启动"


def test_apply_speed_estop_rejected():
    """运行中调速时急停激活,仍应被拒(运行中动作仍查急停)。"""
    snap = _snap(estop_active=True)
    client = _FakeClient(snap)
    decision = decide(
        client, "把转速调到60", 0.95, _intent("ApplySpeed", {"SpeedSetpoint": 60})
    )
    assert decision.action == "拒绝"
    assert "急停" in decision.reason


def test_apply_speed_alarm_rejected():
    """运行中调速时有报警,应被拒。"""
    snap = _snap(alarm=True)
    client = _FakeClient(snap)
    decision = decide(
        client, "把转速调到60", 0.95, _intent("ApplySpeed", {"SpeedSetpoint": 60})
    )
    assert decision.action == "拒绝"
    assert "报警" in decision.reason


def test_blocking_reasons_runtime_excludes_ready_to_start():
    """blocking_reasons_for_runtime 不返回 ready_to_start/equipment_state 原因。"""
    snap = _snap()  # ready_to_start=False, equipment_state=40
    # 运行中且安全 -> 运行中检查无阻塞
    assert snap.blocking_reasons_for_runtime() == []
    # 对比:完整 blocking_reasons 会返回 ready_to_start + equipment_state 原因
    full_reasons = snap.blocking_reasons()
    assert any("不允许启动" in r for r in full_reasons)  # ready_to_start=False
    assert any("状态" in r for r in full_reasons)  # equipment_state=40


def test_blocking_reasons_runtime_still_catches_estop():
    """运行中检查仍能抓到急停(不因跳过 ready_to_start 而漏查急停)。"""
    snap = _snap(estop_active=True)
    reasons = snap.blocking_reasons_for_runtime()
    assert any("急停" in r for r in reasons)


# ---------------------------------------------------------------------------
# 停稳类命令:换向/点动/定长移动在设备未停稳时必须写前拒绝
# (07 文档:这些动作要求先停稳,速度 ≤2% 且稳定 2 秒;05 速查表:NOT_STOPPED
#  属于"应该在写之前自己判断出来"的项,不能等 PLC 回 ResultCode=13)
# ---------------------------------------------------------------------------

def test_direction_running_rejected_before_write():
    """运行中换向 -> 闸门⑤直接拒绝(不走确认,不下发)。"""
    client = _FakeClient(_snap(), confirm_always=True)  # 换向总是需确认
    decision = decide(
        client, "换向", 0.95, _intent("ApplyDirection", {"DirectionSetpoint": 1})
    )
    assert decision.action == "拒绝"
    assert "运行" in decision.reason
    assert "请先停止" in decision.speech


def test_jog_start_running_rejected():
    """运行中点动 -> 拒绝,理由是设备正在运行。"""
    client = _FakeClient(_snap(mode=1))
    decision = decide(
        client, "正向点动", 0.95,
        _intent("JogStart", {"JogDirection": 0, "JogSpeed": 10,
                             "JogDurationMs": 500}),
    )
    assert decision.action == "拒绝"
    assert "运行" in decision.reason


def test_jog_reverse_running_rejected_not_confirm():
    """运行中反向点动 -> 闸门⑤在确认之前拒绝(高风险确认拦不住它)。"""
    client = _FakeClient(_snap(mode=1), confirm_always=True)
    decision = decide(client, "反向点动", 0.95, _intent("JogReverse"))
    assert decision.action == "拒绝"
    assert "运行" in decision.reason


def test_index_move_running_rejected():
    """运行中定长移动 -> 拒绝(定位动作同样要求停稳)。"""
    client = _FakeClient(_snap())
    decision = decide(
        client, "定长移动", 0.95,
        _intent("IndexMove", {"IndexTarget": 1, "IndexTimeoutMs": 3000}),
    )
    assert decision.action == "拒绝"
    assert "运行" in decision.reason


def test_direction_stopped_ready_still_confirmable():
    """停止且就绪时换向 -> 不再被闸门⑤拦截,进入高风险确认。"""
    client = _FakeClient(_stopped_snap(), confirm_always=True)
    decision = decide(
        client, "换向", 0.95, _intent("ApplyDirection", {"DirectionSetpoint": 1})
    )
    assert decision.action == "确认"
    assert decision.command == "ApplyDirection"


def test_jog_stopped_ready_executes():
    """停止且就绪时普通正向点动 -> 全部闸门通过,执行。"""
    client = _FakeClient(_stopped_snap())
    decision = decide(
        client, "正向点动", 0.95,
        _intent("JogStart", {"JogDirection": 0, "JogSpeed": 10,
                             "JogDurationMs": 500}),
    )
    assert decision.action == "执行"
    assert decision.command == "JogStart"


def test_jog_wrong_mode_rejected_before_confirmation():
    """Mode gate ⑤ must precede the high-risk confirmation gate ⑥."""
    client = _FakeClient(_stopped_snap(mode=0), confirm_always=True)
    decision = decide(
        client, "反向点动", 0.95, _intent("JogReverse")
    )
    assert decision.action == "拒绝"
    assert "自动模式" in decision.reason
    assert "确认" not in decision.reason


def test_jog_manual_mode_can_reach_confirmation():
    """A stopped reversible jam in manual mode reaches the R2 gate."""
    client = _FakeClient(
        _stopped_snap(mode=1, alarm=True, jam_detected=True),
        confirm_always=True,
    )
    decision = decide(
        client, "反向点动", 0.95, _intent("JogReverse")
    )
    assert decision.action == "确认"


def test_jog_reverse_without_jam_is_rejected_before_confirmation():
    """Bridge's ONLY_JAM_FAULT_ALLOWED policy is checked locally."""
    client = _FakeClient(_stopped_snap(mode=1), confirm_always=True)
    decision = decide(client, "反向点动", 0.95, _intent("JogReverse"))
    assert decision.action == "拒绝"
    assert "堵料" in decision.reason
    assert "确认" not in decision.reason


def test_auto_cycle_requires_automatic_mode():
    """Auto-cycle must not implicitly switch a manual machine to auto mode."""
    client = _FakeClient(_stopped_snap(mode=1), confirm_always=True)
    decision = decide(
        client, "启动自动循环", 0.95, _intent("AutoCycleStart")
    )
    assert decision.action == "拒绝"
    assert "手动模式" in decision.reason


def test_reset_requires_bridge_reset_permitted():
    class AlarmClient(_FakeClient):
        def __init__(self, snap, alarms):
            super().__init__(snap)
            self._alarms = alarms

        def read_alarms(self):
            return self._alarms

    blocked = type("Alarms", (), {
        "consistent": True, "active": True, "reset_permitted": False})()
    client = AlarmClient(_stopped_snap(), blocked)
    decision = decide(client, "复位报警", 0.95, _intent("Reset"))
    assert decision.action == "拒绝"
    assert "尚未消除" in decision.reason


def test_not_stopped_reasons_signal_priority():
    """not_stopped_reasons 三个信号择一报:running > 速度 > 设备状态。"""
    # 运行中(running 优先,不与速度/状态叠加)
    assert _snap().not_stopped_reasons() == ["设备正在运行"]
    # 停止中、速度仍 >2% -> 报转速
    reasons = _snap(equipment_state=50, running=False, speed_actual=8.0,
                    ready_to_start=True).not_stopped_reasons()
    assert len(reasons) == 1
    assert "尚未停稳" in reasons[0]
    # 快速停车状态、速度已到 0 -> 报状态
    reasons = _snap(equipment_state=90, running=False, speed_actual=0.0,
                    ready_to_start=True).not_stopped_reasons()
    assert len(reasons) == 1
    assert "快速停车" in reasons[0]
    # 已停止就绪 -> 无原因
    assert _stopped_snap().not_stopped_reasons() == []


class _MutableSnapClient(_FakeClient):
    """snapshot() 依序弹出快照,模拟确认期间设备状态被外部改变。"""

    def __init__(self, snaps, confirm_always=False):
        super().__init__(snaps[0], confirm_always=confirm_always)
        self._snaps = list(snaps)
        self.command_writes = []
        self.command_write_count = 0

    def snapshot(self):
        return self._snaps.pop(0)

    def reset_write_log(self):
        self.command_writes = []
        self.command_write_count = 0

    def send_command(self, command, _params, **_kw):
        self.command_writes.append(command)
        self.command_write_count = len(self.command_writes)
        raise AssertionError("本测试不应有任何命令下发: %s" % command)


def test_direction_confirm_cancelled_when_running_changes():
    """两轮确认闭环:换向第一轮确认后设备被启动 -> 第二轮作废,零写入。

    指南 6.2 第⑩步:确认后必须重新读状态;运行状态变化(停->跑)意味着
    换向前提已消失,必须取消而不是执行。
    """
    stopped = _stopped_snap()
    started = _snap()  # 确认期间设备被启动
    # snapshot 调用顺序:第一轮 decide(闸门⑤) -> 挂起确认前复核 -> 第二轮复核
    client = _MutableSnapClient([stopped, stopped, started],
                                confirm_always=True)
    operator = VoiceOperator(client, log_path=None, threshold=0.75)

    first = operator.handle("换向", 0.95)
    assert first.action == "确认"
    assert operator.pending is not None

    second = operator.handle("确认", 0.99)
    assert second.action == "拒绝"
    assert "运行状态" in second.reason
    assert operator.pending is None
    assert client.command_write_count == 0  # 全程零写入


def test_jog_confirmation_cancelled_when_mode_changes():
    """A mode change during confirmation invalidates a pending jog command."""
    manual = _stopped_snap(mode=1, alarm=True, jam_detected=True)
    automatic = _stopped_snap(mode=0, alarm=True, jam_detected=True)
    client = _MutableSnapClient([manual, manual, automatic],
                                confirm_always=True)
    operator = VoiceOperator(client, log_path=None, threshold=0.75)

    first = operator.handle("反向点动", 0.95)
    assert first.action == "确认"
    second = operator.handle("确认", 0.99)
    assert second.action == "拒绝"
    assert "模式" in second.reason
    assert client.command_write_count == 0
