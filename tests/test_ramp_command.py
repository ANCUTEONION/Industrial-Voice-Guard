"""调加减速(ApplyRamp)单独设置与二次确认文案测试。

用户报告的两个问题(2026-09-10):
1. 单独说「将加速时间设置为500毫秒」被打回「缺少必需参数」——加速/
   减速时间应允许分开单独设置,只有两个都没提才算指令不完整;
2. 同时设置两个参数且都触发高风险阈值时,确认反馈只提了加速时间——
   语音与文字必须把两个参数的阈值情况都说清楚。

阈值依据 05 接口速查表:加速 <1000 毫秒、减速 <500 毫秒需二次确认;
参数范围加速 500-10000、减速 300-10000 毫秒。
"""

from __future__ import annotations

import os
from types import SimpleNamespace

import pytest

from industrial_asr.voice_operator.ivso_client import (
    IvsoClient, StatusSnapshot,
)
from industrial_asr.voice_operator.voice_loop import (
    _result_speech_with_state, decide, load_lexicon, parse_intent,
)

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_CONFIG = os.path.join(_REPO, "industrial_asr", "voice_operator", "config.yaml")


@pytest.fixture(scope="module", autouse=True)
def _lexicon():
    load_lexicon(_CONFIG)


def _real_rules():
    """不连接的真实 IvsoClient:validate_params / requires_confirmation
    的 ApplyRamp 分支是纯本地逻辑,不触发任何 OPC UA 读写。
    capabilities 是延迟加载 property,直接注入 _capabilities 绕开读取。"""
    client = object.__new__(IvsoClient)
    client._capabilities = SimpleNamespace(confirm_speed_percent=80)
    return client


def _snap(**overrides):
    """运行中且安全的状态快照(ApplyRamp 的合法运行前置)。"""
    values = {
        "IVSO/Bridge/BridgeState": 10,
        "IVSO/Bridge/SouthboundConnected": True,
        "IVSO/Bridge/SouthboundWatchdogOk": True,
        "IVSO/Bridge/SouthboundDataAgeMs": 0,
        "IVSO/Status/DataQuality": 2,
        "IVSO/Status/EquipmentState": 40,
        "IVSO/Status/Running": True,
        "IVSO/Status/Mode": 0,
        "IVSO/Status/SpeedActual": 60.0,
        "IVSO/Status/ReadyToStart": False,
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


class _RampClient:
    """decide() 依赖面最小 mock:参数校验与高风险判定委托真实
    IvsoClient 逻辑,快照固定为运行中且安全。"""

    def __init__(self, snap):
        self._snap = snap
        self._real = _real_rules()
        self.capabilities = SimpleNamespace(confirm_speed_percent=80)
        self.capabilities.supports = lambda _cmd: True

    def read_alarms(self):
        return SimpleNamespace(consistent=True, active=False,
                               reset_permitted=True)

    def snapshot(self):
        return self._snap

    def validate_params(self, command, params):
        return self._real.validate_params(command, params)

    def requires_confirmation(self, command, params, snapshot=None):
        return self._real.requires_confirmation(command, params, snapshot)


def _intent(command, params=None):
    return {
        "command": command,
        "params": params or {},
        "negation": False,
        "is_query": False,
        "raw": "",
    }


# -- 单独设置:解析 -----------------------------------------------------------

def test_parse_single_accel_time_only():
    intent = parse_intent("将加速时间设置为500毫秒")
    assert intent["command"] == "ApplyRamp"
    assert intent["params"] == {"AccelerationTimeMs": 500}


def test_parse_single_decel_time_only():
    intent = parse_intent("减速时间设置为400毫秒")
    assert intent["command"] == "ApplyRamp"
    assert intent["params"] == {"DecelerationTimeMs": 400}


# -- 单独设置:参数校验 -------------------------------------------------------

@pytest.mark.parametrize("params", [
    {"AccelerationTimeMs": 500},      # 恰在下限(需确认,但范围合法)
    {"AccelerationTimeMs": 5000},
    {"DecelerationTimeMs": 400},
    {"DecelerationTimeMs": 4000},
    {"AccelerationTimeMs": 1000, "DecelerationTimeMs": 500},  # 双参数照旧
])
def test_validate_params_ramp_single_param_allowed(params):
    assert _real_rules().validate_params("ApplyRamp", params) is None


def test_validate_params_ramp_neither_param_rejected():
    """两个时间都没提到才视为指令不完整。"""
    error = _real_rules().validate_params("ApplyRamp", {})
    assert error is not None
    assert "至少一项" in error
    assert "加速时间" in error and "减速时间" in error  # 中文名+各自允许范围


@pytest.mark.parametrize("params,fragment", [
    ({"AccelerationTimeMs": 400}, "加速时间 400 毫秒，超出允许范围"),
    ({"AccelerationTimeMs": 400}, "允许范围是 500 到 10000 毫秒"),
    ({"AccelerationTimeMs": 20000}, "加速时间 20000 毫秒，超出允许范围"),
    ({"DecelerationTimeMs": 200}, "减速时间 200 毫秒，超出允许范围"),
    ({"DecelerationTimeMs": 200}, "允许范围是 300 到 10000 毫秒"),
    ({"DecelerationTimeMs": 20000}, "减速时间 20000 毫秒，超出允许范围"),
])
def test_validate_params_ramp_range_still_enforced(params, fragment):
    """放开「两参数齐备」不等于放开范围红线,越界依旧拦下。

    播报必须是「中文参数名+当前值+允许范围」(2026-09-11 修正:不再输出
    「AccelerationTimeMs = 400 低于允许下限 500」式英文裸变量)。
    """
    error = _real_rules().validate_params("ApplyRamp", params)
    assert error is not None
    assert fragment in error
    assert "请调整参数后重新下达" in error  # 必须给下一步指引


# -- 高风险判定:两个理由都要出现 ---------------------------------------------

def test_ramp_confirmation_reason_mentions_both_params():
    need, reason = _real_rules().requires_confirmation(
        "ApplyRamp", {"AccelerationTimeMs": 800, "DecelerationTimeMs": 400})
    assert need is True
    assert "加速时间 800 毫秒低于风险阈值 1000 毫秒" in reason
    assert "减速时间 400 毫秒低于风险阈值 500 毫秒" in reason


@pytest.mark.parametrize("params,present,absent", [
    ({"AccelerationTimeMs": 800}, "加速时间 800 毫秒", "减速时间"),
    ({"DecelerationTimeMs": 400}, "减速时间 400 毫秒", "加速时间"),
])
def test_ramp_confirmation_reason_single_param(params, present, absent):
    need, reason = _real_rules().requires_confirmation("ApplyRamp", params)
    assert need is True
    assert present in reason
    assert absent not in reason


def test_ramp_no_confirmation_when_both_above_thresholds():
    need, reason = _real_rules().requires_confirmation(
        "ApplyRamp", {"AccelerationTimeMs": 1200, "DecelerationTimeMs": 600})
    assert need is False
    assert reason == ""


# -- 确认文案(decide 闸门 6) -------------------------------------------------

def test_decide_ramp_both_risky_confirm_speech():
    """双参数都低于阈值:语音必须同时提到两个数值与两个阈值。"""
    client = _RampClient(_snap())
    decision = decide(
        client, "加速时间800毫秒，减速时间400毫秒", 0.95,
        _intent("ApplyRamp",
                {"AccelerationTimeMs": 800, "DecelerationTimeMs": 400}))
    assert decision.action == "确认"
    assert "加速时间 800 毫秒" in decision.speech
    assert "减速时间 400 毫秒" in decision.speech
    assert "风险阈值 1000 毫秒" in decision.speech
    assert "风险阈值 500 毫秒" in decision.speech
    assert "两个参数都需要二次确认" in decision.speech
    # 系统文字反馈(reason)同样必须包含两个参数
    assert "加速时间 800 毫秒" in decision.reason
    assert "减速时间 400 毫秒" in decision.reason


def test_decide_ramp_single_accel_confirm_speech():
    """只设置加速时间:确认文案只提加速时间,不臆造减速时间。"""
    client = _RampClient(_snap())
    decision = decide(
        client, "将加速时间设置为500毫秒", 0.95,
        _intent("ApplyRamp", {"AccelerationTimeMs": 500}))
    assert decision.action == "确认"
    assert "加速时间 500 毫秒" in decision.speech
    assert "风险阈值 1000 毫秒" in decision.speech
    assert "减速时间" not in decision.speech


def test_full_chain_single_accel_time_reaches_confirmation():
    """端到端:单独设置加速时间不再被打回「缺少必需参数」,
    直接进入 500<1000 的高风险确认轮。"""
    intent = parse_intent("将加速时间设置为500毫秒")
    decision = decide(_RampClient(_snap()),
                      "将加速时间设置为500毫秒", 0.95, intent)
    assert decision.action == "确认"
    assert decision.command == "ApplyRamp"
    assert decision.params == {"AccelerationTimeMs": 500}


def test_full_chain_single_decel_time_above_threshold_executes():
    """单独设置减速时间且不触发阈值(600>=500):无需确认直接执行。"""
    intent = parse_intent("减速时间设置为600毫秒")
    decision = decide(_RampClient(_snap()),
                      "减速时间设置为600毫秒", 0.95, intent)
    assert decision.action == "执行"
    assert decision.command == "ApplyRamp"
    assert decision.params == {"DecelerationTimeMs": 600}


# -- 执行后播报:回读生效值 ---------------------------------------------------

def _make_result(describe_text):
    result = SimpleNamespace(
        command="ApplyRamp", accepted=True, forwarded_to_plc=True)
    result.describe = lambda: describe_text
    return result


class _ReadClient:
    capabilities = SimpleNamespace(confirm_speed_percent=80)

    def read(self, path):
        values = {"IVSO/Status/AccelerationTimeActiveMs": 500,
                  "IVSO/Status/DecelerationTimeActiveMs": 400}
        return values.get(path)


def test_ramp_result_speech_appends_active_times():
    """单独设置加速时间后,播报回读两个生效值——操作员能听出
    减速时间保持了设备现值,而不是只有一句「调加减速已完成」。"""
    speech = _result_speech_with_state(
        _ReadClient(), _make_result("调加减速已完成。"),
        {"AccelerationTimeMs": 500})
    assert "当前加速时间 500 毫秒" in speech
    assert "当前减速时间 400 毫秒" in speech


def test_ramp_result_speech_read_failure_falls_back():
    """状态节点读取失败时退回官方回执文案,不能因播报增强失败
    而吞掉执行结果。"""
    class BrokenRead:
        capabilities = SimpleNamespace(confirm_speed_percent=80)

        def read(self, _path):
            raise ConnectionError("bridge offline")

    speech = _result_speech_with_state(
        BrokenRead(), _make_result("调加减速已完成。"),
        {"AccelerationTimeMs": 500})
    assert speech == "调加减速已完成。"
