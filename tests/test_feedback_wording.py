# -*- coding: utf-8 -*-
"""反馈话术完整性测试(05 速查表第 4 节 + 06 指南判定顺序)。

用户反馈的两个问题(2026-09-11):
1. 拒绝反馈不能只给「某变量 = 0」式裸值——必须给出变量的中文含义
   和「接下来该怎么做」(对照 05 速查表第 4 节「你该怎么办」列)。
2. 闸门③(置信度达标但解析不出明确设备/动作)的重说话术必须是
   「当前指令未解析出明确的设备/动作，请重说」，与闸门①(置信度不足)
   的「没有听清，请再说一遍」严格区分。

同时核对 decide() 的闸门顺序与 06 指南第 2 节①-⑦一致:
①置信度 -> ②否定 -> ③解析出设备/动作 -> ④参数越界 -> ⑤安全前置
-> ⑥高风险确认 -> ⑦执行。
"""

from __future__ import annotations

import os
from types import SimpleNamespace

import pytest

from industrial_asr.voice_operator.ivso_client import (
    CommandResult, IvsoClient, StatusSnapshot,
)
from industrial_asr.voice_operator.voice_loop import (
    _parameter_error_speech, decide, load_lexicon,
)

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_CONFIG = os.path.join(_REPO, "industrial_asr", "voice_operator", "config.yaml")

# 闸门③新话术(06 指南第 2 节第三类决策)与闸门①话术,二者必须可区分。
GATE1_SPEECH = "没有听清，请再说一遍。"
GATE3_SPEECH = "当前指令未解析出明确的设备/动作，请重说。"


@pytest.fixture(scope="module", autouse=True)
def _lexicon():
    load_lexicon(_CONFIG)


def _real_rules():
    """不连 OPC UA 的真实 IvsoClient:参数校验/确认判定用生产逻辑。"""
    client = object.__new__(IvsoClient)
    client._capabilities = SimpleNamespace(confirm_speed_percent=80)
    return client


def _result(command, code, blocked_reason="", forwarded=True,
            mechanical_outcome=1, origin=0):
    values = {
        "IVSO/Result/LastResultCode": code,
        "IVSO/Result/BlockedReason": blocked_reason,
        "IVSO/Result/ForwardedToPLC": forwarded,
        "IVSO/Result/MechanicalOutcome": mechanical_outcome,
        "IVSO/Result/ResultOrigin": origin,
        "IVSO/Result/LastRequestId": 1,
    }
    return CommandResult(values, command)


# ===========================================================================
# 问题 1:拒绝反馈必须带变量含义 + 下一步指引
# ===========================================================================

class TestValidateParamsWording:
    """validate_params 的错误话术:中文名+当前值+允许范围+下一步。"""

    def test_numeric_param_out_of_range(self):
        error = _real_rules().validate_params(
            "ApplySpeed", {"SpeedSetpoint": 150})
        assert error == ("无法执行：目标转速 150%，超出允许范围，"
                         "允许范围是 10% 到 100%。请调整参数后重新下达指令。")

    def test_jog_duration_out_of_range(self):
        error = _real_rules().validate_params(
            "JogStart", {"JogDirection": 0, "JogSpeed": 10,
                         "JogDurationMs": 5000})
        assert "点动时长 5000 毫秒，超出允许范围" in error
        assert "允许范围是 100 到 2000 毫秒" in error
        assert "JogDurationMs" not in error  # 英文变量名不得出现

    @pytest.mark.parametrize("command,params,name,enum", [
        ("ApplyDirection", {"DirectionSetpoint": 9}, "目标方向",
         "0=正转，1=反转"),
        ("JogStart", {"JogDirection": 5, "JogSpeed": 10,
                      "JogDurationMs": 500}, "点动方向", "0=正转，1=反转"),
        ("IndexMove", {"IndexTarget": 7, "IndexTimeoutMs": 1000},
         "定位目标", "0=下一个传感器，1=出料口，2=一个节距"),
    ])
    def test_enum_param_invalid_gives_meaning(self, command, params,
                                              name, enum):
        error = _real_rules().validate_params(command, params)
        assert error is not None
        assert name in error
        assert enum in error  # 枚举取值含义必须随话术给出
        assert "请核对后重新下达" in error

    def test_missing_param_gives_name_and_range(self):
        error = _real_rules().validate_params("ApplySpeed", {})
        assert error == "指令参数不完整：缺少目标转速（允许 10% 到 100%）。请补充后重说。"

    def test_unsupported_param_rejected_with_zh_name(self):
        error = _real_rules().validate_params(
            "JogStart", {"JogDirection": 0, "JogSpeed": 10,
                         "JogDurationMs": 500, "SpeedSetpoint": 60})
        assert error == "无法执行：当前指令不支持参数「目标转速」。请核对指令参数后重新下达。"

    def test_index_distance_requires_one_pitch(self):
        error = _real_rules().validate_params(
            "IndexMove", {"IndexTarget": 0, "IndexTimeoutMs": 1000,
                          "IndexDistanceMm": 100})
        assert "定位目标为一个节距" in error

    def test_one_pitch_requires_distance(self):
        error = _real_rules().validate_params(
            "IndexMove", {"IndexTarget": 2, "IndexTimeoutMs": 1000})
        assert "定位目标为一个节距时必须说明定位距离" in error
        assert "允许 1 到 2000 毫米" in error

    def test_index_move_requires_target(self):
        error = _real_rules().validate_params("IndexMove",
                                              {"IndexTimeoutMs": 1000})
        assert "定长移动需要说明定位目标" in error
        assert "下一个传感器" in error  # 顺带给可选目标的中文含义

    def test_delta_result_out_of_range(self):
        client = _real_rules()
        client._capabilities = SimpleNamespace(
            min_speed_percent=10, max_speed_percent=100)
        client.snapshot = lambda: SimpleNamespace(speed_setpoint_active=60)
        error = client.validate_params("ApplySpeedDelta", {"SpeedDelta": 50})
        assert "当前转速 60%" in error
        assert "达到 110%" in error
        assert "超出允许范围 10% 到 100%" in error
        assert "请调整幅度后重新下达" in error


class TestCommandResultGuide:
    """CommandResult 失败播报必须带 05 表第 4 节的下一步指引。"""

    def test_invalid_mode_has_next_step(self):
        speech = _result("Start", code=11).describe()
        assert "执行失败：当前模式不允许" in speech
        assert "切换" in speech          # 告诉操作员切模式,且系统不自动切
        assert "系统不会自动切换模式" in speech

    def test_not_stopped_has_next_step(self):
        speech = _result("ApplyDirection", code=13).describe()
        assert "设备未停稳" in speech
        assert "等待设备完全停稳" in speech

    def test_alarm_active_has_next_step(self):
        speech = _result("Start", code=14).describe()
        assert "存在活动报警" in speech
        assert "处理当前报警" in speech

    def test_confirmation_required_does_not_auto_retry(self):
        speech = _result("ApplySpeed", code=18).describe()
        assert "需要明确确认" in speech
        assert "说「确认」" in speech

    def test_internal_error_reports_to_staff(self):
        speech = _result("ApplySpeed", code=99).describe()
        assert "内部错误" in speech
        assert "联系工作人员" in speech

    def test_blocked_before_forward_has_reason_and_guide(self):
        speech = _result("Start", code=10, blocked_reason="ESTOP_ACTIVE",
                         forwarded=False).describe()
        assert "指令未能下发到设备：急停处于激活状态" in speech
        assert "请检查急停" in speech

    def test_unknown_result_code_still_gets_guide(self):
        speech = _result("ApplySpeed", code=77).describe()
        assert "未知结果码 77" in speech
        assert "请核对设备实际状态" in speech  # 兜底指引

    def test_unknown_blocked_reason_is_labeled(self):
        result = _result("Start", code=20,
                         blocked_reason="SOME_NEW_REASON", forwarded=False)
        assert result.blocked_reason_zh == "未登记的拦截原因 SOME_NEW_REASON"
        assert "SOME_NEW_REASON" not in CommandResult(
            {}, "Start").describe()  # 无关实例不受影响

    def test_success_has_no_guide(self):
        assert _result("Start", code=0).describe() == "启动已完成。"


# ===========================================================================
# 问题 2:闸门③话术 + 判定顺序
# ===========================================================================

class _Client:
    """decide() 用最小 mock:校验与确认判定委托生产逻辑。"""

    def __init__(self, snap):
        self._snap = snap
        self._real = _real_rules()
        self.capabilities = SimpleNamespace(
            confirm_speed_percent=80, min_speed_percent=10,
            max_speed_percent=100)
        self.capabilities.supports = lambda _cmd: True

    def snapshot(self):
        return self._snap

    def read_alarms(self):
        return SimpleNamespace(
            consistent=True, active=self._snap.alarm, reset_permitted=True)

    def validate_params(self, command, params):
        return self._real.validate_params(command, params)

    def requires_confirmation(self, command, params, snapshot=None):
        return self._real.requires_confirmation(command, params, snapshot)

    def send_command(self, command, params, **kwargs):
        return _result(command, code=0)


def _snap(**overrides):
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


def _intent(command=None, params=None, negation=False, is_query=False):
    return {"command": command, "params": params or {},
            "negation": negation, "is_query": is_query, "raw": "测试"}


class TestGateSpeech:
    def test_gate1_low_confidence_speech(self):
        decision = decide(_Client(_snap()), "把转速调到60", 0.3, _intent())
        assert decision.action == "重说"
        assert decision.speech == GATE1_SPEECH

    def test_gate3_no_command_speech(self):
        decision = decide(_Client(_snap()), "嗯嗯啊啊", 0.95, _intent())
        assert decision.action == "重说"
        assert decision.speech == GATE3_SPEECH

    def test_gate1_and_gate3_speech_are_distinct(self):
        assert GATE1_SPEECH != GATE3_SPEECH
        assert "听清" in GATE1_SPEECH
        assert "未解析出明确的设备/动作" in GATE3_SPEECH


class TestGateOrder:
    """06 指南①-⑦:前置闸门必须先于后置闸门生效。"""

    def test_gate1_before_gate3(self):
        """低置信度 + 未解析出命令 -> 走①(置信度),不是③。"""
        decision = decide(_Client(_snap()), "把转速调到60", 0.3, _intent())
        assert decision.speech == GATE1_SPEECH

    def test_gate2_before_gate3(self):
        """置信度达标 + 否定 + 未解析出命令 -> 走②(否定),不是③。"""
        decision = decide(_Client(_snap()), "不要", 0.95,
                          _intent(negation=True))
        assert decision.action == "拒绝"
        assert "否定" in decision.reason

    def test_gate4_before_gate5(self):
        """参数越界 + 急停激活 -> 走④(越界),不是⑤(安全前置)。"""
        client = _Client(_snap(estop_active=True))
        decision = decide(client, "把转速调到150", 0.95,
                          _intent("ApplySpeed", {"SpeedSetpoint": 150}))
        assert decision.action == "拒绝"
        assert "超出允许范围" in decision.reason     # 越界原因
        assert "急停" not in decision.reason         # 尚未到闸门⑤

    def test_gate5_before_gate6(self):
        """急停激活 + 高风险调速(85%) -> 走⑤(安全前置拒绝),不进⑥确认。"""
        client = _Client(_snap(estop_active=True))
        decision = decide(client, "把转速调到85", 0.95,
                          _intent("ApplySpeed", {"SpeedSetpoint": 85}))
        assert decision.action == "拒绝"
        assert "急停" in decision.reason
        assert decision.needs_confirm is False

    def test_gate6_high_risk_goes_to_confirmation(self):
        """无前置问题 + 高风险调速(85%) -> 走⑥(确认)。"""
        client = _Client(_snap())
        decision = decide(client, "把转速调到85", 0.95,
                          _intent("ApplySpeed", {"SpeedSetpoint": 85}))
        assert decision.action == "确认"
        assert decision.needs_confirm is True

    def test_gate7_all_clear_executes(self):
        """全过 -> 走⑦(执行)。"""
        client = _Client(_snap())
        decision = decide(client, "把转速调到60", 0.95,
                          _intent("ApplySpeed", {"SpeedSetpoint": 60}))
        assert decision.action == "执行"


# ===========================================================================
# InvalidMode(11/32) 回执:当前模式 + 应切模式
# ===========================================================================

class TestInvalidModeSpeech:
    """模式拒绝必须说清当前模式与应切模式(不能只说「当前模式不允许」)。"""

    @staticmethod
    def _speech(result, mode, client=None):
        from industrial_asr.voice_operator.voice_loop import (
            _result_speech_with_state,
        )
        if client is None:
            client = SimpleNamespace(
                snapshot=lambda: SimpleNamespace(mode=mode))
        return _result_speech_with_state(client, result)

    def test_jog_in_auto_mode_names_current_and_required_mode(self):
        speech = self._speech(_result("JogStart", code=11), mode=0)
        assert speech == ("执行失败：当前模式为自动模式，不允许该操作。"
                          "请切换到手动模式后重新下达。")

    def test_jog_reverse_in_maintenance_mode(self):
        speech = self._speech(_result("JogReverse", code=32), mode=2)
        assert speech == ("执行失败：当前模式为维护模式，不允许该操作。"
                          "请切换到手动模式后重新下达。")

    def test_unknown_requirement_gives_generic_switch_guide(self):
        """无模式矩阵依据的命令(如 AutoCycleStart)退回通用指引,
        但仍必须说明当前模式——不能只说「当前模式不允许」。"""
        from industrial_asr.voice_operator.voice_loop import (
            _result_speech_with_state,
        )
        client = SimpleNamespace(snapshot=lambda: SimpleNamespace(
            mode=2, auto_cycle_state=0))
        speech = _result_speech_with_state(client, _result("AutoCycleStart", code=11))
        assert speech.startswith("执行失败：当前模式为维护模式，不允许该操作。"
                                 "请在设备侧切换到正确模式后重新下达")

    def test_snapshot_failure_falls_back_to_describe(self):
        class _Broken:
            def snapshot(self):
                raise RuntimeError("offline")

        speech = self._speech(_result("JogStart", code=11), None,
                              client=_Broken())
        assert speech == ("执行失败：当前模式不允许。请在设备侧切换到"
                          "正确模式后重新下达，系统不会自动切换模式。")

    def test_success_result_not_affected(self):
        speech = self._speech(_result("JogStart", code=0), mode=0)
        assert speech == "点动已完成。"


# ===========================================================================
# IndexMove 语音解析与参数校验(按工业 OPC UA 协议规范:
# 语音必须同时给出目标类型+超时时间;Target=2 时必须给距离)
# ===========================================================================

class TestIndexMoveParsing:
    """「移动到下一个传感器」等自然说法必须解析出正确参数取值。"""

    def test_move_to_next_sensor_parses_target_zero(self):
        from industrial_asr.voice_operator import voice_loop
        intent = voice_loop.parse_intent("移动到下一个传感器，最长等待5秒")
        assert intent["command"] == "IndexMove"
        assert intent["params"] == {"IndexTarget": 0, "IndexTimeoutMs": 5000}
        assert _real_rules().validate_params(
            "IndexMove", intent["params"]) is None

    def test_move_to_outfeed_parses_target_one(self):
        from industrial_asr.voice_operator import voice_loop
        intent = voice_loop.parse_intent("移动到出料口 超时8000毫秒")
        assert intent["command"] == "IndexMove"
        assert intent["params"] == {"IndexTarget": 1, "IndexTimeoutMs": 8000}
        assert _real_rules().validate_params(
            "IndexMove", intent["params"]) is None

    def test_one_pitch_requires_distance(self):
        from industrial_asr.voice_operator import voice_loop
        intent = voice_loop.parse_intent("走一个节距 距离500毫米 超时10秒")
        assert intent["command"] == "IndexMove"
        assert intent["params"]["IndexTarget"] == 2
        assert intent["params"]["IndexDistanceMm"] == 500.0
        assert intent["params"]["IndexTimeoutMs"] == 10000
        assert _real_rules().validate_params(
            "IndexMove", intent["params"]) is None
        # 只说节距不说距离 -> 指令参数不完整(协议要求提供定位距离)
        bare = voice_loop.parse_intent("走一个节距 超时10秒")
        error = _real_rules().validate_params("IndexMove", bare["params"])
        assert error is not None
        assert "定位目标为一个节距时必须说明定位距离" in error

    def test_missing_timeout_rejected_with_guide(self):
        """协议要求目标+超时同时给出;缺超时打回并附允许范围。"""
        from industrial_asr.voice_operator import voice_loop
        intent = voice_loop.parse_intent("移动到下一个传感器")
        assert intent["params"]["IndexTarget"] == 0
        error = _real_rules().validate_params("IndexMove", intent["params"])
        assert error == ("指令参数不完整：缺少定位超时时间"
                         "（允许 500 到 10000 毫秒）。请补充后重说。")

    def test_distance_rejected_for_non_pitch_targets(self):
        """Target=0/1 时携带距离 -> PARAMETER_MISSING 之外的语义拒绝。"""
        error = _real_rules().validate_params(
            "IndexMove", {"IndexTarget": 0, "IndexTimeoutMs": 5000,
                          "IndexDistanceMm": 100})
        assert error is not None
        assert "定位目标为一个节距时才能设置" in error


# ===========================================================================
# 播报兜底与 UI 展示
# ===========================================================================

class TestSpeechFallbackAndUi:
    def test_apply_speed_error_speech_action_wording(self):
        speech = _parameter_error_speech(
            "ApplySpeed", {"SpeedSetpoint": 150},
            "无法执行：目标转速 150% 超出允许范围，允许范围是 10% 到 100%。"
            "请调整参数后重新下达指令。",
            SimpleNamespace(min_speed_percent=10, max_speed_percent=100))
        assert speech == ("无法调速：转速 150% 超出允许范围，"
                          "允许范围是 10% 到 100%。请调整参数后重新下达指令。")

    def test_fallback_appends_punctuation(self):
        assert _parameter_error_speech(
            "Start", {}, "前一句话没有句号",
            SimpleNamespace(min_speed_percent=10, max_speed_percent=100)
        ) == "前一句话没有句号。"

    def test_web_ui_format_params_translates_names(self):
        from industrial_asr.voice_operator.web_ui import _format_params
        text = _format_params({
            "JogDirection": 1, "JogSpeed": 10, "JogDurationMs": 500,
            "IndexTarget": 2, "IndexDistanceMm": 100,
        })
        assert "点动方向=反转" in text
        assert "点动速度=10%" in text
        assert "点动时长=500 毫秒" in text
        assert "定位目标=一个节距" in text
        assert "定位距离=100 毫米" in text
        assert "JogDirection" not in text  # 英文变量名不得直接展示
