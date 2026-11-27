# Copyright 2026 Industrial-Voice-Guard Contributors
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0

"""Equipment state models, receipts, alarm integrity checks, and safety rule engine.

All safety preconditions, parameter boundary checks, and high-risk confirmation
policies are decoupled from network I/O so they can be verified deterministically
in unit tests and reused across Qt, Web, and headless CLI operators.
"""

from __future__ import annotations

import datetime
import json
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple

from .protocol_schema import (
    ALARM_CODE_ZH,
    BLOCKED_REASON_ZH,
    BRIDGE_STATE_ZH,
    COMMAND_REGISTRY,
    DATA_QUALITY_ZH,
    EQUIPMENT_STATE_ZH,
    MODE_ZH,
    PARAM_ENUM_ZH,
    PARAM_ZH,
    RESULT_CODE_GUIDE_ZH,
    RESULT_CODE_ZH,
    STALE_DATA_MS,
    format_out_of_range_message,
    format_param_range_clause,
)


# ---------------------------------------------------------------------------
# Exception hierarchy
# ---------------------------------------------------------------------------

class OperatorProtocolError(Exception):
    """Base error raised by the industrial OPC UA safety client."""


class DeviceNotReadyError(OperatorProtocolError):
    """Raised when the PLC/gateway link or telemetry quality is not trustworthy."""


class ControlLeaseError(OperatorProtocolError):
    """Raised when attempting to dispatch commands without an active control lease."""


class CommandValidationError(OperatorProtocolError):
    """Raised when command arguments violate static bounds or capability constraints."""


class CommandTimeoutError(OperatorProtocolError):
    """Raised when a command receipt times out (outcome unknown; never auto-retry)."""


# Backward-compatible exception aliases
IvsoError = OperatorProtocolError
NotReadyError = DeviceNotReadyError
NoControlError = ControlLeaseError
ParameterError = CommandValidationError
ResultTimeout = CommandTimeoutError


# ---------------------------------------------------------------------------
# Serialization helper
# ---------------------------------------------------------------------------

def _serialize_field_value(value: Any) -> Any:
    if isinstance(value, datetime.datetime):
        return value.isoformat()
    return value


# ---------------------------------------------------------------------------
# Snapshot, receipt, capability, and alarm models
# ---------------------------------------------------------------------------

class StatusSnapshot:
    """Point-in-time read of PLC telemetry and safety interlocks."""

    FIELDS: Tuple[Tuple[str, str], ...] = (
        ("bridge_state", "IVSO/Bridge/BridgeState"),
        ("southbound_connected", "IVSO/Bridge/SouthboundConnected"),
        ("southbound_watchdog_ok", "IVSO/Bridge/SouthboundWatchdogOk"),
        ("data_age_ms", "IVSO/Bridge/SouthboundDataAgeMs"),
        ("data_quality", "IVSO/Status/DataQuality"),
        ("equipment_state", "IVSO/Status/EquipmentState"),
        ("running", "IVSO/Status/Running"),
        ("ready_to_start", "IVSO/Status/ReadyToStart"),
        ("mode", "IVSO/Status/Mode"),
        ("direction_actual", "IVSO/Status/DirectionActual"),
        ("speed_actual", "IVSO/Status/SpeedActual"),
        ("speed_setpoint_active", "IVSO/Status/SpeedSetpointActive"),
        ("estop_active", "IVSO/Status/EStopActive"),
        ("door_closed", "IVSO/Status/DoorClosed"),
        ("light_curtain_clear", "IVSO/Status/LightCurtainClear"),
        ("drive_ready", "IVSO/Status/DriveReady"),
        ("jam_detected", "IVSO/Status/JamDetected"),
        ("alarm", "IVSO/Status/Alarm"),
        ("product_at_infeed", "IVSO/Status/ProductAtInfeed"),
        ("product_at_outfeed", "IVSO/Status/ProductAtOutfeed"),
        ("process_state", "IVSO/Status/ProcessState"),
        ("auto_cycle_state", "IVSO/Status/AutoCycleState"),
        ("source_timestamp", "IVSO/Status/SourceTimestamp"),
    )

    def __init__(self, values: Mapping[str, Any]) -> None:
        for attr, node_path in self.FIELDS:
            setattr(self, attr, values.get(node_path))
        self.read_at: float = time.time()

    @property
    def data_trustworthy(self) -> bool:
        """Return True only when gateway state, watchdog, quality, and freshness pass."""
        return (
            self.bridge_state == 10
            and self.southbound_connected is True
            and self.southbound_watchdog_ok is True
            and self.data_quality == 2
            and self.data_age_ms is not None
            and self.data_age_ms <= STALE_DATA_MS
        )

    @property
    def safe_to_start(self) -> bool:
        """Return True when all start-class interlocks and equipment states pass."""
        return (
            self.data_trustworthy
            and self.estop_active is False
            and self.door_closed is True
            and self.light_curtain_clear is not False
            and self.drive_ready is not False
            and self.ready_to_start is True
            and self.alarm is not True
            and self.equipment_state in (10, 20)
        )

    def _transport_health_issues(self, detailed: bool = True) -> List[str]:
        issues: List[str] = []
        if self.bridge_state != 10:
            if detailed:
                state_name = BRIDGE_STATE_ZH.get(self.bridge_state, "未知")
                issues.append(f"系统未就绪（BridgeState={self.bridge_state} {state_name}）")
            else:
                issues.append("系统未就绪")
        if self.southbound_connected is not True:
            issues.append("与设备的通信中断")
        if self.southbound_watchdog_ok is not True:
            issues.append("设备看门狗异常")
        if self.data_quality != 2:
            if detailed:
                q_name = DATA_QUALITY_ZH.get(self.data_quality, "未知")
                issues.append(f"状态数据质量为「{q_name}」，无法确认设备当前状态")
            else:
                issues.append("状态数据质量不可信")
        if self.data_age_ms is not None and self.data_age_ms > STALE_DATA_MS:
            issues.append(f"状态数据已过期（{int(self.data_age_ms)} 毫秒前）")
        return issues

    def _hard_interlock_issues(self, include_alarm: bool = True) -> List[str]:
        issues: List[str] = []
        if self.estop_active is True:
            issues.append("急停处于激活状态")
        if self.door_closed is False:
            issues.append("安全门未关闭")
        if self.light_curtain_clear is False:
            issues.append("光幕被遮挡")
        if self.drive_ready is False:
            issues.append("驱动器未就绪")
        if include_alarm and self.alarm is True:
            issues.append("存在活动报警")
        return issues

    def blocking_reasons(self) -> List[str]:
        """Collect all Chinese blocking reasons for start-class commands."""
        reasons = self._transport_health_issues(detailed=True)
        reasons.extend(self._hard_interlock_issues(include_alarm=True))
        if self.ready_to_start is False:
            reasons.append("PLC 当前不允许启动")
        if self.equipment_state not in (10, 20):
            eq_name = EQUIPMENT_STATE_ZH.get(self.equipment_state, "未知")
            reasons.append(f"设备当前处于「{eq_name}」状态")
        return reasons

    def blocking_reasons_for_runtime(self) -> List[str]:
        """Collect blocking reasons for runtime commands (e.g., speed/ramp adjustment).

        Excludes start-only flags (`ready_to_start` and stopped `equipment_state`)
        so legitimate on-the-fly parameter changes are never falsely rejected.
        """
        reasons = self._transport_health_issues(detailed=True)
        reasons.extend(self._hard_interlock_issues(include_alarm=True))
        return reasons

    def not_stopped_reasons(self) -> List[str]:
        """Verify stationary preconditions required by direction/jog/index commands."""
        if self.running is True:
            return ["设备正在运行"]
        if self.speed_actual is not None and self.speed_actual > 2.0:
            return [f"当前实际转速 {self.speed_actual:.0f}%，尚未停稳"]
        if self.equipment_state not in (10, 20):
            eq_name = EQUIPMENT_STATE_ZH.get(self.equipment_state, "未知")
            return [f"设备当前处于「{eq_name}」状态，尚未停稳"]
        return []

    def jog_reverse_reasons(self, reset_permitted: Optional[bool] = None) -> List[str]:
        """Check dedicated preconditions for reversible jam-clearing JogReverse."""
        reasons = self._transport_health_issues(detailed=False)
        if self.mode != 1:
            mode_name = MODE_ZH.get(self.mode, "未知")
            reasons.append(f"当前是{mode_name}模式，反向点动仅允许在手动模式下执行")
        if self.running is True:
            reasons.append("设备正在运行")
        elif self.speed_actual is not None and self.speed_actual > 2.0:
            reasons.append(f"当前实际转速 {self.speed_actual:.0f}%，尚未停稳")
        reasons.extend(self._hard_interlock_issues(include_alarm=False))
        if self.alarm is not True or self.jam_detected is not True:
            reasons.append("当前没有可逆堵料故障，反向点动仅允许用于堵料恢复")
        if reset_permitted is not True:
            reasons.append("当前堵料故障不允许复位")
        return reasons

    def describe(self) -> str:
        """Render a concise Chinese voice summary of the current equipment state."""
        segments: List[str] = []
        if self.running:
            segments.append("设备正在运行")
        else:
            eq_name = EQUIPMENT_STATE_ZH.get(self.equipment_state, "未知")
            segments.append(f"设备当前没有运行，处于{eq_name}状态")
        if self.speed_actual is not None:
            segments.append(f"实际转速 {self.speed_actual:.0f}%")
        if self.speed_setpoint_active is not None:
            segments.append(f"速度设定 {int(self.speed_setpoint_active)}%")
        segments.append("急停已激活" if self.estop_active else "急停未激活")
        segments.append("安全门已关闭" if self.door_closed else "安全门未关闭")
        segments.append("当前有报警" if self.alarm else "当前无报警")
        return "，".join(segments) + "。"

    def to_dict(self) -> Dict[str, Any]:
        return {
            attr: _serialize_field_value(getattr(self, attr))
            for attr, _path in self.FIELDS
        }

    def __repr__(self) -> str:
        return f"<StatusSnapshot {json.dumps(self.to_dict(), ensure_ascii=False, sort_keys=True)}>"


class CommandResult:
    """Execution receipt returned after dispatching an OPC UA command."""

    FIELDS: Tuple[Tuple[str, str], ...] = (
        ("request_id", "IVSO/Result/LastRequestId"),
        ("interaction_id", "IVSO/Result/InteractionId"),
        ("bridge_request_id", "IVSO/Result/BridgeRequestId"),
        ("southbound_request_id", "IVSO/Result/SouthboundRequestId"),
        ("command_id", "IVSO/Result/LastCommand"),
        ("code", "IVSO/Result/LastResultCode"),
        ("text", "IVSO/Result/LastResultText"),
        ("time", "IVSO/Result/LastResultTime"),
        ("origin", "IVSO/Result/ResultOrigin"),
        ("forwarded_to_plc", "IVSO/Result/ForwardedToPLC"),
        ("blocked_reason", "IVSO/Result/BlockedReason"),
        ("mechanical_outcome", "IVSO/Result/MechanicalOutcome"),
        ("state_after_timestamp", "IVSO/Result/StateAfterTimestamp"),
    )

    def __init__(self, values: Mapping[str, Any], command: str = "") -> None:
        for attr, node_path in self.FIELDS:
            setattr(self, attr, values.get(node_path))
        self.command: str = command

    @property
    def ok(self) -> bool:
        """True only when accepted AND mechanical execution is confirmed complete."""
        return self.code == 0 and self.mechanical_outcome == 1

    @property
    def accepted(self) -> bool:
        return self.code == 0

    @property
    def unknown(self) -> bool:
        """True when derived from timeout; callers must never auto-retry."""
        return self.origin == 2

    @property
    def code_zh(self) -> str:
        return RESULT_CODE_ZH.get(self.code, f"未知结果码 {self.code}")

    @property
    def blocked_reason_zh(self) -> str:
        if not self.blocked_reason:
            return ""
        return BLOCKED_REASON_ZH.get(
            self.blocked_reason, f"未登记的拦截原因 {self.blocked_reason}"
        )

    @property
    def action_guide_zh(self) -> str:
        return RESULT_CODE_GUIDE_ZH.get(self.code, "请核对设备实际状态后再决定下一步")

    def describe(self) -> str:
        """Generate honest, operator-actionable Chinese speech for the receipt."""
        if self.ok:
            cmd_def = COMMAND_REGISTRY.get(self.command)
            label = cmd_def.label_zh if cmd_def else "操作"
            return f"{label}已完成。"
        if self.unknown:
            return "指令结果未知，请查看设备实际状态。"
        if self.forwarded_to_plc is False:
            reason = self.blocked_reason_zh or self.code_zh
            return f"指令未能下发到设备：{reason}。{self.action_guide_zh}。"
        if self.accepted:
            return "指令已下发，正在执行中。"
        reason = self.blocked_reason_zh or self.code_zh
        return f"执行失败：{reason}。{self.action_guide_zh}。"

    def to_dict(self) -> Dict[str, Any]:
        payload: Dict[str, Any] = {"command": self.command}
        for attr, _path in self.FIELDS:
            payload[attr] = _serialize_field_value(getattr(self, attr))
        return payload

    def __repr__(self) -> str:
        return f"<CommandResult {json.dumps(self.to_dict(), ensure_ascii=False, sort_keys=True)}>"


class Capabilities:
    """Equipment capability bitmask and safety boundary thresholds."""

    FIELDS: Tuple[Tuple[str, str], ...] = (
        ("profile_version", "IVSO/Capabilities/ProfileVersion"),
        ("command_mask", "IVSO/Capabilities/CommandMask"),
        ("supports_quick_stop", "IVSO/Capabilities/SupportsQuickStop"),
        ("supports_speed_delta", "IVSO/Capabilities/SupportsSpeedDelta"),
        ("supports_ramp", "IVSO/Capabilities/SupportsRamp"),
        ("supports_direction", "IVSO/Capabilities/SupportsDirection"),
        ("supports_jog", "IVSO/Capabilities/SupportsJog"),
        ("supports_index_move", "IVSO/Capabilities/SupportsIndexMove"),
        ("supports_auto_cycle", "IVSO/Capabilities/SupportsAutoCycle"),
        ("min_speed_percent", "IVSO/Capabilities/MinSpeedPercent"),
        ("max_speed_percent", "IVSO/Capabilities/MaxSpeedPercent"),
        ("confirm_speed_percent", "IVSO/Capabilities/ConfirmSpeedPercent"),
        ("max_jog_speed_percent", "IVSO/Capabilities/MaxJogSpeedPercent"),
        ("max_jog_duration_ms", "IVSO/Capabilities/MaxJogDurationMs"),
        ("alarm_catalog_version", "IVSO/Capabilities/AlarmCatalogVersion"),
        ("motion_catalog_version", "IVSO/Capabilities/MotionCatalogVersion"),
    )

    _FEATURE_FLAGS: Dict[str, str] = {
        "QuickStop": "supports_quick_stop",
        "ApplySpeedDelta": "supports_speed_delta",
        "ApplyRamp": "supports_ramp",
        "ApplyDirection": "supports_direction",
        "JogStart": "supports_jog",
        "JogReverse": "supports_jog",
        "IndexMove": "supports_index_move",
        "AutoCycleStart": "supports_auto_cycle",
        "AutoCyclePause": "supports_auto_cycle",
        "AutoCycleResume": "supports_auto_cycle",
        "AutoCycleStop": "supports_auto_cycle",
    }

    def __init__(self, values: Mapping[str, Any]) -> None:
        for attr, node_path in self.FIELDS:
            setattr(self, attr, values.get(node_path))
        if self.min_speed_percent is None:
            self.min_speed_percent = 10
        if self.max_speed_percent is None:
            self.max_speed_percent = 100
        if self.confirm_speed_percent is None:
            self.confirm_speed_percent = 80

    def supports(self, command: str) -> bool:
        flag_attr = self._FEATURE_FLAGS.get(command)
        if flag_attr is None:
            return True
        flag_val = getattr(self, flag_attr, None)
        return True if flag_val is None else bool(flag_val)

    def to_dict(self) -> Dict[str, Any]:
        return {attr: getattr(self, attr) for attr, _path in self.FIELDS}


class AlarmList:
    """Active PLC alarm snapshot with parallel-array integrity validation."""

    ALARM_NODES: Tuple[str, ...] = (
        "IVSO/Alarms/Active",
        "IVSO/Alarms/ActiveCount",
        "IVSO/Alarms/ActiveFaultCount",
        "IVSO/Alarms/ActiveCodes",
        "IVSO/Alarms/ActiveSeverities",
        "IVSO/Alarms/ActiveTexts",
        "IVSO/Alarms/ActiveAcked",
        "IVSO/Alarms/ActiveResettable",
        "IVSO/Alarms/HighestSeverity",
        "IVSO/Alarms/SummaryText",
        "IVSO/Alarms/ResetPermitted",
        "IVSO/Alarms/AckRequired",
    )

    def __init__(self, values: Mapping[str, Any]) -> None:
        self.active = values.get("IVSO/Alarms/Active")
        self.count = values.get("IVSO/Alarms/ActiveCount")
        self.fault_count = values.get("IVSO/Alarms/ActiveFaultCount")
        self.codes = list(values.get("IVSO/Alarms/ActiveCodes") or [])
        self.severities = list(values.get("IVSO/Alarms/ActiveSeverities") or [])
        self.texts = list(values.get("IVSO/Alarms/ActiveTexts") or [])
        self.acked = list(values.get("IVSO/Alarms/ActiveAcked") or [])
        self.resettable = list(values.get("IVSO/Alarms/ActiveResettable") or [])
        self.highest_severity = values.get("IVSO/Alarms/HighestSeverity")
        self.summary_text = values.get("IVSO/Alarms/SummaryText")
        self.reset_permitted = values.get("IVSO/Alarms/ResetPermitted")
        self.ack_required = values.get("IVSO/Alarms/AckRequired")

    @property
    def consistent(self) -> bool:
        """Fail closed if parallel alarm metadata arrays have mismatched lengths."""
        lengths = {len(self.codes), len(self.severities), len(self.texts)}
        if self.acked:
            lengths.add(len(self.acked))
        if self.resettable:
            lengths.add(len(self.resettable))
        return len(lengths) <= 1

    def items(self) -> List[Dict[str, Any]]:
        result: List[Dict[str, Any]] = []
        for idx, code in enumerate(self.codes):
            result.append({
                "code": code,
                "zh": ALARM_CODE_ZH.get(code, f"未知报警 {code}（按安全策略处理）"),
                "severity": self.severities[idx] if idx < len(self.severities) else None,
                "text": self.texts[idx] if idx < len(self.texts) else None,
                "acked": self.acked[idx] if idx < len(self.acked) else None,
                "resettable": self.resettable[idx] if idx < len(self.resettable) else None,
            })
        return result

    def describe(self) -> str:
        if not self.consistent:
            return "报警数据不一致，无法确认当前报警情况。"
        if not self.active:
            return "当前没有报警。"
        names = [entry["zh"] for entry in self.items()]
        summary = f"当前有 {len(names)} 条报警：{'、'.join(names)}。"
        if self.reset_permitted is False:
            summary += "故障原因尚未消除，暂时无法复位。"
        return summary


# ---------------------------------------------------------------------------
# Stateless safety validation & confirmation evaluator
# ---------------------------------------------------------------------------

class SafetyRuleEngine:
    """Stateless validator for command parameters and high-risk confirmation rules."""

    @staticmethod
    def validate_parameters(
        command: str,
        params: Optional[Mapping[str, Any]],
        *,
        capabilities_provider: Optional[Callable[[], Any]] = None,
        snapshot_provider: Optional[Callable[[], Any]] = None,
    ) -> Optional[str]:
        """Validate parameter completeness, domain bounds, and cross-field rules.

        Returns a localized Chinese rejection string on violation, or ``None`` if valid.
        """
        args = dict(params or {})
        spec = COMMAND_REGISTRY.get(command)
        if spec is None:
            return f"未知命令 {command}"

        allowed: Dict[str, Tuple[Optional[float], Optional[float]]] = {
            rule.name: (rule.min_value, rule.max_value) for rule in spec.params
        }
        for key in args:
            if key not in allowed:
                label = PARAM_ZH.get(key, key)
                return f"无法执行：当前指令不支持参数「{label}」。请核对指令参数后重新下达。"

        # Command-specific conditional parameter rules
        if command == "IndexMove":
            target = args.get("IndexTarget")
            if target is None:
                return (
                    "指令参数不完整：定长移动需要说明定位目标"
                    "（下一个传感器、出料口或一个节距）。请补充后重说。"
                )
            if "IndexDistanceMm" in args and target != 2:
                return (
                    "无法执行：定位距离只有定位目标为一个节距时才能设置，"
                    "定位到下一个传感器或出料口请勿携带定位距离。"
                )
            if target == 2 and "IndexDistanceMm" not in args:
                return (
                    "指令参数不完整：定位目标为一个节距时必须说明定位距离"
                    "（允许 1 到 2000 毫米）。请补充后重说。"
                )
            required = ["IndexTarget", "IndexTimeoutMs"]
        elif command == "ApplyRamp":
            if "AccelerationTimeMs" not in args and "DecelerationTimeMs" not in args:
                return (
                    "指令参数不完整：调加减速需要说明加速时间"
                    "（允许 500 到 10000 毫秒）或减速时间"
                    "（允许 300 到 10000 毫秒），至少一项。请补充后重说。"
                )
            required = []
        else:
            required = [rule.name for rule in spec.params]

        for req_name in required:
            if req_name not in args:
                label = PARAM_ZH.get(req_name, req_name)
                hint = format_param_range_clause(req_name, allowed.get(req_name))
                return f"指令参数不完整：缺少{label}{hint}。请补充后重说。"

        for key, value in args.items():
            lo, hi = allowed[key]
            out_of_bounds = (lo is not None and value < lo) or (hi is not None and value > hi)
            if not out_of_bounds:
                continue
            if key in PARAM_ENUM_ZH:
                label = PARAM_ZH.get(key, key)
                return f"无法执行：{label}取值无效（{PARAM_ENUM_ZH[key]}）。请核对后重新下达。"
            return format_out_of_range_message(key, value, lo, hi)

        # Relative speed delta must keep the resulting setpoint inside safe limits
        if command == "ApplySpeedDelta" and capabilities_provider and snapshot_provider:
            caps = capabilities_provider()
            current = snapshot_provider().speed_setpoint_active or 0
            delta = args["SpeedDelta"]
            target_speed = current + delta
            if target_speed < caps.min_speed_percent or target_speed > caps.max_speed_percent:
                return (
                    f"无法执行：按当前转速 {current}% 调整 {delta} 百分点后将达到 {target_speed}%，"
                    f"超出允许范围 {caps.min_speed_percent}% 到 {caps.max_speed_percent}%。"
                    "请调整幅度后重新下达。"
                )
        return None

    @staticmethod
    def assess_confirmation(
        command: str,
        params: Optional[Mapping[str, Any]],
        *,
        confirm_speed_percent: int = 80,
        snapshot: Optional[StatusSnapshot] = None,
        snapshot_provider: Optional[Callable[[], Any]] = None,
    ) -> Tuple[bool, str]:
        """Evaluate whether a command requires explicit two-round confirmation."""
        args = dict(params or {})
        spec = COMMAND_REGISTRY.get(command)
        if spec is None:
            return True, "未知命令，按高风险处理"

        policy = spec.confirm_policy
        if policy is None:
            return False, ""

        if policy == "always":
            return True, f"{spec.label_zh}属于高风险动作，需要明确确认"

        if policy == "speed_high":
            target = args.get("SpeedSetpoint")
            if target is not None and target >= confirm_speed_percent:
                return (
                    True,
                    f"目标转速 {target}% 已达到高风险阈值 {confirm_speed_percent}%，需要明确确认",
                )
            return False, ""

        if policy == "delta_high":
            delta = args.get("SpeedDelta")
            snap = snapshot if snapshot is not None else (snapshot_provider() if snapshot_provider else None)
            current = (snap.speed_setpoint_active or 0) if snap is not None else 0
            if delta is not None and (current + delta) >= confirm_speed_percent:
                return (
                    True,
                    f"调整后转速将达到 {current + delta}%，超过高风险阈值 {confirm_speed_percent}%，需要明确确认",
                )
            return False, ""

        if policy == "ramp_fast":
            accel = args.get("AccelerationTimeMs")
            decel = args.get("DecelerationTimeMs")
            triggered: List[str] = []
            if accel is not None and accel < 1000:
                triggered.append(f"加速时间 {accel} 毫秒低于风险阈值 1000 毫秒")
            if decel is not None and decel < 500:
                triggered.append(f"减速时间 {decel} 毫秒低于风险阈值 500 毫秒")
            if triggered:
                return True, f"{'；'.join(triggered)}，需要明确确认"
            return False, ""

        if policy == "jog_risky":
            if args.get("JogDirection") == 1:
                return True, "反向点动属于高风险动作，需要明确确认"
            duration = args.get("JogDurationMs")
            if duration is not None and duration > 1000:
                return True, f"点动时长 {duration} 毫秒超过 1000 毫秒，需要明确确认"
            return False, ""

        if policy == "reverse_start":
            snap = snapshot if snapshot is not None else (snapshot_provider() if snapshot_provider else None)
            if snap is not None and snap.direction_actual == 1:
                return True, "当前方向为反转，反向启动需要明确确认"
            return False, ""

        return False, ""
