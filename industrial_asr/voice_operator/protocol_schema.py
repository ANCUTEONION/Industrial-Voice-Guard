# Copyright 2026 Industrial-Voice-Guard Contributors
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0

"""Declarative industrial OPC UA protocol schema and localized operator catalogs.

This module defines the typed command/parameter rules, writable node type tags,
and operator-facing Chinese diagnostic catalogs used by the safety gate engine
and OPC UA transport layer.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional, Tuple

# Default connection and safety timing constants (overridable via config.yaml)
DEFAULT_ENDPOINT: str = "opc.tcp://127.0.0.1:4840"
DEFAULT_NAMESPACE_URI: str = "urn:industrial-voice-guard:opcua:v1"
STALE_DATA_MS: int = 2000
HEARTBEAT_INTERVAL_S: float = 2.0
RESULT_TIMEOUT_S: float = 2.0


@dataclass(frozen=True)
class ParameterRule:
    """Validation and display metadata for a single command parameter."""

    name: str
    label_zh: str
    unit_zh: str = ""
    min_value: Optional[float] = None
    max_value: Optional[float] = None
    enum_labels: Optional[Mapping[int, str]] = None

    @property
    def enum_hint_zh(self) -> Optional[str]:
        if not self.enum_labels:
            return None
        return "，".join(f"{k}={v}" for k, v in self.enum_labels.items())

    def format_value(self, value: Any) -> str:
        if self.enum_labels is not None and value in self.enum_labels:
            return self.enum_labels[value]
        return self.format_numeric(value)

    def format_numeric(self, value: Any) -> str:
        if not self.unit_zh:
            return str(value)
        if self.unit_zh == "%":
            return f"{value}%"
        return f"{value} {self.unit_zh}"

    def format_bounds(self, lo: Optional[float] = None, hi: Optional[float] = None) -> str:
        low = self.min_value if lo is None else lo
        high = self.max_value if hi is None else hi
        if self.unit_zh == "%":
            return f"{low}% 到 {high}%"
        if self.unit_zh:
            return f"{low} 到 {high} {self.unit_zh}"
        return f"{low} 到 {high}"


@dataclass(frozen=True)
class CommandDefinition:
    """Declarative specification for one industrial control command."""

    name: str
    command_id: int
    label_zh: str
    params: Tuple[ParameterRule, ...] = ()
    confirm_policy: Optional[str] = None

    def to_legacy_dict(self) -> Dict[str, Any]:
        return {
            "id": self.command_id,
            "zh": self.label_zh,
            "params": [(p.name, p.min_value, p.max_value) for p in self.params],
            "confirm": self.confirm_policy,
        }


# ---------------------------------------------------------------------------
# Typed parameter rules
# ---------------------------------------------------------------------------

_DIRECTION_ENUM: Dict[int, str] = {0: "正转", 1: "反转"}
_INDEX_TARGET_ENUM: Dict[int, str] = {0: "下一个传感器", 1: "出料口", 2: "一个节距"}

PARAMETER_REGISTRY: Dict[str, ParameterRule] = {
    "SpeedSetpoint": ParameterRule("SpeedSetpoint", "目标转速", "%", 10, 100),
    "DirectionSetpoint": ParameterRule(
        "DirectionSetpoint", "目标方向", "", 0, 1, _DIRECTION_ENUM
    ),
    "AckAlarmCode": ParameterRule("AckAlarmCode", "报警码", "", 0, 65535),
    "SpeedDelta": ParameterRule("SpeedDelta", "转速调整量", "百分点", -50, 50),
    "AccelerationTimeMs": ParameterRule(
        "AccelerationTimeMs", "加速时间", "毫秒", 500, 10000
    ),
    "DecelerationTimeMs": ParameterRule(
        "DecelerationTimeMs", "减速时间", "毫秒", 300, 10000
    ),
    "JogDirection": ParameterRule("JogDirection", "点动方向", "", 0, 1, _DIRECTION_ENUM),
    "JogSpeed": ParameterRule("JogSpeed", "点动速度", "%", 5, 20),
    "JogDurationMs": ParameterRule("JogDurationMs", "点动时长", "毫秒", 100, 2000),
    "IndexTarget": ParameterRule(
        "IndexTarget", "定位目标", "", 0, 2, _INDEX_TARGET_ENUM
    ),
    "IndexDistanceMm": ParameterRule("IndexDistanceMm", "定位距离", "毫米", 1, 2000),
    "IndexTimeoutMs": ParameterRule("IndexTimeoutMs", "定位超时时间", "毫秒", 500, 10000),
}


# ---------------------------------------------------------------------------
# 16 industrial motion & cycle commands
# ---------------------------------------------------------------------------

def _p(*names: str) -> Tuple[ParameterRule, ...]:
    return tuple(PARAMETER_REGISTRY[n] for n in names)


COMMAND_REGISTRY: Dict[str, CommandDefinition] = {
    "Start": CommandDefinition("Start", 1, "启动", (), "reverse_start"),
    "Stop": CommandDefinition("Stop", 2, "停止", (), None),
    "Reset": CommandDefinition("Reset", 3, "复位报警", (), None),
    "ApplySpeed": CommandDefinition("ApplySpeed", 4, "调整转速", _p("SpeedSetpoint"), "speed_high"),
    "ApplyDirection": CommandDefinition("ApplyDirection", 5, "换向", _p("DirectionSetpoint"), "always"),
    "JogReverse": CommandDefinition("JogReverse", 6, "反向点动", (), "always"),
    "Acknowledge": CommandDefinition("Acknowledge", 7, "确认报警", _p("AckAlarmCode"), None),
    "QuickStop": CommandDefinition("QuickStop", 8, "快速停车", (), None),
    "ApplySpeedDelta": CommandDefinition("ApplySpeedDelta", 9, "相对调速", _p("SpeedDelta"), "delta_high"),
    "ApplyRamp": CommandDefinition(
        "ApplyRamp", 10, "调整加减速时间", _p("AccelerationTimeMs", "DecelerationTimeMs"), "ramp_fast"
    ),
    "JogStart": CommandDefinition(
        "JogStart", 11, "点动", _p("JogDirection", "JogSpeed", "JogDurationMs"), "jog_risky"
    ),
    "IndexMove": CommandDefinition(
        "IndexMove", 12, "定长移动", _p("IndexTarget", "IndexTimeoutMs", "IndexDistanceMm"), None
    ),
    "AutoCycleStart": CommandDefinition("AutoCycleStart", 13, "启动自动循环", (), None),
    "AutoCyclePause": CommandDefinition("AutoCyclePause", 14, "暂停自动循环", (), None),
    "AutoCycleResume": CommandDefinition("AutoCycleResume", 15, "恢复自动循环", (), None),
    "AutoCycleStop": CommandDefinition("AutoCycleStop", 16, "停止自动循环", (), None),
}

# Exported compatibility dictionaries derived from typed registry
COMMAND_SPECS: Dict[str, Dict[str, Any]] = {
    name: spec.to_legacy_dict() for name, spec in COMMAND_REGISTRY.items()
}
PARAM_ZH: Dict[str, str] = {k: v.label_zh for k, v in PARAMETER_REGISTRY.items()}
PARAM_UNIT_ZH: Dict[str, str] = {k: v.unit_zh for k, v in PARAMETER_REGISTRY.items() if v.unit_zh}
PARAM_ENUM_ZH: Dict[str, str] = {
    k: v.enum_hint_zh for k, v in PARAMETER_REGISTRY.items() if v.enum_hint_zh is not None
}
PARAM_ENUM_VALUE_ZH: Dict[str, Dict[int, str]] = {
    k: dict(v.enum_labels) for k, v in PARAMETER_REGISTRY.items() if v.enum_labels is not None
}

# Writable OPC UA node scalar type tags (resolved to asyncua.ua.VariantType lazily)
WRITABLE_NODE_TYPE_TAGS: Dict[str, str] = {
    # Session control & heartbeat
    "IVSO/Session/AcquireControl": "bool",
    "IVSO/Session/ReleaseControl": "bool",
    "IVSO/Session/ClientHeartbeat": "uint32",
    # Command envelope metadata
    "IVSO/Commands/RequestId": "uint32",
    "IVSO/Commands/InteractionId": "string",
    "IVSO/Commands/ClientCommandTime": "datetime",
    "IVSO/Commands/SafetyConfirmed": "bool",
    "IVSO/Commands/ConfirmationSessionId": "string",
    # Command parameters
    "IVSO/Commands/SpeedSetpoint": "uint16",
    "IVSO/Commands/DirectionSetpoint": "int32",
    "IVSO/Commands/AckAlarmCode": "uint16",
    "IVSO/Commands/SpeedDelta": "int16",
    "IVSO/Commands/AccelerationTimeMs": "uint32",
    "IVSO/Commands/DecelerationTimeMs": "uint32",
    "IVSO/Commands/JogDirection": "int32",
    "IVSO/Commands/JogSpeed": "uint16",
    "IVSO/Commands/JogDurationMs": "uint32",
    "IVSO/Commands/IndexTarget": "int32",
    "IVSO/Commands/IndexDistanceMm": "float",
    "IVSO/Commands/IndexTimeoutMs": "uint32",
    # Command trigger bits (always written individually as the final step)
    **{f"IVSO/Commands/{cmd}": "bool" for cmd in COMMAND_REGISTRY},
}


def resolve_variant_type(tag: str) -> Any:
    """Resolve an abstract scalar type tag into an ``asyncua.ua.VariantType``."""
    from asyncua import ua

    mapping = {
        "bool": ua.VariantType.Boolean,
        "int16": ua.VariantType.Int16,
        "uint16": ua.VariantType.UInt16,
        "int32": ua.VariantType.Int32,
        "uint32": ua.VariantType.UInt32,
        "uint64": ua.VariantType.UInt64,
        "float": ua.VariantType.Float,
        "double": ua.VariantType.Double,
        "string": ua.VariantType.String,
        "datetime": ua.VariantType.DateTime,
    }
    if tag not in mapping:
        raise ValueError(f"Unsupported OPC UA scalar tag: {tag}")
    return mapping[tag]


def coerce_scalar(value: Any, tag: str) -> Any:
    """Coerce a Python value to match the OPC UA scalar tag strictly."""
    if tag == "bool":
        return bool(value)
    if tag in {"int16", "uint16", "int32", "uint32", "uint64"}:
        return int(value)
    if tag in {"float", "double"}:
        return float(value)
    if tag == "string":
        return "" if value is None else str(value)
    return value


# ---------------------------------------------------------------------------
# Operator-facing display helpers
# ---------------------------------------------------------------------------

def param_display_text(name: str, value: Any) -> str:
    """Format a parameter value using Chinese enum semantics or physical units."""
    rule = PARAMETER_REGISTRY.get(name)
    if rule is None:
        return str(value)
    return rule.format_value(value)


def format_param_range_clause(name: str, bounds: Optional[Tuple[Optional[float], Optional[float]]]) -> str:
    """Return a parenthetical Chinese range hint for missing-parameter prompts."""
    if not bounds or bounds[0] is None or bounds[1] is None:
        return ""
    rule = PARAMETER_REGISTRY.get(name)
    lo, hi = bounds
    if rule is not None:
        return f"（允许 {rule.format_bounds(lo, hi)}）"
    return f"（允许 {lo} 到 {hi}）"


def format_out_of_range_message(name: str, value: Any, lo: Optional[float], hi: Optional[float]) -> str:
    """Build a complete Chinese rejection prompt for an out-of-range parameter."""
    rule = PARAMETER_REGISTRY.get(name)
    label = rule.label_zh if rule else name
    val_text = rule.format_numeric(value) if rule else str(value)
    bounds_text = rule.format_bounds(lo, hi) if rule else f"{lo} 到 {hi}"
    return (
        f"无法执行：{label} {val_text}，超出允许范围，允许范围是 {bounds_text}。"
        "请调整参数后重新下达指令。"
    )


# ---------------------------------------------------------------------------
# Status, result, and alarm code catalogs (Chinese operator feedback)
# ---------------------------------------------------------------------------

EQUIPMENT_STATE_ZH: Dict[int, str] = {
    0: "离线",
    10: "已停止",
    20: "待机就绪",
    30: "启动中",
    40: "运行中",
    50: "停止中",
    60: "故障",
    70: "联锁保护中",
    80: "急停状态",
    90: "快速停车状态",
}

BRIDGE_STATE_ZH: Dict[int, str] = {
    0: "启动中",
    10: "就绪",
    20: "降级运行",
    30: "安全离线",
    40: "回放中",
}

DATA_QUALITY_ZH: Dict[int, str] = {0: "坏", 1: "不确定", 2: "好"}
MODE_ZH: Dict[int, str] = {0: "自动", 1: "手动", 2: "维护"}
DIRECTION_ZH: Dict[int, str] = {0: "正转", 1: "反转"}

PROCESS_STATE_ZH: Dict[int, str] = {
    0: "空",
    10: "入口有料",
    20: "输送中",
    30: "出口有料",
    40: "堵塞",
}

AUTO_CYCLE_STATE_ZH: Dict[int, str] = {
    0: "空闲",
    10: "启动中",
    20: "运行",
    30: "暂停中",
    40: "已暂停",
    50: "停止中",
    60: "故障",
}

RESULT_ORIGIN_ZH: Dict[int, str] = {
    0: "网关判定",
    1: "PLC 返回",
    2: "超时推导（结果未知）",
}

MECHANICAL_OUTCOME_ZH: Dict[int, str] = {
    0: "未知",
    1: "已完成",
    2: "未完成",
    3: "被中断",
}

RESULT_CODE_ZH: Dict[int, str] = {
    0: "成功",
    10: "被安全联锁拒绝",
    11: "当前模式不允许",
    12: "参数越界",
    13: "设备未停稳",
    14: "存在活动报警",
    15: "当前不可复位",
    16: "重复的请求编号",
    17: "上一条指令尚未完成",
    18: "需要明确确认",
    19: "当前不支持该动作",
    20: "被安全策略拦截",
    21: "没有控制租约",
    22: "PLC 不可用",
    23: "映射配置错误",
    24: "控制租约已丢失",
    25: "参数集非法",
    26: "访问被限流",
    27: "看门狗未就绪",
    28: "已被停止指令取消",
    29: "时序超时",
    30: "确认已过期",
    31: "所需传感器不可用",
    32: "当前模式不支持",
    33: "身份未激活",
    99: "内部错误",
}

RESULT_CODE_GUIDE_ZH: Dict[int, str] = {
    10: "请检查急停、安全门、光幕和驱动器状态，排除问题后重新下达",
    11: "请在设备侧切换到正确模式后重新下达，系统不会自动切换模式",
    12: "请调整参数到允许范围内后重新下达",
    13: "请先停止并等待设备完全停稳后再重新下达",
    14: "请先处理当前报警，再重新下达指令",
    15: "故障原因尚未消除，当前不能复位，请先排除故障",
    16: "该指令刚才已提交过，请勿重复下达",
    17: "请等待上一条指令完成后再下达新指令",
    18: "该操作需要明确确认，请说「确认」后再执行",
    19: "当前配置不支持该动作",
    20: "请根据拦截原因处理后重新下达",
    21: "语音通道已失去控制权，请重新申请控制租约后重新下达",
    22: "PLC 不可用，请停止语音操作并检查通信",
    23: "系统映射配置错误，请停止语音操作并联系工作人员",
    24: "控制租约已丢失，请重新建立连接后重新下达",
    25: "请核对指令参数是否完整、是否有冲突后重新下达",
    26: "访问过于频繁被限流，请稍后再试",
    27: "看门狗未就绪，禁止运动，请检查系统状态",
    28: "指令已被停止指令取消，未执行，请重新确认设备状态",
    29: "指令时序超时，请查看设备实际状态后再决定，系统不会自动重试",
    30: "确认已过期，请重新下达指令并重新确认",
    31: "该动作所需的传感器当前不可用，请检查传感器",
    32: "当前模式不支持该动作，请切换模式后重试",
    33: "身份未激活，请检查身份配置",
    99: "系统内部错误，请停止语音操作并联系工作人员",
}

COMMAND_REQUIRED_MODE_ZH: Dict[str, str] = {
    "JogStart": "手动",
    "JogReverse": "手动",
}

BLOCKED_REASON_ZH: Dict[str, str] = {
    "NO_CONTROL_LEASE": "没有控制租约",
    "PLC_OFFLINE": "PLC 离线",
    "DATA_STALE": "状态数据已过期",
    "DATA_QUALITY_BAD": "状态数据质量不可信",
    "WATCHDOG_NOT_READY": "看门狗未就绪",
    "ESTOP_ACTIVE": "急停处于激活状态",
    "DOOR_OPEN": "安全门未关闭",
    "LIGHT_CURTAIN_BLOCKED": "光幕被遮挡",
    "DRIVE_NOT_READY": "驱动器未就绪",
    "FAULT_ACTIVE": "存在活动故障",
    "MODE_NOT_ALLOWED": "当前模式不允许该操作",
    "NOT_STOPPED": "设备尚未停稳",
    "CONFIRMATION_REQUIRED": "需要操作员明确确认",
    "PARAMETER_OUT_OF_RANGE": "参数超出允许范围",
    "PARAMETER_MISSING": "缺少必需参数",
    "PARAMETER_CONFLICT": "参数之间存在冲突",
    "DUPLICATE_REQUEST": "重复的请求",
    "COMMAND_BUSY": "上一条指令尚未完成",
    "CAPABILITY_UNSUPPORTED": "当前配置不支持该能力",
    "AUDIT_UNAVAILABLE": "审计功能不可用",
}

ALARM_CODE_ZH: Dict[int, str] = {
    101: "急停激活",
    102: "安全回路通道不一致",
    103: "安全门打开",
    104: "安全门锁定失败",
    105: "光幕遮挡",
    106: "意外重启抑制",
    201: "驱动过载",
    202: "电机过温",
    203: "超速",
    204: "速度偏差",
    205: "启动失败",
    206: "堵转或失速",
    207: "编码器反馈丢失",
    208: "缺相或电流不平衡",
    209: "驱动电源异常",
    210: "PLC 与变频器通信故障",
    301: "输送堵料",
    302: "传感器状态矛盾",
    303: "工件输送超时",
    304: "上料缺件",
    305: "出口积料",
    306: "入口传感器常导通",
    307: "出口传感器无响应",
    308: "工件计数不一致",
    403: "制动器释放失败",
    404: "塔灯或蜂鸣器反馈故障",
    501: "维护周期到期",
    502: "振动偏高",
    503: "控制柜温度高",
    504: "润滑不足",
}
