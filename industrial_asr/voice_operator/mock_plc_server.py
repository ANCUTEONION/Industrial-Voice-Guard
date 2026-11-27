# Copyright 2026 Industrial-Voice-Guard Contributors
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0

"""Built-in Virtual PLC state machine and OPC UA server for reproducible testing.

Provides two layers:
1. ``PlcStateMachine`` + ``InMemoryOpcUaClient``: zero-network deterministic
   industrial PLC simulator for unit tests, CI pipelines, and headless demos.
2. ``MockPlcOpcUaServer``: standards-compliant ``asyncua`` OPC UA server so the
   Qt/Web consoles or third-party OPC UA tools (e.g. UaExpert) can connect over
   ``opc.tcp://127.0.0.1:4840`` without any proprietary simulator software.
"""

from __future__ import annotations

import asyncio
import datetime
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .protocol_schema import (
    ALARM_CODE_ZH,
    COMMAND_REGISTRY,
    DEFAULT_ENDPOINT,
    DEFAULT_NAMESPACE_URI,
    EQUIPMENT_STATE_ZH,
    MODE_ZH,
    WRITABLE_NODE_TYPE_TAGS,
    coerce_scalar,
)
from .safety_models import (
    AlarmList,
    Capabilities,
    CommandResult,
    CommandValidationError,
    ControlLeaseError,
    DeviceNotReadyError,
    SafetyRuleEngine,
    StatusSnapshot,
)


class PlcStateMachine:
    """Deterministic industrial conveyor/motor PLC state machine with hard interlocks."""

    LEASE_TTL_MS: int = 6000

    def __init__(self, confirm_speed_percent: int = 80) -> None:
        self._lock = threading.RLock()
        self._confirm_speed_percent = confirm_speed_percent
        self._last_heartbeat_seq: int = 0
        self._last_heartbeat_at: float = 0.0
        self._last_request_id: int = 0

        # Active alarms: code -> dict(severity, text, acked, resettable)
        self._alarms: Dict[int, Dict[str, Any]] = {}

        # Internal OPC UA address space mirror
        self.nodes: Dict[str, Any] = {
            # Bridge / gateway health
            "IVSO/Bridge/BridgeState": 10,
            "IVSO/Bridge/SouthboundConnected": True,
            "IVSO/Bridge/SouthboundWatchdogOk": True,
            "IVSO/Bridge/SouthboundDataAgeMs": 10,
            # Session & lease
            "IVSO/Session/AcquireControl": False,
            "IVSO/Session/ReleaseControl": False,
            "IVSO/Session/ClientHeartbeat": 0,
            "IVSO/Session/HasControl": False,
            "IVSO/Session/LeaseRemainingMs": 0,
            # Equipment status
            "IVSO/Status/InterfaceVersion": "1.0.0",
            "IVSO/Status/DataQuality": 2,
            "IVSO/Status/EquipmentState": 20,  # Ready
            "IVSO/Status/Running": False,
            "IVSO/Status/ReadyToStart": True,
            "IVSO/Status/Mode": 0,  # 0=Auto, 1=Manual, 2=Maintenance
            "IVSO/Status/DirectionActual": 0,
            "IVSO/Status/SpeedActual": 0.0,
            "IVSO/Status/SpeedSetpointActive": 50,
            "IVSO/Status/AccelerationTimeActiveMs": 1500,
            "IVSO/Status/DecelerationTimeActiveMs": 1000,
            "IVSO/Status/EStopActive": False,
            "IVSO/Status/DoorClosed": True,
            "IVSO/Status/LightCurtainClear": True,
            "IVSO/Status/DriveReady": True,
            "IVSO/Status/JamDetected": False,
            "IVSO/Status/Alarm": False,
            "IVSO/Status/ProductAtInfeed": False,
            "IVSO/Status/ProductAtOutfeed": False,
            "IVSO/Status/ProcessState": 0,
            "IVSO/Status/AutoCycleState": 0,
            "IVSO/Status/SourceTimestamp": datetime.datetime.utcnow(),
            # Capabilities
            "IVSO/Capabilities/ProfileVersion": "1.0.0",
            "IVSO/Capabilities/CommandMask": 0xFFFF,
            "IVSO/Capabilities/SupportsQuickStop": True,
            "IVSO/Capabilities/SupportsSpeedDelta": True,
            "IVSO/Capabilities/SupportsRamp": True,
            "IVSO/Capabilities/SupportsDirection": True,
            "IVSO/Capabilities/SupportsJog": True,
            "IVSO/Capabilities/SupportsIndexMove": True,
            "IVSO/Capabilities/SupportsAutoCycle": True,
            "IVSO/Capabilities/MinSpeedPercent": 10,
            "IVSO/Capabilities/MaxSpeedPercent": 100,
            "IVSO/Capabilities/ConfirmSpeedPercent": confirm_speed_percent,
            "IVSO/Capabilities/MaxJogSpeedPercent": 20,
            "IVSO/Capabilities/MaxJogDurationMs": 2000,
            "IVSO/Capabilities/AlarmCatalogVersion": "1.0",
            "IVSO/Capabilities/MotionCatalogVersion": "1.0",
            # Alarms
            "IVSO/Alarms/Active": False,
            "IVSO/Alarms/ActiveCount": 0,
            "IVSO/Alarms/ActiveFaultCount": 0,
            "IVSO/Alarms/ActiveCodes": [],
            "IVSO/Alarms/ActiveSeverities": [],
            "IVSO/Alarms/ActiveTexts": [],
            "IVSO/Alarms/ActiveAcked": [],
            "IVSO/Alarms/ActiveResettable": [],
            "IVSO/Alarms/HighestSeverity": 0,
            "IVSO/Alarms/SummaryText": "",
            "IVSO/Alarms/ResetPermitted": False,
            "IVSO/Alarms/AckRequired": False,
            # Command envelope & parameters
            "IVSO/Commands/RequestId": 0,
            "IVSO/Commands/InteractionId": "",
            "IVSO/Commands/ClientCommandTime": datetime.datetime.utcnow(),
            "IVSO/Commands/SafetyConfirmed": False,
            "IVSO/Commands/ConfirmationSessionId": "",
            "IVSO/Commands/SpeedSetpoint": 50,
            "IVSO/Commands/DirectionSetpoint": 0,
            "IVSO/Commands/AckAlarmCode": 0,
            "IVSO/Commands/SpeedDelta": 0,
            "IVSO/Commands/AccelerationTimeMs": 1500,
            "IVSO/Commands/DecelerationTimeMs": 1000,
            "IVSO/Commands/JogDirection": 0,
            "IVSO/Commands/JogSpeed": 10,
            "IVSO/Commands/JogDurationMs": 500,
            "IVSO/Commands/IndexTarget": 0,
            "IVSO/Commands/IndexDistanceMm": 100.0,
            "IVSO/Commands/IndexTimeoutMs": 2000,
            # Result receipt
            "IVSO/Result/LastRequestId": 0,
            "IVSO/Result/InteractionId": "",
            "IVSO/Result/BridgeRequestId": 0,
            "IVSO/Result/SouthboundRequestId": 0,
            "IVSO/Result/LastCommand": 0,
            "IVSO/Result/LastResultCode": 0,
            "IVSO/Result/LastResultText": "",
            "IVSO/Result/LastResultTime": datetime.datetime.utcnow(),
            "IVSO/Result/ResultOrigin": 1,
            "IVSO/Result/ForwardedToPLC": True,
            "IVSO/Result/BlockedReason": "",
            "IVSO/Result/MechanicalOutcome": 0,
            "IVSO/Result/StateAfterTimestamp": datetime.datetime.utcnow(),
        }
        for cmd in COMMAND_REGISTRY:
            self.nodes[f"IVSO/Commands/{cmd}"] = False

        self._refresh_derived_status()

    # ------------------------------------------------------------------
    # Fault & scenario injection API (for demos and tests)
    # ------------------------------------------------------------------

    def inject_estop(self, active: bool) -> None:
        with self._lock:
            self.nodes["IVSO/Status/EStopActive"] = bool(active)
            if active:
                self._force_stop(equipment_state=80)
                self._set_alarm(101, severity=3, resettable=False)
            else:
                self._mark_alarm_resettable(101)
            self._refresh_derived_status()

    def inject_door(self, closed: bool) -> None:
        with self._lock:
            self.nodes["IVSO/Status/DoorClosed"] = bool(closed)
            if not closed:
                self._force_stop(equipment_state=70)
                self._set_alarm(103, severity=2, resettable=False)
            else:
                self._mark_alarm_resettable(103)
            self._refresh_derived_status()

    def inject_light_curtain(self, clear: bool) -> None:
        with self._lock:
            self.nodes["IVSO/Status/LightCurtainClear"] = bool(clear)
            if not clear:
                self._force_stop(equipment_state=70)
                self._set_alarm(105, severity=2, resettable=False)
            else:
                self._mark_alarm_resettable(105)
            self._refresh_derived_status()

    def inject_jam(self, active: bool) -> None:
        with self._lock:
            self.nodes["IVSO/Status/JamDetected"] = bool(active)
            if active:
                self._force_stop(equipment_state=90)
                self._set_alarm(301, severity=2, resettable=True)
            else:
                self._alarms.pop(301, None)
            self._refresh_derived_status()

    def inject_overload(self, active: bool) -> None:
        with self._lock:
            if active:
                self._force_stop(equipment_state=60)
                self._set_alarm(201, severity=2, resettable=True)
            else:
                self._alarms.pop(201, None)
            self._refresh_derived_status()

    def set_mode(self, mode: int) -> None:
        if mode not in (0, 1, 2):
            raise ValueError("Mode must be 0 (Auto), 1 (Manual), or 2 (Maintenance)")
        with self._lock:
            self.nodes["IVSO/Status/Mode"] = int(mode)
            self._refresh_derived_status()

    def _force_stop(self, equipment_state: int) -> None:
        self.nodes["IVSO/Status/Running"] = False
        self.nodes["IVSO/Status/SpeedActual"] = 0.0
        self.nodes["IVSO/Status/AutoCycleState"] = 0
        self.nodes["IVSO/Status/EquipmentState"] = equipment_state

    def _set_alarm(self, code: int, severity: int, resettable: bool) -> None:
        self._alarms[code] = {
            "severity": severity,
            "text": ALARM_CODE_ZH.get(code, f"Alarm {code}"),
            "acked": False,
            "resettable": resettable,
        }

    def _mark_alarm_resettable(self, code: int) -> None:
        if code in self._alarms:
            self._alarms[code]["resettable"] = True

    def _refresh_derived_status(self) -> None:
        # Lease watchdog expiration check
        if self.nodes["IVSO/Session/HasControl"]:
            elapsed_ms = int((time.monotonic() - self._last_heartbeat_at) * 1000)
            remaining = max(0, self.LEASE_TTL_MS - elapsed_ms)
            self.nodes["IVSO/Session/LeaseRemainingMs"] = remaining
            if remaining == 0:
                self.nodes["IVSO/Session/HasControl"] = False
        else:
            self.nodes["IVSO/Session/LeaseRemainingMs"] = 0

        # Sync alarm arrays
        codes = sorted(self._alarms.keys())
        active = len(codes) > 0
        self.nodes["IVSO/Status/Alarm"] = active
        self.nodes["IVSO/Alarms/Active"] = active
        self.nodes["IVSO/Alarms/ActiveCount"] = len(codes)
        self.nodes["IVSO/Alarms/ActiveFaultCount"] = len(codes)
        self.nodes["IVSO/Alarms/ActiveCodes"] = codes
        self.nodes["IVSO/Alarms/ActiveSeverities"] = [self._alarms[c]["severity"] for c in codes]
        self.nodes["IVSO/Alarms/ActiveTexts"] = [self._alarms[c]["text"] for c in codes]
        self.nodes["IVSO/Alarms/ActiveAcked"] = [self._alarms[c]["acked"] for c in codes]
        self.nodes["IVSO/Alarms/ActiveResettable"] = [self._alarms[c]["resettable"] for c in codes]
        self.nodes["IVSO/Alarms/HighestSeverity"] = (
            max((self._alarms[c]["severity"] for c in codes), default=0)
        )
        self.nodes["IVSO/Alarms/SummaryText"] = "；".join(self._alarms[c]["text"] for c in codes)
        self.nodes["IVSO/Alarms/ResetPermitted"] = (
            active
            and not self.nodes["IVSO/Status/EStopActive"]
            and self.nodes["IVSO/Status/DoorClosed"]
            and self.nodes["IVSO/Status/LightCurtainClear"]
            and all(self._alarms[c]["resettable"] for c in codes)
        )
        self.nodes["IVSO/Alarms/AckRequired"] = any(not self._alarms[c]["acked"] for c in codes)

        # Derive equipment state & ReadyToStart
        if self.nodes["IVSO/Status/EStopActive"]:
            self.nodes["IVSO/Status/EquipmentState"] = 80
        elif not self.nodes["IVSO/Status/DoorClosed"] or not self.nodes["IVSO/Status/LightCurtainClear"]:
            self.nodes["IVSO/Status/EquipmentState"] = 70
        elif self.nodes["IVSO/Status/JamDetected"]:
            self.nodes["IVSO/Status/EquipmentState"] = 90
        elif active:
            self.nodes["IVSO/Status/EquipmentState"] = 60
        elif self.nodes["IVSO/Status/Running"]:
            self.nodes["IVSO/Status/EquipmentState"] = 40
        else:
            self.nodes["IVSO/Status/EquipmentState"] = 20

        self.nodes["IVSO/Status/ReadyToStart"] = (
            not self.nodes["IVSO/Status/Running"]
            and not self.nodes["IVSO/Status/EStopActive"]
            and self.nodes["IVSO/Status/DoorClosed"]
            and self.nodes["IVSO/Status/LightCurtainClear"]
            and self.nodes["IVSO/Status/DriveReady"]
            and not active
        )
        self.nodes["IVSO/Status/SourceTimestamp"] = datetime.datetime.utcnow()

    # ------------------------------------------------------------------
    # Node read / write interface
    # ------------------------------------------------------------------

    def read_node(self, node_path: str) -> Any:
        with self._lock:
            self._refresh_derived_status()
            return self.nodes.get(node_path)

    def write_node(self, node_path: str, value: Any) -> None:
        with self._lock:
            prev = self.nodes.get(node_path)
            self.nodes[node_path] = value

            if node_path == "IVSO/Session/AcquireControl" and bool(value) and not bool(prev):
                self.nodes["IVSO/Session/HasControl"] = True
                self._last_heartbeat_at = time.monotonic()
            elif node_path == "IVSO/Session/ReleaseControl" and bool(value):
                self.nodes["IVSO/Session/HasControl"] = False
                self.nodes["IVSO/Session/ReleaseControl"] = False
            elif node_path == "IVSO/Session/ClientHeartbeat":
                if value != self._last_heartbeat_seq and self.nodes["IVSO/Session/HasControl"]:
                    self._last_heartbeat_seq = int(value)
                    self._last_heartbeat_at = time.monotonic()
            elif node_path.startswith("IVSO/Commands/"):
                cmd_name = node_path.split("/", 2)[-1]
                if cmd_name in COMMAND_REGISTRY and bool(value):
                    self._execute_command(cmd_name)
                    self.nodes[node_path] = False

            self._refresh_derived_status()

    def _write_receipt(
        self,
        command: str,
        code: int,
        *,
        forwarded: bool,
        outcome: int,
        blocked_reason: str = "",
        text: str = "",
    ) -> None:
        req_id = int(self.nodes["IVSO/Commands/RequestId"])
        spec = COMMAND_REGISTRY.get(command)
        now = datetime.datetime.utcnow()
        self.nodes["IVSO/Result/LastRequestId"] = req_id
        self.nodes["IVSO/Result/InteractionId"] = str(self.nodes["IVSO/Commands/InteractionId"])
        self.nodes["IVSO/Result/BridgeRequestId"] = req_id
        self.nodes["IVSO/Result/SouthboundRequestId"] = req_id if forwarded else 0
        self.nodes["IVSO/Result/LastCommand"] = spec.command_id if spec else 0
        self.nodes["IVSO/Result/LastResultCode"] = code
        self.nodes["IVSO/Result/LastResultText"] = text
        self.nodes["IVSO/Result/LastResultTime"] = now
        self.nodes["IVSO/Result/ResultOrigin"] = 1 if forwarded else 0
        self.nodes["IVSO/Result/ForwardedToPLC"] = forwarded
        self.nodes["IVSO/Result/BlockedReason"] = blocked_reason
        self.nodes["IVSO/Result/MechanicalOutcome"] = outcome
        self.nodes["IVSO/Result/StateAfterTimestamp"] = now

    def _execute_command(self, command: str) -> None:
        self._refresh_derived_status()
        req_id = int(self.nodes["IVSO/Commands/RequestId"])
        confirmed = bool(self.nodes["IVSO/Commands/SafetyConfirmed"])

        if not self.nodes["IVSO/Session/HasControl"]:
            self._write_receipt(command, 21, forwarded=False, outcome=2, blocked_reason="NO_CONTROL_LEASE")
            return
        if req_id <= self._last_request_id:
            self._write_receipt(command, 16, forwarded=False, outcome=2, blocked_reason="DUPLICATE_REQUEST")
            return
        self._last_request_id = req_id

        # Hard interlock gate on the PLC side
        estop = bool(self.nodes["IVSO/Status/EStopActive"])
        door = bool(self.nodes["IVSO/Status/DoorClosed"])
        curtain = bool(self.nodes["IVSO/Status/LightCurtainClear"])
        alarm = bool(self.nodes["IVSO/Status/Alarm"])
        running = bool(self.nodes["IVSO/Status/Running"])
        mode = int(self.nodes["IVSO/Status/Mode"])

        if command in ("Stop", "QuickStop"):
            self._force_stop(equipment_state=90 if command == "QuickStop" else 20)
            self._write_receipt(command, 0, forwarded=True, outcome=1, text="Stopped")
            return

        if command == "Acknowledge":
            code = int(self.nodes["IVSO/Commands/AckAlarmCode"])
            if code == 0:
                for entry in self._alarms.values():
                    entry["acked"] = True
            elif code in self._alarms:
                self._alarms[code]["acked"] = True
            self._write_receipt(command, 0, forwarded=True, outcome=1, text="Acknowledged")
            return

        if command == "Reset":
            if not self.nodes["IVSO/Alarms/ResetPermitted"] and alarm:
                self._write_receipt(command, 15, forwarded=False, outcome=2, blocked_reason="FAULT_ACTIVE")
                return
            self._alarms.clear()
            self.nodes["IVSO/Status/JamDetected"] = False
            self._write_receipt(command, 0, forwarded=True, outcome=1, text="Reset complete")
            return

        # Interlock checks for all motion / parameter commands
        if estop:
            self._write_receipt(command, 10, forwarded=False, outcome=2, blocked_reason="ESTOP_ACTIVE")
            return
        if not door:
            self._write_receipt(command, 10, forwarded=False, outcome=2, blocked_reason="DOOR_OPEN")
            return
        if not curtain:
            self._write_receipt(command, 10, forwarded=False, outcome=2, blocked_reason="LIGHT_CURTAIN_BLOCKED")
            return

        if command == "JogReverse":
            if mode != 1:
                self._write_receipt(command, 11, forwarded=False, outcome=2, blocked_reason="MODE_NOT_ALLOWED")
                return
            if running:
                self._write_receipt(command, 13, forwarded=False, outcome=2, blocked_reason="NOT_STOPPED")
                return
            if not confirmed:
                self._write_receipt(command, 18, forwarded=False, outcome=2, blocked_reason="CONFIRMATION_REQUIRED")
                return
            self.nodes["IVSO/Status/JamDetected"] = False
            self._alarms.pop(301, None)
            self._write_receipt(command, 0, forwarded=True, outcome=1, text="Jam cleared by JogReverse")
            return

        if alarm:
            self._write_receipt(command, 14, forwarded=False, outcome=2, blocked_reason="FAULT_ACTIVE")
            return

        if command == "Start":
            if int(self.nodes["IVSO/Status/DirectionActual"]) == 1 and not confirmed:
                self._write_receipt(command, 18, forwarded=False, outcome=2, blocked_reason="CONFIRMATION_REQUIRED")
                return
            self.nodes["IVSO/Status/Running"] = True
            self.nodes["IVSO/Status/SpeedActual"] = float(self.nodes["IVSO/Status/SpeedSetpointActive"])
            self._write_receipt(command, 0, forwarded=True, outcome=1, text="Started")
            return

        if command == "ApplySpeed":
            target = int(self.nodes["IVSO/Commands/SpeedSetpoint"])
            if target < 10 or target > 100:
                self._write_receipt(command, 12, forwarded=False, outcome=2, blocked_reason="PARAMETER_OUT_OF_RANGE")
                return
            if target >= self._confirm_speed_percent and not confirmed:
                self._write_receipt(command, 18, forwarded=False, outcome=2, blocked_reason="CONFIRMATION_REQUIRED")
                return
            self.nodes["IVSO/Status/SpeedSetpointActive"] = target
            if running:
                self.nodes["IVSO/Status/SpeedActual"] = float(target)
            self._write_receipt(command, 0, forwarded=True, outcome=1, text=f"Speed={target}%")
            return

        if command == "ApplySpeedDelta":
            delta = int(self.nodes["IVSO/Commands/SpeedDelta"])
            target = int(self.nodes["IVSO/Status/SpeedSetpointActive"]) + delta
            if target < 10 or target > 100:
                self._write_receipt(command, 12, forwarded=False, outcome=2, blocked_reason="PARAMETER_OUT_OF_RANGE")
                return
            if target >= self._confirm_speed_percent and not confirmed:
                self._write_receipt(command, 18, forwarded=False, outcome=2, blocked_reason="CONFIRMATION_REQUIRED")
                return
            self.nodes["IVSO/Status/SpeedSetpointActive"] = target
            if running:
                self.nodes["IVSO/Status/SpeedActual"] = float(target)
            self._write_receipt(command, 0, forwarded=True, outcome=1, text=f"Speed={target}%")
            return

        if command == "ApplyRamp":
            accel = int(self.nodes["IVSO/Commands/AccelerationTimeMs"])
            decel = int(self.nodes["IVSO/Commands/DecelerationTimeMs"])
            if (accel < 1000 or decel < 500) and not confirmed:
                self._write_receipt(command, 18, forwarded=False, outcome=2, blocked_reason="CONFIRMATION_REQUIRED")
                return
            self.nodes["IVSO/Status/AccelerationTimeActiveMs"] = accel
            self.nodes["IVSO/Status/DecelerationTimeActiveMs"] = decel
            self._write_receipt(command, 0, forwarded=True, outcome=1, text="Ramp updated")
            return

        if command == "ApplyDirection":
            if running:
                self._write_receipt(command, 13, forwarded=False, outcome=2, blocked_reason="NOT_STOPPED")
                return
            if not confirmed:
                self._write_receipt(command, 18, forwarded=False, outcome=2, blocked_reason="CONFIRMATION_REQUIRED")
                return
            self.nodes["IVSO/Status/DirectionActual"] = int(self.nodes["IVSO/Commands/DirectionSetpoint"])
            self._write_receipt(command, 0, forwarded=True, outcome=1, text="Direction updated")
            return

        if command == "JogStart":
            if mode != 1:
                self._write_receipt(command, 11, forwarded=False, outcome=2, blocked_reason="MODE_NOT_ALLOWED")
                return
            if running:
                self._write_receipt(command, 13, forwarded=False, outcome=2, blocked_reason="NOT_STOPPED")
                return
            jog_dir = int(self.nodes["IVSO/Commands/JogDirection"])
            jog_dur = int(self.nodes["IVSO/Commands/JogDurationMs"])
            if (jog_dir == 1 or jog_dur > 1000) and not confirmed:
                self._write_receipt(command, 18, forwarded=False, outcome=2, blocked_reason="CONFIRMATION_REQUIRED")
                return
            self._write_receipt(command, 0, forwarded=True, outcome=1, text="Jog completed")
            return

        if command == "IndexMove":
            if running:
                self._write_receipt(command, 13, forwarded=False, outcome=2, blocked_reason="NOT_STOPPED")
                return
            self._write_receipt(command, 0, forwarded=True, outcome=1, text="IndexMove completed")
            return

        if command == "AutoCycleStart":
            self.nodes["IVSO/Status/Running"] = True
            self.nodes["IVSO/Status/AutoCycleState"] = 20
            self.nodes["IVSO/Status/SpeedActual"] = float(self.nodes["IVSO/Status/SpeedSetpointActive"])
            self._write_receipt(command, 0, forwarded=True, outcome=1, text="AutoCycle started")
            return

        if command == "AutoCyclePause":
            self.nodes["IVSO/Status/AutoCycleState"] = 40
            self.nodes["IVSO/Status/Running"] = False
            self.nodes["IVSO/Status/SpeedActual"] = 0.0
            self._write_receipt(command, 0, forwarded=True, outcome=1, text="AutoCycle paused")
            return

        if command == "AutoCycleResume":
            self.nodes["IVSO/Status/AutoCycleState"] = 20
            self.nodes["IVSO/Status/Running"] = True
            self.nodes["IVSO/Status/SpeedActual"] = float(self.nodes["IVSO/Status/SpeedSetpointActive"])
            self._write_receipt(command, 0, forwarded=True, outcome=1, text="AutoCycle resumed")
            return

        if command == "AutoCycleStop":
            self.nodes["IVSO/Status/AutoCycleState"] = 0
            self.nodes["IVSO/Status/Running"] = False
            self.nodes["IVSO/Status/SpeedActual"] = 0.0
            self._write_receipt(command, 0, forwarded=True, outcome=1, text="AutoCycle stopped")
            return

        self._write_receipt(command, 19, forwarded=False, outcome=2, blocked_reason="CAPABILITY_UNSUPPORTED")

    def status_summary(self) -> str:
        with self._lock:
            self._refresh_derived_status()
            eq = EQUIPMENT_STATE_ZH.get(self.nodes["IVSO/Status/EquipmentState"], "未知")
            mode = MODE_ZH.get(self.nodes["IVSO/Status/Mode"], "未知")
            return (
                f"State={eq} | Running={self.nodes['IVSO/Status/Running']} | "
                f"Speed={self.nodes['IVSO/Status/SpeedActual']:.0f}% "
                f"(Set={self.nodes['IVSO/Status/SpeedSetpointActive']}%) | Mode={mode} | "
                f"EStop={self.nodes['IVSO/Status/EStopActive']} | "
                f"Door={self.nodes['IVSO/Status/DoorClosed']} | "
                f"Curtain={self.nodes['IVSO/Status/LightCurtainClear']} | "
                f"Alarm={self.nodes['IVSO/Status/Alarm']} | "
                f"Lease={self.nodes['IVSO/Session/HasControl']}"
            )


class InMemoryOpcUaClient:
    """In-process client bound directly to a ``PlcStateMachine`` (zero sockets)."""

    def __init__(self, plc: Optional[PlcStateMachine] = None, request_id_base: int = 1000) -> None:
        self.plc = plc or PlcStateMachine()
        self._request_id = request_id_base
        self._capabilities: Optional[Capabilities] = None
        self.write_log: List[Dict[str, Any]] = []
        self.on_write: Optional[Callable[[str, Any], None]] = None
        self._connected = False

    def __enter__(self) -> "InMemoryOpcUaClient":
        self.connect()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.disconnect()

    def connect(self) -> None:
        self._connected = True
        self._capabilities = self.read_capabilities()

    def disconnect(self) -> None:
        if self._connected and self.has_control():
            self.release_control()
        self._connected = False

    @property
    def connected(self) -> bool:
        return self._connected

    def read(self, node_path: str) -> Any:
        return self.plc.read_node(node_path)

    def read_many(self, node_paths: Sequence[str]) -> Dict[str, Any]:
        return {p: self.plc.read_node(p) for p in node_paths}

    def write(self, node_path: str, value: Any) -> None:
        tag = WRITABLE_NODE_TYPE_TAGS.get(node_path)
        if tag is None:
            raise CommandValidationError(f"Node '{node_path}' is not writable.")
        coerced = coerce_scalar(value, tag)
        self.plc.write_node(node_path, coerced)
        self.write_log.append({
            "at": datetime.datetime.now().isoformat(),
            "node": node_path,
            "value": coerced.isoformat() if isinstance(coerced, datetime.datetime) else coerced,
        })
        if self.on_write is not None:
            self.on_write(node_path, coerced)

    def acquire_control(self, timeout: float = 5.0, start_heartbeat: bool = False) -> bool:
        self.write("IVSO/Session/AcquireControl", False)
        self.write("IVSO/Session/AcquireControl", True)
        return self.has_control()

    def release_control(self) -> None:
        self.write("IVSO/Session/ReleaseControl", True)

    def has_control(self) -> bool:
        return self.read("IVSO/Session/HasControl") is True

    def snapshot(self) -> StatusSnapshot:
        return StatusSnapshot(self.read_many([p for _a, p in StatusSnapshot.FIELDS]))

    def read_capabilities(self) -> Capabilities:
        return Capabilities(self.read_many([p for _a, p in Capabilities.FIELDS]))

    @property
    def capabilities(self) -> Capabilities:
        if self._capabilities is None:
            self._capabilities = self.read_capabilities()
        return self._capabilities

    def read_alarms(self) -> AlarmList:
        return AlarmList(self.read_many(AlarmList.ALARM_NODES))

    def read_result(self, command: str = "") -> CommandResult:
        return CommandResult(self.read_many([p for _a, p in CommandResult.FIELDS]), command=command)

    def validate_params(self, command: str, params: Optional[Dict[str, Any]] = None) -> Optional[str]:
        return SafetyRuleEngine.validate_parameters(
            command,
            params,
            capabilities_provider=lambda: self.capabilities,
            snapshot_provider=self.snapshot,
        )

    def requires_confirmation(
        self,
        command: str,
        params: Optional[Dict[str, Any]] = None,
        snapshot: Optional[StatusSnapshot] = None,
    ) -> Tuple[bool, str]:
        return SafetyRuleEngine.assess_confirmation(
            command,
            params,
            confirm_speed_percent=self.capabilities.confirm_speed_percent,
            snapshot=snapshot,
            snapshot_provider=self.snapshot,
        )

    def send_command(
        self,
        command: str,
        params: Optional[Dict[str, Any]] = None,
        safety_confirmed: bool = False,
        interaction_id: Optional[str] = None,
        confirmation_session_id: Optional[str] = None,
        require_healthy: bool = True,
        timeout: Optional[float] = None,
    ) -> CommandResult:
        args = dict(params or {})
        err = self.validate_params(command, args)
        if err is not None:
            raise CommandValidationError(err)
        if require_healthy and not self.snapshot().data_trustworthy:
            raise DeviceNotReadyError("Equipment telemetry is untrustworthy.")
        if not self.has_control():
            raise ControlLeaseError("Control lease is not active.")

        self._request_id += 1
        req_id = self._request_id
        self.write("IVSO/Commands/RequestId", req_id)
        self.write("IVSO/Commands/InteractionId", (interaction_id or f"demo-{req_id}")[:64])
        self.write("IVSO/Commands/ClientCommandTime", datetime.datetime.utcnow())
        self.write("IVSO/Commands/SafetyConfirmed", bool(safety_confirmed))
        if confirmation_session_id:
            self.write("IVSO/Commands/ConfirmationSessionId", confirmation_session_id[:64])
        for k, v in args.items():
            self.write(f"IVSO/Commands/{k}", v)
        self.write(f"IVSO/Commands/{command}", True)
        return self.read_result(command=command)

    def reset_write_log(self) -> None:
        self.write_log = []

    @property
    def command_writes(self) -> List[Dict[str, Any]]:
        return [r for r in self.write_log if r["node"].startswith("IVSO/Commands/")]

    @property
    def command_write_count(self) -> int:
        return len(self.command_writes)


class MockPlcOpcUaServer:
    """Standards-compliant ``asyncua`` OPC UA server wrapping ``PlcStateMachine``."""

    def __init__(
        self,
        endpoint: str = DEFAULT_ENDPOINT,
        namespace_uri: str = DEFAULT_NAMESPACE_URI,
        plc: Optional[PlcStateMachine] = None,
    ) -> None:
        self.endpoint = endpoint
        self.namespace_uri = namespace_uri
        self.plc = plc or PlcStateMachine()
        self._stop_event = asyncio.Event()

    @staticmethod
    def _variant_type_for_node(node_path: str, value: Any) -> Any:
        from asyncua import ua
        from .protocol_schema import resolve_variant_type

        if node_path in WRITABLE_NODE_TYPE_TAGS:
            return resolve_variant_type(WRITABLE_NODE_TYPE_TAGS[node_path])
        explicit = {
            "IVSO/Bridge/BridgeState": ua.VariantType.Int32,
            "IVSO/Bridge/SouthboundConnected": ua.VariantType.Boolean,
            "IVSO/Bridge/SouthboundWatchdogOk": ua.VariantType.Boolean,
            "IVSO/Bridge/SouthboundDataAgeMs": ua.VariantType.UInt32,
            "IVSO/Session/HasControl": ua.VariantType.Boolean,
            "IVSO/Session/LeaseRemainingMs": ua.VariantType.UInt32,
            "IVSO/Status/InterfaceVersion": ua.VariantType.String,
            "IVSO/Status/DataQuality": ua.VariantType.Int32,
            "IVSO/Status/EquipmentState": ua.VariantType.Int32,
            "IVSO/Status/Running": ua.VariantType.Boolean,
            "IVSO/Status/ReadyToStart": ua.VariantType.Boolean,
            "IVSO/Status/Mode": ua.VariantType.Int32,
            "IVSO/Status/DirectionActual": ua.VariantType.Int32,
            "IVSO/Status/SpeedActual": ua.VariantType.Double,
            "IVSO/Status/SpeedSetpointActive": ua.VariantType.UInt16,
            "IVSO/Status/AccelerationTimeActiveMs": ua.VariantType.UInt32,
            "IVSO/Status/DecelerationTimeActiveMs": ua.VariantType.UInt32,
            "IVSO/Status/EStopActive": ua.VariantType.Boolean,
            "IVSO/Status/DoorClosed": ua.VariantType.Boolean,
            "IVSO/Status/LightCurtainClear": ua.VariantType.Boolean,
            "IVSO/Status/DriveReady": ua.VariantType.Boolean,
            "IVSO/Status/JamDetected": ua.VariantType.Boolean,
            "IVSO/Status/Alarm": ua.VariantType.Boolean,
            "IVSO/Status/ProductAtInfeed": ua.VariantType.Boolean,
            "IVSO/Status/ProductAtOutfeed": ua.VariantType.Boolean,
            "IVSO/Status/ProcessState": ua.VariantType.Int32,
            "IVSO/Status/AutoCycleState": ua.VariantType.Int32,
            "IVSO/Status/SourceTimestamp": ua.VariantType.DateTime,
            "IVSO/Capabilities/ProfileVersion": ua.VariantType.String,
            "IVSO/Capabilities/CommandMask": ua.VariantType.UInt32,
            "IVSO/Capabilities/MinSpeedPercent": ua.VariantType.UInt16,
            "IVSO/Capabilities/MaxSpeedPercent": ua.VariantType.UInt16,
            "IVSO/Capabilities/ConfirmSpeedPercent": ua.VariantType.UInt16,
            "IVSO/Capabilities/MaxJogSpeedPercent": ua.VariantType.UInt16,
            "IVSO/Capabilities/MaxJogDurationMs": ua.VariantType.UInt32,
            "IVSO/Capabilities/AlarmCatalogVersion": ua.VariantType.String,
            "IVSO/Capabilities/MotionCatalogVersion": ua.VariantType.String,
            "IVSO/Alarms/Active": ua.VariantType.Boolean,
            "IVSO/Alarms/ActiveCount": ua.VariantType.UInt32,
            "IVSO/Alarms/ActiveFaultCount": ua.VariantType.UInt32,
            "IVSO/Alarms/ActiveCodes": ua.VariantType.UInt16,
            "IVSO/Alarms/ActiveSeverities": ua.VariantType.Int32,
            "IVSO/Alarms/ActiveTexts": ua.VariantType.String,
            "IVSO/Alarms/ActiveAcked": ua.VariantType.Boolean,
            "IVSO/Alarms/ActiveResettable": ua.VariantType.Boolean,
            "IVSO/Alarms/HighestSeverity": ua.VariantType.Int32,
            "IVSO/Alarms/SummaryText": ua.VariantType.String,
            "IVSO/Alarms/ResetPermitted": ua.VariantType.Boolean,
            "IVSO/Alarms/AckRequired": ua.VariantType.Boolean,
            "IVSO/Result/LastRequestId": ua.VariantType.UInt32,
            "IVSO/Result/InteractionId": ua.VariantType.String,
            "IVSO/Result/BridgeRequestId": ua.VariantType.UInt32,
            "IVSO/Result/SouthboundRequestId": ua.VariantType.UInt32,
            "IVSO/Result/LastCommand": ua.VariantType.UInt16,
            "IVSO/Result/LastResultCode": ua.VariantType.Int32,
            "IVSO/Result/LastResultText": ua.VariantType.String,
            "IVSO/Result/LastResultTime": ua.VariantType.DateTime,
            "IVSO/Result/ResultOrigin": ua.VariantType.Int32,
            "IVSO/Result/ForwardedToPLC": ua.VariantType.Boolean,
            "IVSO/Result/BlockedReason": ua.VariantType.String,
            "IVSO/Result/MechanicalOutcome": ua.VariantType.Int32,
            "IVSO/Result/StateAfterTimestamp": ua.VariantType.DateTime,
        }
        if node_path in explicit:
            return explicit[node_path]
        if isinstance(value, bool):
            return ua.VariantType.Boolean
        if isinstance(value, int):
            return ua.VariantType.Int32
        if isinstance(value, float):
            return ua.VariantType.Double
        return ua.VariantType.String

    async def serve(self, on_ready: Optional[Callable[[], None]] = None) -> None:
        from asyncua import Server, ua

        server = Server()
        await server.init()
        server.set_endpoint(self.endpoint)
        server.set_server_name("Industrial-Voice-Guard Mock PLC Server")
        ns_idx = await server.register_namespace(self.namespace_uri)

        objects = server.nodes.objects
        root_folder = await objects.add_folder(ns_idx, "IVSO")
        group_folders: Dict[str, Any] = {}
        opc_nodes: Dict[str, Any] = {}
        node_vtypes: Dict[str, Any] = {}
        last_seen: Dict[str, Any] = {}

        for node_path, initial_val in self.plc.nodes.items():
            parts = node_path.split("/")
            group_name = parts[1]
            leaf_name = parts[2]
            if group_name not in group_folders:
                group_folders[group_name] = await root_folder.add_folder(ns_idx, group_name)
            node_id = ua.NodeId(node_path, ns_idx, ua.NodeIdType.String)
            vtype = self._variant_type_for_node(node_path, initial_val)
            var = await group_folders[group_name].add_variable(
                node_id,
                leaf_name,
                ua.Variant(initial_val, vtype),
                varianttype=vtype,
            )
            if node_path in WRITABLE_NODE_TYPE_TAGS:
                await var.set_writable()
            opc_nodes[node_path] = var
            node_vtypes[node_path] = vtype
            last_seen[node_path] = list(initial_val) if isinstance(initial_val, list) else initial_val

        async with server:
            if on_ready is not None:
                on_ready()
            non_trigger_writable = [
                p for p in WRITABLE_NODE_TYPE_TAGS if p.split("/")[-1] not in COMMAND_REGISTRY
            ]
            trigger_writable = [
                p for p in WRITABLE_NODE_TYPE_TAGS if p.split("/")[-1] in COMMAND_REGISTRY
            ]
            while not self._stop_event.is_set():
                # 1. Sync session & command envelope/parameter writes first
                for path in non_trigger_writable:
                    val = await opc_nodes[path].read_value()
                    if val != last_seen[path]:
                        self.plc.write_node(path, val)
                        updated = self.plc.read_node(path)
                        if updated != val:
                            await opc_nodes[path].write_value(ua.Variant(updated, node_vtypes[path]))
                        last_seen[path] = list(updated) if isinstance(updated, list) else updated

                # 2. Check command trigger bits and reset them on the OPC UA node immediately
                for path in trigger_writable:
                    val = await opc_nodes[path].read_value()
                    if bool(val) and not bool(last_seen[path]):
                        # Re-read all non-trigger writable nodes so parameters written just
                        # before the trigger bit are guaranteed visible to the PLC state machine.
                        for param_path in non_trigger_writable:
                            pval = await opc_nodes[param_path].read_value()
                            if pval != last_seen[param_path]:
                                self.plc.write_node(param_path, pval)
                                last_seen[param_path] = list(pval) if isinstance(pval, list) else pval
                        self.plc.write_node(path, True)
                        await opc_nodes[path].write_value(ua.Variant(False, node_vtypes[path]))
                        last_seen[path] = False

                # 3. Push updated PLC status/alarms/receipts back to OPC UA address space
                self.plc._refresh_derived_status()
                for path, node in opc_nodes.items():
                    current = self.plc.nodes[path]
                    if current != last_seen[path]:
                        await node.write_value(ua.Variant(current, node_vtypes[path]))
                        last_seen[path] = list(current) if isinstance(current, list) else current

                await asyncio.sleep(0.05)

    def request_stop(self) -> None:
        self._stop_event.set()
