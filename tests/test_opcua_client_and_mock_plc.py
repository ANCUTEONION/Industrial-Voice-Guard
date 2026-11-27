# Copyright 2026 Industrial-Voice-Guard Contributors
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0

"""End-to-end safety and protocol tests for IndustrialOpcUaClient and Mock PLC."""

from __future__ import annotations

import pytest

from industrial_asr.voice_operator.mock_plc_server import (
    InMemoryOpcUaClient,
    PlcStateMachine,
)
from industrial_asr.voice_operator.protocol_schema import (
    COMMAND_REGISTRY,
    DEFAULT_NAMESPACE_URI,
    param_display_text,
)
from industrial_asr.voice_operator.safety_models import (
    CommandValidationError,
    ControlLeaseError,
    SafetyRuleEngine,
)


def test_protocol_schema_registers_all_16_commands():
    assert len(COMMAND_REGISTRY) == 16
    assert DEFAULT_NAMESPACE_URI == "urn:industrial-voice-guard:opcua:v1"
    assert param_display_text("DirectionSetpoint", 1) == "反转"
    assert param_display_text("SpeedSetpoint", 75) == "75%"
    assert param_display_text("AccelerationTimeMs", 800) == "800 毫秒"


def test_mock_plc_requires_control_lease_before_dispatch():
    plc = PlcStateMachine()
    client = InMemoryOpcUaClient(plc)
    client.connect()
    with pytest.raises(ControlLeaseError):
        client.send_command("Start")
    assert client.command_write_count == 0


def test_mock_plc_atomic_three_phase_write_order():
    plc = PlcStateMachine()
    with InMemoryOpcUaClient(plc) as client:
        assert client.acquire_control() is True
        client.reset_write_log()
        result = client.send_command("ApplySpeed", {"SpeedSetpoint": 65})
        assert result.ok is True
        nodes_written = [entry["node"] for entry in client.command_writes]
        assert nodes_written[0] == "IVSO/Commands/RequestId"
        assert "IVSO/Commands/SpeedSetpoint" in nodes_written
        # Trigger node MUST always be written individually and last
        assert nodes_written[-1] == "IVSO/Commands/ApplySpeed"
        assert client.snapshot().speed_setpoint_active == 65


def test_mock_plc_enforces_hard_interlocks_and_recovery():
    plc = PlcStateMachine()
    with InMemoryOpcUaClient(plc) as client:
        client.acquire_control()
        assert client.send_command("Start").ok is True
        assert client.snapshot().running is True

        # E-Stop immediately halts equipment and blocks restart
        plc.inject_estop(True)
        snap = client.snapshot()
        assert snap.running is False
        assert snap.estop_active is True
        assert snap.equipment_state == 80
        res = client.send_command("Start")
        assert res.ok is False
        assert res.code == 10
        assert res.blocked_reason == "ESTOP_ACTIVE"

        # Reset fails while E-Stop is still latched
        assert client.send_command("Reset").code == 15

        # Release E-Stop -> Reset -> Start succeeds
        plc.inject_estop(False)
        assert client.send_command("Reset").ok is True
        assert client.send_command("Start").ok is True


def test_mock_plc_high_risk_confirmation_enforcement():
    plc = PlcStateMachine(confirm_speed_percent=80)
    with InMemoryOpcUaClient(plc) as client:
        client.acquire_control()
        client.send_command("Start")

        # Without safety_confirmed=True, PLC rejects >=80% speed
        unconfirmed = client.send_command("ApplySpeed", {"SpeedSetpoint": 90}, safety_confirmed=False)
        assert unconfirmed.ok is False
        assert unconfirmed.code == 18

        # With safety_confirmed=True, command succeeds
        confirmed = client.send_command("ApplySpeed", {"SpeedSetpoint": 90}, safety_confirmed=True)
        assert confirmed.ok is True
        assert client.snapshot().speed_actual == 90.0


def test_mock_plc_jam_recovery_via_manual_jog_reverse():
    plc = PlcStateMachine()
    with InMemoryOpcUaClient(plc) as client:
        client.acquire_control()
        plc.inject_jam(True)
        assert client.snapshot().jam_detected is True
        assert client.snapshot().alarm is True

        # Blocked in Auto mode
        assert client.send_command("JogReverse", safety_confirmed=True).code == 11

        # Permitted in Manual mode with explicit confirmation
        plc.set_mode(1)
        res = client.send_command("JogReverse", safety_confirmed=True)
        assert res.ok is True
        assert client.snapshot().jam_detected is False
        assert client.snapshot().alarm is False


def test_client_blocks_out_of_range_before_any_opcua_write():
    plc = PlcStateMachine()
    with InMemoryOpcUaClient(plc) as client:
        client.acquire_control()
        client.reset_write_log()
        with pytest.raises(CommandValidationError):
            client.send_command("ApplySpeed", {"SpeedSetpoint": 150})
        assert client.command_write_count == 0


def test_stateless_rule_engine_confirmation_policies():
    need, reason = SafetyRuleEngine.assess_confirmation("ApplySpeed", {"SpeedSetpoint": 85})
    assert need is True and "85%" in reason

    need_low, _ = SafetyRuleEngine.assess_confirmation("ApplySpeed", {"SpeedSetpoint": 60})
    assert need_low is False

    need_ramp, ramp_reason = SafetyRuleEngine.assess_confirmation(
        "ApplyRamp", {"AccelerationTimeMs": 700, "DecelerationTimeMs": 400}
    )
    assert need_ramp is True
    assert "加速时间 700 毫秒" in ramp_reason and "减速时间 400 毫秒" in ramp_reason
