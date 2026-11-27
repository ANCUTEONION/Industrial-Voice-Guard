from types import SimpleNamespace

from industrial_asr.voice_operator.voice_loop import (
    _result_speech_with_state,
    answer_query,
)


def _snapshot(**overrides):
    values = dict(
        data_trustworthy=True, running=True, equipment_state=40,
        speed_actual=60.0, speed_setpoint_active=60, mode=0,
        direction_actual=0, estop_active=True, door_closed=True,
        light_curtain_clear=True,
    )
    values.update(overrides)
    return SimpleNamespace(**values)


def test_status_query_does_not_speak_start_refusal():
    alarms = SimpleNamespace(consistent=True, active=False, items=lambda: [])
    text = answer_query("\u73b0\u5728\u8bbe\u5907\u5728\u8fd0\u884c\u5417\uff1f\u8f6c\u901f\u591a\u5c11\uff1f", _snapshot(), alarms)
    assert "\u8bbe\u5907\u6b63\u5728\u8fd0\u884c" in text
    assert "\u5b9e\u9645\u8f6c\u901f 60%" in text
    assert "\u6025\u505c" not in text
    assert "\u65e0\u6cd5\u6267\u884c" not in text


def test_confirmed_speed_speech_includes_actual_speed(monkeypatch):
    class Result:
        command = "ApplySpeed"
        ok = True

        def describe(self):
            return "\u8c03\u6574\u8f6c\u901f\u5df2\u5b8c\u6210\u3002"

    client = SimpleNamespace(snapshot=lambda: _snapshot(speed_actual=85.0))
    monkeypatch.setattr("industrial_asr.voice_operator.voice_loop.time.sleep", lambda _seconds: None)
    speech = _result_speech_with_state(client, Result())
    assert speech == "\u8c03\u6574\u8f6c\u901f\u5df2\u5b8c\u6210\uff0c\u5f53\u524d\u5b9e\u9645\u8f6c\u901f85%\u3002"


def test_speed_setpoint_does_not_claim_stopped_motor_is_running(monkeypatch):
    class Result:
        command = "ApplySpeed"
        ok = True
        accepted = True
        forwarded_to_plc = True

        def describe(self):
            return "\u6307\u4ee4\u5df2\u4e0b\u53d1\uff0c\u6b63\u5728\u6267\u884c\u4e2d\u3002"

    client = SimpleNamespace(snapshot=lambda: _snapshot(
        running=False, equipment_state=10, speed_actual=0.0))
    monkeypatch.setattr("industrial_asr.voice_operator.voice_loop.time.sleep", lambda _seconds: None)
    speech = _result_speech_with_state(
        client, Result(), {"SpeedSetpoint": 60})
    assert "\u76ee\u6807\u8f6c\u901f\u5df2\u8bbe\u7f6e\u4e3a60%" in speech
    assert "\u5f53\u524d\u672a\u8fd0\u884c" in speech
    assert "\u5b9e\u9645\u8f6c\u901f\u4e3a0%" in speech


def test_jog_command_parsing_and_missing_direction_speech():
    from industrial_asr.voice_operator import voice_loop
    from industrial_asr.voice_operator.ivso_client import IvsoClient

    voice_loop.load_lexicon("industrial_asr/voice_operator/config.yaml")
    text = "\u70b9\u52a8\u4e94\u79d2"
    intent = voice_loop.parse_intent(text)
    assert intent["command"] == "JogStart"
    assert intent["params"] == {"JogDurationMs": 5000, "JogDirection": 0, "JogSpeed": 10}
    # \u8d70\u771f\u5b9e\u94fe\u8def:validate_params \u4ea7\u51fa\u9519\u8bef -> _parameter_error_speech \u64ad\u62a5\u3002
    # \u64ad\u62a5\u5fc5\u987b\u662f\u300c\u4e2d\u6587\u53c2\u6570\u540d+\u5f53\u524d\u503c+\u5141\u8bb8\u8303\u56f4+\u4e0b\u4e00\u6b65\u300d,\u4e0d\u5141\u8bb8\u82f1\u6587\u88f8\u53d8\u91cf\u3002
    client = object.__new__(IvsoClient)
    error = client.validate_params("JogStart", intent["params"])
    assert error is not None
    caps = SimpleNamespace(min_speed_percent=10, max_speed_percent=100)
    speech = voice_loop._parameter_error_speech(
        "JogStart", intent["params"], error, caps
    )
    assert "\u70b9\u52a8\u65f6\u957f" in speech
    assert "5000" in speech
    assert "\u5141\u8bb8\u8303\u56f4" in speech        # \u590d\u8ff0\u5141\u8bb8\u8303\u56f4(06 \u6307\u5357 5.2)
    assert "\u8bf7\u8c03\u6574\u53c2\u6570" in speech      # \u7ed9\u51fa\u4e0b\u4e00\u6b65\u6307\u5f15
    assert "JogDurationMs" not in speech  # \u82f1\u6587\u53d8\u91cf\u540d\u4e0d\u5f97\u51fa\u73b0\u5728\u64ad\u62a5\u91cc
    assert "10%" not in speech         # \u672a\u8d8a\u754c\u7684\u70b9\u52a8\u901f\u5ea6\u4e0d\u8be5\u88ab\u987a\u5e26\u64ad\u62a5


def test_direction_and_complete_jog_parameters_are_parsed():
    from industrial_asr.voice_operator import voice_loop

    voice_loop.load_lexicon("industrial_asr/voice_operator/config.yaml")
    intent = voice_loop.parse_intent("\u6b63\u5411\u70b9\u52a8\u901f\u5ea610\u6301\u7eed500\u6beb\u79d2")
    assert intent["command"] == "JogStart"
    assert intent["params"] == {"JogDirection": 0, "JogSpeed": 10, "JogDurationMs": 500}
    assert voice_loop.parse_intent("\u6b63\u8f6c")["params"] == {"DirectionSetpoint": 0}
    assert voice_loop.parse_intent("\u53cd\u8f6c")["params"] == {"DirectionSetpoint": 1}


def test_extended_interface_commands_are_parsed():
    from industrial_asr.voice_operator import voice_loop

    voice_loop.load_lexicon("industrial_asr/voice_operator/config.yaml")
    assert voice_loop.parse_intent("\u76f8\u5bf9\u8c03\u901f10")["params"] == {"SpeedDelta": 10}
    assert voice_loop.parse_intent("\u51cf\u901f10")["params"] == {"SpeedDelta": -10}
    ramp = voice_loop.parse_intent("\u8c03\u6574\u52a0\u51cf\u901f\u65f6\u95f4\u52a0\u901f500\u6beb\u79d2\u51cf\u901f500\u6beb\u79d2")
    assert ramp["command"] == "ApplyRamp"
    assert ramp["params"] == {"AccelerationTimeMs": 500, "DecelerationTimeMs": 500}
    index = voice_loop.parse_intent("\u79fb\u52a8\u5230\u51fa\u6599\u53e3\u8d85\u65f63000\u6beb\u79d2")
    assert index["command"] == "IndexMove"
    assert index["params"] == {"IndexTarget": 1, "IndexTimeoutMs": 3000}
    pitch = voice_loop.parse_intent(
        "\u8d70\u4e00\u4e2a\u8282\u8ddd\u8ddd\u79bb100\u6beb\u7c73\u8d85\u65f65000\u6beb\u79d2")
    assert pitch["command"] == "IndexMove"
    assert pitch["params"] == {
        "IndexTarget": 2, "IndexDistanceMm": 100.0,
        "IndexTimeoutMs": 5000,
    }
    natural_pitch = voice_loop.parse_intent(
        "\u8d70\u4e00\u4e2a\u8282\u8ddd\u8ddd\u79bb100\u6beb\u7c73\u4e0d\u8d85\u8fc75000\u6beb\u79d2")
    assert natural_pitch["params"] == {
        "IndexTarget": 2, "IndexDistanceMm": 100.0,
        "IndexTimeoutMs": 5000,
    }
    no_timeout = voice_loop.parse_intent(
        "\u8d70\u4e00\u4e2a\u8282\u8ddd\u8ddd\u79bb100\u6beb\u7c73")
    assert no_timeout["params"] == {
        "IndexTarget": 2, "IndexDistanceMm": 100.0,
    }
