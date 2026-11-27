from types import SimpleNamespace

from industrial_asr.voice_operator.language_router import select_language_fallback


def _result(text):
    return SimpleNamespace(text=text)


def test_fallback_is_used_only_when_primary_has_no_command():
    primary = _result("背景噪声")
    fallback = _result("quick stop")
    selected, intent = select_language_fallback(
        primary, {"command": None}, fallback, {"command": "QuickStop"})
    assert selected is fallback
    assert intent["command"] == "QuickStop"


def test_invalid_primary_command_is_not_overridden_by_fallback():
    """Do not turn an invalid spoken value into an unintended valid action."""
    primary = _result("把 speed 调到 6")
    fallback = _result("set speed to 60")
    selected, intent = select_language_fallback(
        primary,
        {"command": "ApplySpeed", "params": {"SpeedSetpoint": 6}},
        fallback,
        {"command": "ApplySpeed", "params": {"SpeedSetpoint": 60}},
    )
    assert selected is primary
    assert intent["params"] == {"SpeedSetpoint": 6}


def test_fallback_is_not_used_when_both_candidates_are_unparsed():
    primary = _result("背景噪声")
    fallback = _result("unrecognized")
    selected, intent = select_language_fallback(
        primary, {"command": None}, fallback, {"command": None})
    assert selected is primary
    assert intent["command"] is None
