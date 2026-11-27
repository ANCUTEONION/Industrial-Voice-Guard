"""P1 意图解析测试:parse_number(cn2an) + parse_intent + load_lexicon。"""

from __future__ import annotations

import pytest

from industrial_asr.voice_operator import voice_loop
from industrial_asr.voice_operator.voice_loop import (
    TERM_TO_COMMAND,
    parse_intent,
    parse_number,
)

CONFIG = "industrial_asr/voice_operator/config.yaml"


@pytest.fixture(scope="module", autouse=True)
def _load_lexicon():
    """加载 config.yaml 词表(所有测试前置)。"""
    voice_loop.load_lexicon(CONFIG)


# -- parse_number ----------------------------------------------------------

def test_parse_number_arabic():
    assert parse_number("85") == 85
    assert parse_number("转速调到60") == 60


def test_parse_number_chinese():
    assert parse_number("八十五") == 85
    assert parse_number("八五") == 85  # 省略"十"
    assert parse_number("百分之八十五") == 85
    assert parse_number("一千二") == 1200
    assert parse_number("一百") == 100


def test_parse_number_none():
    assert parse_number("转速") is None
    assert parse_number("启动") is None


# -- parse_intent ----------------------------------------------------------

def test_intent_start():
    i = parse_intent("启动电机")
    assert i["command"] == "Start"
    assert i["negation"] is False


def test_intent_apply_speed_chinese():
    i = parse_intent("把转速调到八十五")
    assert i["command"] == "ApplySpeed"
    assert i["params"] == {"SpeedSetpoint": 85}


def test_intent_apply_speed_arabic():
    i = parse_intent("转速调到85")
    assert i["command"] == "ApplySpeed"
    assert i["params"] == {"SpeedSetpoint": 85}


def test_intent_negation():
    """否定检测必须早于参数校验(闸门②拒绝)。"""
    i = parse_intent("不要启动")
    assert i["command"] == "Start"
    assert i["negation"] is True


def test_intent_query():
    i = parse_intent("现在转速多少")
    assert i["is_query"] is True
    assert i["command"] is None  # 走问答分支


@pytest.mark.parametrize("text", ["设备停止了吗", "可以启动吗", "电机开始了吗"])
def test_query_keywords_never_become_commands(text):
    """包含动作关键词的问句必须保持只读,不能误触发控制。"""
    intent = parse_intent(text)
    assert intent["is_query"] is True
    assert intent["command"] is None


def test_intent_no_number_reshout():
    """说了"转速"但没数字 -> command=None(闸门③重说)。"""
    i = parse_intent("转速调到")
    assert i["command"] is None


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("增加转速10", {"SpeedDelta": 10}),
        ("减少转速百分之五", {"SpeedDelta": -5}),
        ("increase speed by 10 percent", {"SpeedDelta": 10}),
        ("slow down by 8, current speed 60", {"SpeedDelta": -8}),
    ],
)
def test_relative_speed_parses_command_local_number_only(text, expected):
    intent = parse_intent(text)
    assert intent["command"] == "ApplySpeedDelta"
    assert intent["params"] == expected


def test_relative_speed_missing_number_does_not_borrow_target_or_duration():
    assert parse_intent("增加转速，当前速度60，持续500毫秒")["params"] == {}


# ---------------------------------------------------------------------------
# 调速 / 相对调速 / 调加减速 的命令边界(决赛接口速查表 05):
#   调速     = "将电机转速调整到(调到)70%"    → ApplySpeed(绝对目标值)
#   相对调速 = "转速增加/减少20%"             → ApplySpeedDelta(±百分点)
#   调加减速 = "加速时间500ms 减速时间400ms"  → ApplyRamp
# 早期 bug:"转速增加20%"被通用别名"转速"命中成调速 20%(绝对值),
# 语义完全错误且方向危险。
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # 名词在前的增量语序
        ("转速增加20%", {"SpeedDelta": 20}),
        ("转速减少20%", {"SpeedDelta": -20}),
        ("转速提高15%", {"SpeedDelta": 15}),
        ("转速降低15%", {"SpeedDelta": -15}),
        ("转速下降10%", {"SpeedDelta": -10}),
        ("转速减小10%", {"SpeedDelta": -10}),
        ("速度提升25%", {"SpeedDelta": 25}),
        ("电机转速增加百分之三十", {"SpeedDelta": 30}),
        # 动词在前的既有语序(回归保护)
        ("增加转速20%", {"SpeedDelta": 20}),
        ("加速20%", {"SpeedDelta": 20}),
        ("减速15%", {"SpeedDelta": -15}),
    ],
)
def test_relative_speed_noun_first_word_order(text, expected):
    intent = parse_intent(text)
    assert intent["command"] == "ApplySpeedDelta"
    assert intent["params"] == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # 增量动词后紧跟「到/为/至」+数字 = 绝对目标,归调速
        ("加速到70%", {"SpeedSetpoint": 70}),
        ("转速增加到70%", {"SpeedSetpoint": 70}),
        ("把转速调整到70%", {"SpeedSetpoint": 70}),
        ("将电机转速调到70%", {"SpeedSetpoint": 70}),
        ("转速设定为50%", {"SpeedSetpoint": 50}),
        ("转速改为60%", {"SpeedSetpoint": 60}),
    ],
)
def test_absolute_speed_target_words_stay_apply_speed(text, expected):
    intent = parse_intent(text)
    assert intent["command"] == "ApplySpeed"
    assert intent["params"] == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("加速时间设置为500毫秒，减速时间设置为400毫秒",
         {"AccelerationTimeMs": 500, "DecelerationTimeMs": 400}),
        # 「调整加减速时间」前缀:位置 3-6 恰好是「减速时间」子串,
        # marker 必须取最后一次出现,否则减速时间误取加速的数字。
        ("调整加减速时间 加速时间500ms 减速时间300ms",
         {"AccelerationTimeMs": 500, "DecelerationTimeMs": 300}),
        ("加速时间500毫秒", {"AccelerationTimeMs": 500}),
        ("减速时间400毫秒", {"DecelerationTimeMs": 400}),
        # 「加速一秒」:无「时间」字样的口语时长 → ramp 而非相对调速
        ("加速一秒", {"AccelerationTimeMs": 1000}),
    ],
)
def test_ramp_phrases_outrank_relative_and_absolute_speed(text, expected):
    intent = parse_intent(text)
    assert intent["command"] == "ApplyRamp"
    assert intent["params"] == expected


def test_intent_long_keyword_priority():
    """长词在前:快速停车不被停车(Stop)吃;启动自动循环不被启动(Start)吃。"""
    assert parse_intent("快速停车")["command"] == "QuickStop"
    assert parse_intent("启动自动循环")["command"] == "AutoCycleStart"


@pytest.mark.parametrize("text,command", [
    ("start", "Start"),
    ("Start", "Start"),
    ("AUTO CYCLE START", "AutoCycleStart"),
    ("Quick Stop", "QuickStop"),
    ("jog reverse", "JogReverse"),
])
def test_intent_english_alias_case_insensitive(text, command):
    """英文别名匹配不区分大小写(ASR 输出大小写不定)。"""
    assert parse_intent(text)["command"] == command


# collect_homophones.py 自动收集并人工确认的纠错对
# (2026-08-23, 184 条合成/368 次识别)。每条都是稳定误识别。
_COLLECTED_HOMOPHONES = [
    # 英文命令在 language=zh 下的系统性丢音
    ("AutoCcletop", "AutoCycleStop"),
    ("AutoCcle start", "AutoCycleStart"),
    ("AutoCe start", "AutoCycleStart"),
    ("AutoCeRese", "AutoCycleResume"),
    ("AutoCyeRese", "AutoCycleResume"),
    # 英文多词命令被识别成连写(词间空格丢失):clean 比对去空格算
    # 「全对」,但子串匹配对空格敏感而失配,靠纠错表补回空格。
    ("Autocycle start", "AutoCycleStart"),
    ("Autocycle stop", "AutoCycleStop"),
    ("Autocycle resume", "AutoCycleResume"),
    ("Reet", "Reset"),
    ("Diction", "ApplyDirection"),
    ("JogRe", "JogReverse"),
    ("Quicktop", "QuickStop"),
    # 调速类必须带数值(闸门③):裸 speed 无数字会被正确地打回重说,
    # 所以用带参数的完整指令验证链路。
    ("Sak 50", "ApplySpeed"),
    # 中文同音/近音字
    ("定常移动", "IndexMove"),
    ("幻想", "ApplyDirection"),
    ("家速", "ApplySpeedDelta"),
    ("反转电动", "JogReverse"),
    ("部位", "Reset"),
    ("会动", "JogStart"),
    ("婚复", "AutoCycleResume"),
    ("萧景", "Reset"),
    ("电动", "JogStart"),
    ("相对条速", "ApplySpeedDelta"),
    ("移动倒出料口", "IndexMove"),
    ("移动倒冲料口", "IndexMove"),
]


@pytest.mark.parametrize("text,command", _COLLECTED_HOMOPHONES)
def test_intent_collected_homophones_hit_command(text, command):
    """自动收集的纠错对:替换后意图必须命中预期命令,链路才算打通。"""
    intent = parse_intent(text)
    assert intent["command"] == command
    assert intent["corrections"]


@pytest.mark.parametrize("text", ["是啊", "哎", "好起来"])
def test_daily_phrases_are_not_replaced_into_commands(text):
    """否决的收集候选:日常高频词不做替换(是啊->stop 会污染两轮确认,
    好起来->跑起来会把闲聊变启动命令)。锁住否决决策。"""
    intent = parse_intent(text)
    assert intent["command"] is None
    assert not intent["corrections"]


def test_short_ac_fragment_is_not_replaced_into_acknowledge():
    """A two-letter fragment must not turn code-switched auto-cycle text into Ack."""
    intent = parse_intent("Acycle")
    assert intent["command"] is None
    assert not intent["corrections"]


def test_intent_reset():
    assert parse_intent("复位报警")["command"] == "Reset"


def test_intent_stop():
    assert parse_intent("停止")["command"] == "Stop"


@pytest.mark.parametrize("text", ["万象", "幻象", "万象电机", "幻象电机"])
def test_asr_direction_homophones_are_normalized(text):
    intent = parse_intent(text)
    assert intent["command"] == "ApplyDirection"
    assert intent["normalized"] == text.replace("万象", "换向").replace("幻象", "换向")
    assert intent["corrections"]


def test_asr_reset_homophone_is_normalized():
    intent = parse_intent("复卫报警")
    assert intent["command"] == "Reset"
    assert intent["normalized"] == "复位报警"
    assert intent["corrections"][0]["from"] == "复卫"


# -- asr_homophones 配置外置 --------------------------------------------------

def test_homophones_loaded_from_config():
    """load_lexicon 后纠正表来自 config.yaml(可现场加词,不改代码)。"""
    assert ("复卫", "复位") in voice_loop.ASR_HOMOPHONES
    assert ("万象", "换向") in voice_loop.ASR_HOMOPHONES


def test_homophones_custom_config_takes_effect(tmp_path):
    """临时配置里的自定义纠正词生效:现场发现新误识别只改 yaml。"""
    custom = tmp_path / "config.yaml"
    custom.write_text(
        "terms:\n"
        "  启动: [启动, 开机]\n"
        "asr_homophones:\n"
        "  启动: [气动]\n",
        encoding="utf-8",
    )
    try:
        voice_loop.load_lexicon(str(custom))
        assert voice_loop.ASR_HOMOPHONES == (("气动", "启动"),)
        intent = parse_intent("气动电机")
        assert intent["command"] == "Start"
        assert intent["normalized"] == "启动电机"
        assert intent["corrections"] == [
            {"from": "气动", "to": "启动", "reason": "configured_alias"}]
    finally:
        voice_loop.load_lexicon(CONFIG)  # 还原真实词表


def test_homophones_grouped_list_expands(tmp_path):
    """列表格式展开:一个正确词的多个错词各自成对,与 terms 同构。"""
    custom = tmp_path / "config.yaml"
    custom.write_text(
        "terms:\n"
        "  换向: [换向]\n"
        "asr_homophones:\n"
        "  换向: [万象, 幻象]\n",
        encoding="utf-8",
    )
    try:
        voice_loop.load_lexicon(str(custom))
        assert set(voice_loop.ASR_HOMOPHONES) == {
            ("万象", "换向"), ("幻象", "换向")}
        assert parse_intent("万象")["command"] == "ApplyDirection"
    finally:
        voice_loop.load_lexicon(CONFIG)


def test_homophones_str_value_rejected(tmp_path, capsys):
    """字符串值有方向歧义(错词: 正确词 vs 正确词: 错词),不支持:
    警告并跳过,防止解析方向与书写意图相反。"""
    custom = tmp_path / "config.yaml"
    custom.write_text(
        "terms:\n"
        "  换向: [换向]\n"
        "asr_homophones:\n"
        "  复卫: 复位\n",
        encoding="utf-8",
    )
    try:
        voice_loop.ASR_HOMOPHONES = ()
        voice_loop.load_lexicon(str(custom))
        # load_lexicon 对空解析结果保持上次表不变,所以先清空:
        # str 值全部被跳过,表应保持为空(两个方向都不出现)。
        assert voice_loop.ASR_HOMOPHONES == ()
        assert "不是列表" in capsys.readouterr().out
    finally:
        voice_loop.load_lexicon(CONFIG)


def test_homophones_longer_key_replaced_first(tmp_path):
    """长 key 优先替换:同前缀的长短两条只按长的那条报纠正。"""
    custom = tmp_path / "config.yaml"
    custom.write_text(
        "terms:\n"
        "  复位: [复位]\n"
        "asr_homophones:\n"
        "  复位: [复卫]\n"
        "  复位报警: [复卫报警]\n",
        encoding="utf-8",
    )
    try:
        voice_loop.load_lexicon(str(custom))
        intent = parse_intent("复卫报警")
        assert intent["normalized"] == "复位报警"
        assert intent["corrections"] == [
            {"from": "复卫报警", "to": "复位报警", "reason": "configured_alias"}]
    finally:
        voice_loop.load_lexicon(CONFIG)


@pytest.mark.parametrize(
    ("text", "command"),
    [("暂停", "AutoCyclePause"), ("恢复", "AutoCycleResume"),
     ("暂停自动循环", "AutoCyclePause"), ("恢复自动循环", "AutoCycleResume")],
)
def test_short_auto_cycle_pause_resume_are_not_start_stop(text, command):
    assert parse_intent(text)["command"] == command


# -- load_lexicon ----------------------------------------------------------

def test_load_lexicon_long_keyword_first():
    """别名最大长度降序:长词命令在前。"""
    cmds = [c for c, _ in voice_loop.INTENT_KEYWORDS]
    assert cmds.index("QuickStop") < cmds.index("Stop")
    assert cmds.index("AutoCycleStart") < cmds.index("Start")


def test_load_lexicon_covers_all_commands():
    """config terms 覆盖 TERM_TO_COMMAND 所有命令。"""
    cmds = {c for c, _ in voice_loop.INTENT_KEYWORDS}
    assert cmds == set(TERM_TO_COMMAND.values())


def test_off_topic_questions_are_not_ivso_queries():
    for text in ("???????", "??????", "???????"):
        intent = parse_intent(text)
        assert intent["is_query"] is False
        assert intent["command"] is None


def test_english_alias_spacing_is_normalized():
    from industrial_asr.voice_operator import voice_loop
    voice_loop.load_lexicon(CONFIG)
    assert parse_intent("autocyclestart")["command"] == "AutoCycleStart"
    assert parse_intent("quick stop")["command"] == "QuickStop"
    assert parse_intent("jogreverse")["command"] == "JogReverse"


def test_all_16_command_corpus_textual_intent_coverage():
    """All 16 industrial commands must parse consistently across zh/en/mixed inputs."""
    corpus = [
        {"command": "Start", "params": {}, "zh": "启动电机", "en": "start motor", "mixed": "启动 motor"},
        {"command": "Stop", "params": {}, "zh": "停止电机", "en": "stop motor", "mixed": "stop 电机"},
        {"command": "Reset", "params": {}, "zh": "复位报警", "en": "reset alarm", "mixed": "执行 reset"},
        {"command": "ApplySpeed", "params": {"SpeedSetpoint": 60}, "zh": "把转速调到60", "en": "set speed to 60", "mixed": "把 speed 调到60"},
        {"command": "ApplyDirection", "params": {"DirectionSetpoint": 1}, "zh": "换向到反转", "en": "change direction to reverse", "mixed": "change direction 到反转"},
        {"command": "JogReverse", "params": {}, "zh": "反向点动", "en": "jog reverse", "mixed": "jog reverse 一下"},
        {"command": "Acknowledge", "params": {"AckAlarmCode": 0}, "zh": "确认报警", "en": "acknowledge alarm", "mixed": "acknowledge 报警"},
        {"command": "QuickStop", "params": {}, "zh": "快速停车", "en": "quick stop", "mixed": "执行 quick stop"},
        {"command": "ApplySpeedDelta", "params": {"SpeedDelta": 10}, "zh": "增加转速10", "en": "increase speed by 10", "mixed": "增加 speed 10"},
        {"command": "ApplyRamp", "params": {"AccelerationTimeMs": 1000, "DecelerationTimeMs": 800}, "zh": "加速时间1000毫秒，减速时间800毫秒", "en": "set acceleration time to 1000 ms and deceleration time to 800 ms", "mixed": "set acceleration time 加速1000毫秒，deceleration time 减速800毫秒"},
        {"command": "JogStart", "params": {"JogDirection": 0, "JogSpeed": 10, "JogDurationMs": 500}, "zh": "点动正向速度10持续500毫秒", "en": "jog forward at speed 10 for 500 ms", "mixed": "jog 正向 speed 10 持续500毫秒"},
        {"command": "IndexMove", "params": {"IndexTarget": 0, "IndexTimeoutMs": 5000}, "zh": "移动到下一个传感器，不超过5000毫秒", "en": "index move to next sensor timeout 5000 ms", "mixed": "index move 到下一个传感器 timeout 5000毫秒"},
        {"command": "AutoCycleStart", "params": {}, "zh": "启动自动循环", "en": "auto cycle start", "mixed": "启动 auto cycle"},
        {"command": "AutoCyclePause", "params": {}, "zh": "暂停自动循环", "en": "auto cycle pause", "mixed": "暂停 auto cycle"},
        {"command": "AutoCycleResume", "params": {}, "zh": "恢复自动循环", "en": "auto cycle resume", "mixed": "resume 自动循环"},
        {"command": "AutoCycleStop", "params": {}, "zh": "停止自动循环", "en": "auto cycle stop", "mixed": "stop 自动循环"},
    ]

    for item in corpus:
        for group in ("zh", "en", "mixed"):
            intent = parse_intent(item[group])
            assert intent["command"] == item["command"], (group, item, intent)
            assert intent["params"] == item["params"], (group, item, intent)
