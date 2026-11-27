"""Proxy confidence for ASR backends that do not return logprob.

SenseVoice / Paraformer / Whisper-LoRA 不直接返回 token logprob,用文本侧
替代信号估计置信度。06 指南明确允许:"拿不到置信度的引擎,可以用信噪比、
识别时长等替代指标"。SNR 需采音,留 P2 接 listen 时补;此处先用句长与字符
构成,纯文本、无模型依赖、可单测。

已知限制:纯文本信号对"正常长度的背景闲聊"区分度有限,P4 阈值标定时
结合 SNR 与关键词落空(意图层闸门③)补强。
"""

from __future__ import annotations

# 句长阈值(字符数)
MIN_CHARS = 2      # <2 视为太短(噪声/误触发/单字)
MAX_CHARS = 80     # >80 视为太长(广播/多句拼接)

# 默认置信度:ASR 能输出正常长度文本,认为模型有基本信心
BASE_CONFIDENCE = 0.85
SHORT_CONFIDENCE = 0.30   # 太短,疑似噪声或误触发
LONG_CONFIDENCE = 0.40    # 太长,疑似广播或多句
EMPTY_CONFIDENCE = 0.0    # 空文本,触发"重说"


def proxy_confidence(text: str | None) -> tuple[float, dict]:
    """从识别文本估计置信度(无 logprob 后端的替代指标)。

    返回 ``(confidence_0_1, extras)``。extras 记录各信号,供调试/界面/答辩。

    信号:
    - 空文本 -> 0.0(触发"重说"闸门①)
    - 句长 < MIN_CHARS -> 0.30(太短,疑似噪声)
    - 句长 > MAX_CHARS -> 0.40(太长,疑似广播)
    - 正常长度 -> 0.85(ASR 出文本即有基本信心)
    """
    text = (text or "").strip()
    length = len(text)
    extras: dict = {
        "length": length,
        "has_cjk": any("一" <= ch <= "鿿" for ch in text),
        "has_digit": any(ch.isdigit() for ch in text),
        "confidence_source": "proxy_text",
    }

    if length == 0:
        extras["reason"] = "empty"
        return EMPTY_CONFIDENCE, extras
    if length < MIN_CHARS:
        extras["reason"] = "too_short"
        return SHORT_CONFIDENCE, extras
    if length > MAX_CHARS:
        extras["reason"] = "too_long"
        return LONG_CONFIDENCE, extras
    return BASE_CONFIDENCE, extras
