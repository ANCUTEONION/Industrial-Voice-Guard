"""Alias safety policy shared by term generation and runtime post-processing."""

from __future__ import annotations

import re


LOOKUP_ONLY_ALIASES_BY_CANONICAL: dict[str, set[str]] = {
    "三环参数": {"速度环"},
    "小车": {"小球"},
    "A工位": {"A岗位"},
    "B工位": {"B岗位"},
    "设备温度": {"设备温度值"},
    "报警": {"告警", "温度报警"},
    "自定义机械系统": {"自定义系统"},
}

BLOCKED_ALIASES_BY_CANONICAL: dict[str, set[str]] = {
    "ACOPOS P3": {"P三"},
    "三环参数": {"三环", "三环整定", "位置环", "电流环"},
    "压片机": {"包衣机"},
    "尼龙密封条": {"尼龙封条"},
}

_ERROR_CANONICAL_RE = re.compile(r"^Error\s+(-?\d{3,10})$")
_NATURAL_ERROR_ALIAS_RE = re.compile(
    r"^(?:(?:Error|Warning|报警号|报警|报错|错误码)\s*[:：#号]?\s*-?\d{3,10}|-?\d{3,10}\s*(?:Error|Warning|报警号|报警|报错|错误码))$",
    re.IGNORECASE,
)
_BARE_ERROR_ALIAS_RE = re.compile(r"^-?\d{3,10}$")
_SPOKEN_NEGATIVE_ERROR_ALIAS_RE = re.compile(r"^[负付复]\d{3,10}$")


def lookup_only_aliases_for(canonical: str) -> set[str]:
    return set(LOOKUP_ONLY_ALIASES_BY_CANONICAL.get(str(canonical), set()))


def blocked_aliases_for(canonical: str) -> set[str]:
    return set(BLOCKED_ALIASES_BY_CANONICAL.get(str(canonical), set()))


def is_blocked_alias(canonical: str, alias: str) -> bool:
    alias_text = str(alias).strip()
    if not alias_text:
        return False
    return alias_text in BLOCKED_ALIASES_BY_CANONICAL.get(str(canonical), set())


def is_lookup_only_alias(
    canonical: str,
    alias: str,
    category: str = "",
    extra_lookup_only_aliases: set[str] | None = None,
) -> bool:
    canonical_text = str(canonical)
    alias_text = str(alias).strip()
    if not alias_text:
        return False
    if alias_text in (extra_lookup_only_aliases or set()):
        return True
    if alias_text in LOOKUP_ONLY_ALIASES_BY_CANONICAL.get(canonical_text, set()):
        return True

    code = error_code(canonical_text)
    if not code and category == "alarm.error":
        code = _extract_error_code(canonical_text)
    if not code:
        return False
    if not _is_error_lookup_alias(alias_text):
        return False
    if _error_code_digits(alias_text) != _error_code_digits(code):
        return False
    if not code.startswith("-") and _is_negative_error_code(alias_text):
        return False
    return True


def generated_lookup_aliases(canonical: str, category: str = "") -> list[str]:
    code = error_code(canonical)
    if not code and category == "alarm.error":
        code = _extract_error_code(canonical)
    if not code:
        return []
    aliases = [
        f"Error {code}",
        f"Warning {code}",
        f"报错{code}",
        f"报错 {code}",
        f"报警{code}",
        f"报警 {code}",
        f"错误码{code}",
        f"错误码 {code}",
        f"报警号{code}",
        f"报警号 {code}",
        f"{code}报错",
        f"{code} 报错",
        f"{code}报警",
        f"{code} 报警",
        f"{code}错误码",
        f"{code} 错误码",
    ]
    if code.startswith("-"):
        unsigned = code[1:]
        aliases.extend(
            [
                unsigned,
                f"报错{unsigned}",
                f"报警{unsigned}",
                f"错误码{unsigned}",
                f"报警号{unsigned}",
                f"负{unsigned}",
                f"付{unsigned}",
                f"复{unsigned}",
            ]
        )
    return aliases


def error_code(text: str) -> str:
    value = str(text).strip()
    match = re.search(r"-?\d{3,10}", value)
    if not match:
        return ""
    if not _ERROR_CANONICAL_RE.fullmatch(value) and not _NATURAL_ERROR_ALIAS_RE.fullmatch(value):
        return ""
    return match.group(0)


def _is_error_lookup_alias(text: str) -> bool:
    value = text.strip()
    return bool(
        _NATURAL_ERROR_ALIAS_RE.fullmatch(value)
        or _BARE_ERROR_ALIAS_RE.fullmatch(value)
        or _SPOKEN_NEGATIVE_ERROR_ALIAS_RE.fullmatch(value)
    )


def _extract_error_code(text: str) -> str:
    match = re.search(r"-?\d{3,10}", str(text))
    return match.group(0) if match else ""


def _error_code_digits(text: str) -> str:
    match = re.search(r"\d{3,10}", str(text))
    return match.group(0) if match else ""


def _is_negative_error_code(text: str) -> bool:
    value = text.strip()
    return value.startswith("-") or bool(_SPOKEN_NEGATIVE_ERROR_ALIAS_RE.fullmatch(value))
