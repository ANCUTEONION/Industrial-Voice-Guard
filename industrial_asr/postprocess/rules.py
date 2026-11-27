"""Extended rule-based post-processing for industrial ASR."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, List, Optional

from industrial_asr.terms.alias_policy import is_lookup_only_alias

if TYPE_CHECKING:
    from industrial_asr.knowledge.schema import EvidencePackage


_CHINESE_DIGITS = {
    "零": "0", "〇": "0",
    "幺": "1", "一": "1", "壹": "1", "壹": "1",
    "二": "2", "两": "2", "贰": "2",
    "三": "3", "叁": "3",
    "四": "4", "肆": "4",
    "五": "5", "伍": "5",
    "六": "6", "陆": "6",
    "七": "7", "柒": "7",
    "八": "8", "捌": "8",
    "九": "9", "玖": "9",
}

# 错误码上下文触发词
_ERROR_CODE_CONTEXTS = ("错误码", "报错", "报警", "Error", "ParID", "编码器错误", "负号", "负")

# 数字上下文触发词
_DIGIT_CONTEXT_TRIGGERS = ("ParID", "参数号", "驱动器型号", "编码器")

# 自然语言数量词（不替换）
_CHINESE_QUANTIFIERS = ("一台", "一条", "一下", "一个", "一种", "一遍", "一起", "一直")


# 规则：同音错字 → 规范词
_TYPO_CANONICAL = [
    ("范位", "范围"),
    ("功料学", "供料靴"),
    ("供料学", "供料靴"),
    ("同质密封条", "铜质密封条"),
    ("密尝条", "密封条"),
    ("尼龙密尝条", "尼龙密封条"),
]

# 上下文型替换：ACOPOS 第1 → ACOPOSD1
_ACOPOS_D1_RE = re.compile(r"ACOPOS\s*第\s*1\s*(驱动器|驱动)")
_ACOPOS_CONTEXT_RE = re.compile(r"ACOPOS\s*第\s*1")


def _chinese_digits_to_int(s: str) -> str:
    """Convert a string of Chinese digit characters to ASCII digits."""
    return "".join(_CHINESE_DIGITS.get(c, c) for c in s)


def _looks_like_error_code(text: str) -> bool:
    return any(ctx in text for ctx in _ERROR_CODE_CONTEXTS)


def _replace_chinese_digit_sequence(text: str) -> str:
    """Replace sequences of Chinese digit characters with ASCII digits."""
    pattern = re.compile(r"[幺零〇一二两贰三四肆五伍六陆七柒八捌九玖]+")
    return pattern.sub(lambda m: _chinese_digits_to_int(m.group(0)), text)


class RuleNormalizer:
    """Apply deterministic industrial-ASR normalization rules."""

    def __init__(
        self,
        term_corrector: Optional["IndustrialTermCorrector"] = None,
        use_normalize_text: bool = False,
    ):
        # Defer heavy import; only load if not injected.
        if term_corrector is None:
            from industrial_asr.inference.term_corrector import IndustrialTermCorrector

            term_corrector = IndustrialTermCorrector.default()
        self._term_corrector = term_corrector
        self._use_normalize_text = use_normalize_text
        self.last_triggered: List[dict] = []

    def _trigger(self, pattern_name: str, before: str, after: str) -> None:
        self.last_triggered.append({"pattern": pattern_name, "before": before, "after": after})

    def normalize(self, text: str, evidence: Optional["EvidencePackage"] = None) -> str:
        self.last_triggered = []
        result = text

        # 规则 1：错误码归一化（仅在错误码上下文）
        if _looks_like_error_code(result):
            new = _replace_chinese_digit_sequence(result)
            new = new.replace("负号", "-").replace("负", "-")
            if new != result:
                self._trigger("error_code_digit_sequence", result, new)
                result = new

        # 规则 2：ParID / 参数号后的数字读法 → 阿拉伯数字
        for trigger in _DIGIT_CONTEXT_TRIGGERS:
            pattern = re.compile(re.escape(trigger) + r"\s*[幺零〇一二两贰三四肆五伍六陆七柒八捌九玖]+")
            new = pattern.sub(lambda m: trigger + " " + _chinese_digits_to_int(m.group(0).replace(trigger, "")), result)
            if new != result:
                self._trigger("parid_digit_sequence", result, new)
                result = new

        # 规则 3：ACOPOS 第1 → ACOPOSD1
        if "ACOPOS" in result:
            new = _ACOPOS_D1_RE.sub("ACOPOSD1驱动器", result)
            if new != result:
                self._trigger("acopos_d1_canonical", result, new)
                result = new
            else:
                new = _ACOPOS_CONTEXT_RE.sub("ACOPOSD1", result)
                if new != result:
                    self._trigger("acopos_d1_canonical", result, new)
                    result = new

        # 规则 4：基于当前句子检索证据进行安全 alias 替换
        if evidence is not None:
            for match in evidence.matches:
                if not match.term.safe_replace:
                    continue
                for alias in match.matched_aliases:
                    if is_lookup_only_alias(
                        match.term.canonical,
                        alias,
                        category=match.term.category,
                    ):
                        continue
                    if alias and alias in match.term.aliases and alias != match.term.canonical:
                        new = _replace_literal_outside_canonical(
                            result,
                            alias,
                            match.term.canonical,
                        )
                        if new != result:
                            self._trigger(
                                f"evidence_alias:{alias}->{match.term.canonical}",
                                result,
                                new,
                            )
                            result = new

        # 规则 5：同音错字 / 工业错字
        for typo, canonical in _TYPO_CANONICAL:
            if typo in result:
                new = result.replace(typo, canonical)
                self._trigger(f"typo:{typo}->{canonical}", result, new)
                result = new

        # 规则 6：委托给工业术语别名纠正（spec §1.7 复用 IndustrialTermCorrector）
        if self._term_corrector is not None:
            new = self._term_corrector.correct(result)
            if new != result:
                self._trigger("term_corrector", result, new)
                result = new

        # 规则 7（可选）：OpenCC 简繁归一 + 标点归一（spec §1.7 复用 normalize_text）
        if self._use_normalize_text:
            from industrial_asr.inference.postprocess import normalize_text

            new = normalize_text(result, {})
            if new != result:
                self._trigger("normalize_text", result, new)
                result = new

        # 保护：自然语言数量词不替换（no-op，因为规则 1-2 都受上下文约束）

        return result


def _replace_literal_outside_canonical(text: str, alias: str, canonical: str) -> str:
    canonical_spans = _casefold_literal_spans(text, canonical)
    pattern = re.compile(re.escape(alias), re.IGNORECASE)
    if not canonical_spans:
        return pattern.sub(canonical, text)

    def replace(match: re.Match[str]) -> str:
        if _span_inside_any(match.span(), canonical_spans):
            return match.group(0)
        return canonical

    return pattern.sub(replace, text)


def _casefold_literal_spans(text: str, literal: str) -> list[tuple[int, int]]:
    if not literal:
        return []
    haystack = text.casefold()
    needle = literal.casefold()
    spans: list[tuple[int, int]] = []
    start = 0
    while True:
        index = haystack.find(needle, start)
        if index < 0:
            return spans
        spans.append((index, index + len(needle)))
        start = index + max(len(needle), 1)


def _span_inside_any(
    span: tuple[int, int],
    containers: list[tuple[int, int]],
) -> bool:
    start, end = span
    return any(
        container_start <= start and end <= container_end
        for container_start, container_end in containers
    )
