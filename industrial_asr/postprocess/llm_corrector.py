"""Restricted LLM post-processor for industrial ASR."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Dict, Optional

from industrial_asr.postprocess.llm_runtime import LLMRuntime

if TYPE_CHECKING:
    from industrial_asr.knowledge.schema import EvidencePackage


_SYSTEM_PROMPT = """你是工业语音识别的后处理助手。输入是 ASR + 标点恢复 + 规则处理后的文本。
你只能做以下三件事，不得改写原意：
1. 修正工业术语的标准写法（如 {term_examples} 等）
2. 修正错误码、ParID、驱动器型号的数字格式
3. 修正词语中的同音错字（如工业短语中的同音误识别）

约束：
- 不允许新增原文中没有的实体
- 不允许删除原文
- 标点已在前面模块处理，不要重复添加
- 不确定时原样输出
- 输出只允许一行
"""

_USER_PROMPT_TEMPLATE = """当前句子的工业术语证据：
{evidence_lines}

输入：{text}
输出："""


def _render_term_dict_lines(term_dict: Dict[str, list]) -> str:
    """Render term_dict as 'canonical: alias1, alias2, ...' lines.

    Small LLMs (qwen2.5-1.5b-int4) parse Python repr unreliably; a flat
    per-line table is far more robust.
    """
    if not term_dict:
        return "(空)"
    return "\n".join(
        f"{canonical}: {', '.join(aliases)}"
        for canonical, aliases in term_dict.items()
    )


class LLMCorrector:
    """Apply restricted LLM-based correction; falls back gracefully on errors."""

    LENGTH_TOLERANCE = 0.3  # output length must be within ±30% of input
    DEFAULT_TIMEOUT_SECONDS = 2.0  # spec §6.6

    def __init__(
        self,
        runtime: LLMRuntime,
        term_dict: Dict[str, list],
        max_tokens: int = 256,
        timeout_label: str = "llm_corrector",
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
        evidence_only: bool = False,
    ):
        self._runtime = runtime
        self._term_dict = term_dict
        self._max_tokens = max_tokens
        self._timeout_label = timeout_label
        self._timeout_seconds = timeout_seconds
        self._evidence_only = evidence_only
        self.last_inference_ms = 0.0

    def _build_prompt(self, text: str, evidence: Optional["EvidencePackage"] = None) -> str:
        if evidence is not None:
            evidence_lines = evidence.to_prompt_block()
            term_examples = ", ".join(sorted(evidence.allowed_canonicals())[:5]) or "工业术语"
        else:
            evidence_lines = _render_term_dict_lines(self._term_dict)
            term_examples = ", ".join(list(self._term_dict.keys())[:5]) or "工业术语"
        sys_prompt = _SYSTEM_PROMPT.format(term_examples=term_examples)
        user_prompt = _USER_PROMPT_TEMPLATE.format(
            evidence_lines=evidence_lines,
            text=text,
        )
        return f"{sys_prompt}\n{user_prompt}"

    def correct(self, text: str, evidence: Optional["EvidencePackage"] = None) -> str:
        """Return LLM-corrected text, or original text on any failure."""
        if not text:
            return text
        if self._evidence_only and evidence is None:
            return text
        if evidence is not None and not evidence.matches:
            return text

        prompt = self._build_prompt(text, evidence=evidence)

        # spec §6.6: 整体 LLM 推理 >2s 必须降级回原始文本
        start = time.time()
        try:
            corrected = self._runtime.complete(prompt, max_tokens=self._max_tokens)
        except (RuntimeError, Exception):
            return text
        elapsed = time.time() - start
        self.last_inference_ms = elapsed * 1000.0

        if elapsed > self._timeout_seconds:
            return text

        if not corrected:
            return text

        # 检查是否越权改写：长度差异过大
        if len(corrected) > len(text) * (1 + self.LENGTH_TOLERANCE):
            return text
        if len(corrected) < len(text) * (1 - self.LENGTH_TOLERANCE):
            return text

        # 检查是否多行（prompt 要求单行）
        if "\n" in corrected:
            return text

        return corrected.strip()
