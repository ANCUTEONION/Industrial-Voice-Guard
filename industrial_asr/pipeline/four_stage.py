"""Four-stage ASR pipeline: ASR -> punctuation -> rules -> LLM."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from industrial_asr.asr_backend.base import ASRBackend, ASRResult
from industrial_asr.knowledge.retriever import KnowledgeRetriever
from industrial_asr.knowledge.schema import EvidencePackage
from industrial_asr.postprocess.llm_corrector import LLMCorrector
from industrial_asr.postprocess.punctuation import PunctuationRestorer
from industrial_asr.postprocess.rules import RuleNormalizer
from industrial_asr.postprocess.validator import CorrectionValidator


@dataclass
class PipelineResult:
    """End-to-end output of the four-stage pipeline for one audio file."""

    audio_path: str
    asr_text: str
    asr_backend: str
    punc_text: str = ""
    rule_text: str = ""
    final_text: str = ""
    triggered_rules: List[dict] = field(default_factory=list)
    degradation_chain: List[str] = field(default_factory=list)
    evidence: Dict[str, Any] = field(default_factory=dict)
    validator: Dict[str, Any] = field(default_factory=dict)


class FourStagePipeline:
    """Orchestrate ASR -> punctuation -> rules -> LLM with graceful degradation."""

    def __init__(
        self,
        config: Dict[str, Any],
        asr_backend: ASRBackend,
        punctuation: Optional[PunctuationRestorer] = None,
        rule_normalizer: Optional[RuleNormalizer] = None,
        llm_corrector: Optional[LLMCorrector] = None,
        knowledge_retriever: Optional[KnowledgeRetriever] = None,
        validator: Optional[CorrectionValidator] = None,
    ):
        self.config = config
        self.backend = asr_backend
        self.punctuation = punctuation
        self.rule_normalizer = rule_normalizer or RuleNormalizer()
        self.llm_corrector = llm_corrector
        self.knowledge_retriever = knowledge_retriever
        self.validator = validator or CorrectionValidator()

        self._enable_punct = config.get("enable_punctuation", True)
        self._enable_rules = config.get("enable_rules", True)
        self._enable_llm = config.get("enable_llm", True)

    def run(self, audio_path: str) -> PipelineResult:
        """Run the pipeline for one audio file; degrade gracefully on errors."""
        result = PipelineResult(
            audio_path=audio_path,
            asr_text="",
            asr_backend=self.backend.name,
        )

        # Stage 1: ASR
        try:
            asr_res: ASRResult = self.backend.transcribe(audio_path)
        except Exception as e:
            result.degradation_chain.append(f"asr_failed: {e}")
            return result
        result.asr_text = asr_res.text

        # Stage 2: Punctuation (conditional)
        punc_text = asr_res.text
        if self._enable_punct and self.punctuation is not None and not asr_res.has_punctuation:
            try:
                punc_text = self.punctuation.restore(asr_res.text)
            except Exception as e:
                result.degradation_chain.append(f"punctuation_failed: {e}")
        result.punc_text = punc_text

        # Stage 2.5: sentence-scoped knowledge evidence
        evidence: EvidencePackage | None = None
        if self.knowledge_retriever is not None:
            try:
                evidence = self.knowledge_retriever.retrieve(punc_text)
                result.evidence = {
                    "matches": [
                        {
                            "canonical": match.term.canonical,
                            "aliases": match.term.aliases,
                            "matched_aliases": match.matched_aliases,
                            "matched_contexts": match.matched_contexts,
                            "score": match.score,
                        }
                        for match in evidence.matches
                    ]
                }
            except Exception as e:
                result.degradation_chain.append(f"knowledge_failed: {e}")

        # Stage 3: Rules
        rule_text = punc_text
        if self._enable_rules:
            try:
                rule_text = self.rule_normalizer.normalize(punc_text, evidence=evidence)
                result.triggered_rules = list(self.rule_normalizer.last_triggered)
            except Exception as e:
                result.degradation_chain.append(f"rules_failed: {e}")
                rule_text = punc_text
        result.rule_text = rule_text

        # Stage 4: LLM (optional)
        final_text = rule_text
        if self._enable_llm and self.llm_corrector is not None:
            try:
                candidate = self.llm_corrector.correct(rule_text, evidence=evidence)
                validation = self.validator.validate(rule_text, candidate, evidence)
                result.validator = {
                    "accepted": validation.accepted,
                    "reason": validation.reason,
                }
                if validation.accepted:
                    final_text = candidate
                else:
                    final_text = rule_text
                    result.degradation_chain.append(f"llm_rejected:{validation.reason}")
                if final_text != rule_text:
                    result.degradation_chain.append("llm_modified")
            except Exception as e:
                result.degradation_chain.append(f"llm_failed: {e}")
                final_text = rule_text
        result.final_text = final_text

        return result
