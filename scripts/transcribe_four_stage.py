"""Four-stage pipeline CLI: ASR -> punctuation -> rules -> LLM."""

from __future__ import annotations

import argparse
import inspect
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from industrial_asr.asr_backend.factory import create_backend
from industrial_asr.knowledge.prompting import build_hotword_list, build_initial_prompt
from industrial_asr.knowledge.retriever import KnowledgeRetriever
from industrial_asr.knowledge.store import KnowledgeStore
from industrial_asr.postprocess.llm_corrector import LLMCorrector
from industrial_asr.postprocess.llm_runtime import LLMRuntime
from industrial_asr.postprocess.punctuation import PunctuationRestorer
from industrial_asr.postprocess.rules import RuleNormalizer
from industrial_asr.postprocess.validator import CorrectionValidator
from industrial_asr.pipeline.four_stage import FourStagePipeline
from scripts.prepare_qwen_llm import preflight_qwen_llm


def load_manifest(path: str, audio_field: str = "audio_path") -> List[dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_term_dict(path: str) -> Dict[str, list]:
    """Load term dict from YAML or JSON."""
    p = Path(path)
    if not p.exists():
        return {}
    text = p.read_text(encoding="utf-8")
    if p.suffix in (".yaml", ".yml"):
        import yaml
        data = yaml.safe_load(text)
        seed_terms = data.get("seed_terms", data) if isinstance(data, dict) else {}
        # industrial_terms.yaml 用 seed_terms.manual_terms 列表
        out = {}
        for entry in seed_terms.get("manual_terms", []):
            canonical = entry.get("canonical")
            aliases = entry.get("aliases", [])
            if canonical:
                out[canonical] = aliases
        return out
    elif p.suffix == ".json":
        return json.loads(text)
    return {}


def build_knowledge_components(config: Dict[str, Any]):
    kcfg = config.get("knowledge", {})
    if not kcfg.get("enabled", False):
        return None, None
    path = kcfg.get("path") or config.get("term_dict_path") or "configs/industrial_terms.yaml"
    store = KnowledgeStore.from_path(path)
    retriever = KnowledgeRetriever(
        store,
        top_k=int(kcfg.get("top_k", 8)),
        min_score=float(kcfg.get("min_score", 1.0)),
    )
    return store, retriever


def build_rule_normalizer(knowledge_enabled: bool = False) -> RuleNormalizer:
    if not knowledge_enabled:
        return RuleNormalizer()

    from industrial_asr.inference.term_corrector import IndustrialTermCorrector

    return RuleNormalizer(term_corrector=IndustrialTermCorrector({}))


def apply_asr_knowledge_prompts(
    config: Dict[str, Any],
    knowledge_store: KnowledgeStore | None,
) -> None:
    if knowledge_store is None or not config.get("asr_prompt", {}).get("enabled", False):
        return

    backend_name = str(config.get("asr_backend", ""))
    section = dict(config.get(backend_name, {}))
    max_terms = int(config.get("asr_prompt", {}).get("max_terms", 80))

    if backend_name == "whisper":
        if not section.get("initial_prompt"):
            initial_prompt = build_initial_prompt(knowledge_store, max_terms=max_terms)
            if initial_prompt:
                section["initial_prompt"] = initial_prompt
    elif backend_name in {"sensevoice", "paraformer"}:
        if not section.get("hotwords"):
            hotwords = build_hotword_list(knowledge_store, max_terms=max_terms)
            if hotwords:
                section["hotwords"] = hotwords
    else:
        return

    config[backend_name] = section


def build_pipeline(config: Dict[str, Any]) -> FourStagePipeline:
    knowledge_store, knowledge_retriever = build_knowledge_components(config)
    apply_asr_knowledge_prompts(config, knowledge_store)

    backend = create_backend(config)

    punctuation = None
    if config.get("enable_punctuation", True):
        pcfg = config.get("punctuation", {"model": "ct-punc", "device": "cpu"})
        try:
            punctuation = PunctuationRestorer(**pcfg)
        except ImportError:
            print(f"[warn] punctuation backend unavailable; skipping", file=sys.stderr)

    rule_normalizer = build_rule_normalizer(knowledge_enabled=knowledge_retriever is not None)

    llm_corrector = None
    if config.get("enable_llm", False):
        lcfg = config.get("llm", {})
        if lcfg.get("model_path"):
            status = preflight_qwen_llm(lcfg["model_path"])
            if not status.ok:
                detail = "; ".join(status.messages)
                print(f"[warn] llm_unavailable: {detail}; skipping", file=sys.stderr)
            else:
                try:
                    runtime_kwargs = {
                        key: value
                        for key, value in lcfg.items()
                        if key
                        in {
                            "model_path",
                            "n_ctx",
                            "n_threads",
                            "n_gpu_layers",
                            "name",
                            "max_tokens",
                        }
                    }
                    runtime = LLMRuntime(**runtime_kwargs)
                    term_dict = load_term_dict(config.get("term_dict_path", ""))
                    corrector_kwargs = {
                        "runtime": runtime,
                        "term_dict": term_dict,
                    }
                    if _call_accepts_kwarg(LLMCorrector, "evidence_only"):
                        corrector_kwargs["evidence_only"] = bool(
                            lcfg.get("evidence_only", False)
                        )
                    llm_corrector = LLMCorrector(**corrector_kwargs)
                except Exception as e:
                    print(f"[warn] llm_unavailable: {e}; skipping", file=sys.stderr)

    return FourStagePipeline(
        config=config,
        asr_backend=backend,
        punctuation=punctuation,
        rule_normalizer=rule_normalizer,
        llm_corrector=llm_corrector,
        knowledge_retriever=knowledge_retriever,
        validator=CorrectionValidator(
            max_length_delta=float(config.get("validator", {}).get("max_length_delta", 0.3))
        ),
    )


def _call_accepts_kwarg(callable_obj, kwarg: str) -> bool:
    try:
        signature = inspect.signature(callable_obj)
    except (TypeError, ValueError):
        return True
    if kwarg in signature.parameters:
        return True
    return any(
        parameter.kind == inspect.Parameter.VAR_KEYWORD
        for parameter in signature.parameters.values()
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--audio-root", default=".")
    parser.add_argument("--audio-field", default="audio_path")
    parser.add_argument("--text-field", default="text")
    parser.add_argument("--config", default="configs/four_stage_pipeline.yaml")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    import yaml
    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    pipeline = build_pipeline(config)
    manifest = load_manifest(args.manifest, args.audio_field)

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    n = 0
    total_ms = 0.0
    with open(args.output, "w", encoding="utf-8") as fout:
        for row in manifest:
            audio_path = row[args.audio_field]
            if not Path(audio_path).is_absolute():
                audio_path = str(Path(args.audio_root) / audio_path)
            start = time.time()
            result = pipeline.run(audio_path)
            elapsed_ms = (time.time() - start) * 1000
            total_ms += elapsed_ms
            n += 1

            out_row = {
                "audio_path": audio_path,
                "reference": row.get(args.text_field, ""),
                **{
                    "asr_text": result.asr_text,
                    "asr_backend": result.asr_backend,
                    "punc_text": result.punc_text,
                    "rule_text": result.rule_text,
                    "final_text": result.final_text,
                    "triggered_rules": result.triggered_rules,
                    "degradation_chain": result.degradation_chain,
                    "elapsed_ms": elapsed_ms,
                },
            }
            fout.write(json.dumps(out_row, ensure_ascii=False) + "\n")

    print(f"Processed {n} samples in {total_ms:.0f}ms (mean {total_ms / max(n, 1):.0f}ms/sample)")


if __name__ == "__main__":
    main()
