"""Head-to-head benchmark for ASR backends."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

# Allow running from project root
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from industrial_asr.asr_backend.base import ASRBackend
from industrial_asr.eval.metrics import cer, wer  # type: ignore


def load_manifest(
    path: str, audio_field: str = "audio_path", text_field: str = "text"
) -> List[dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def resolve_audio_path(rel_path: str, audio_root: str) -> str:
    p = Path(rel_path)
    if not p.is_absolute():
        p = Path(audio_root) / p
    return str(p)


def _probe_duration_soundfile(audio_path: str) -> Optional[float]:
    """Best-effort audio duration probe via soundfile; returns None if unavailable."""
    try:
        import soundfile as sf  # type: ignore
    except ImportError:
        return None
    try:
        info = sf.info(audio_path)
    except Exception:
        return None
    return float(info.frames) / float(info.samplerate) if info.samplerate else None


def collect_total_audio_seconds(
    manifest: List[dict],
    audio_root: str,
    audio_field: str,
    duration_field: Optional[str] = None,
) -> float:
    """Sum per-sample audio durations in seconds.

    - If duration_field is given and present on rows, sum that.
    - Otherwise, probe each audio file with soundfile (best effort).
    - Returns 0.0 with a printed warning if neither path produces a value.
    """
    if duration_field:
        total = 0.0
        used = 0
        for r in manifest:
            d = r.get(duration_field)
            if d is None:
                continue
            try:
                total += float(d)
                used += 1
            except (TypeError, ValueError):
                continue
        if used > 0:
            return total

    total = 0.0
    used = 0
    for r in manifest:
        audio_path = resolve_audio_path(r[audio_field], audio_root)
        d = _probe_duration_soundfile(audio_path)
        if d is not None:
            total += d
            used += 1
    if used == 0:
        print(
            "[warn] no audio durations could be resolved; mean_rtf will be 0. "
            "Pass --audio-duration-field or install soundfile.",
            file=sys.stderr,
        )
    return total


def transcribe_manifest(
    backend: ASRBackend,
    manifest: List[dict],
    audio_root: str,
    audio_field: str,
    text_field: str = "text",
    duration_field: Optional[str] = None,
) -> List[dict]:
    audio_paths = [resolve_audio_path(r[audio_field], audio_root) for r in manifest]
    refs = [r.get(text_field, "") for r in manifest]
    results = backend.transcribe_batch(audio_paths)

    out = []
    for r, res, ref in zip(manifest, results, refs):
        pred = res.text
        out.append(
            {
                "audio_path": r[audio_field],
                "reference": ref,
                "prediction": pred,
                "cer": cer(ref, pred),
                "wer": wer(ref, pred),
                "inference_ms": res.inference_ms,
                "language": res.language,
                "logprob_mean": res.logprob_mean,
                "has_punctuation": res.has_punctuation,
                "backend": res.backend_name,
            }
        )
    return out


def summarize(
    predictions: List[dict], total_audio_seconds: float = 0.0
) -> dict:
    n = len(predictions)
    if n == 0:
        return {
            "count": 0,
            "mean_cer": 0.0,
            "mean_wer": 0.0,
            "mean_inference_ms": 0.0,
            "mean_rtf": 0.0,
        }
    mean_cer = sum(p["cer"] for p in predictions) / n
    mean_wer = sum(p["wer"] for p in predictions) / n
    mean_inference = sum(p["inference_ms"] for p in predictions) / n
    if total_audio_seconds > 0:
        mean_rtf = (mean_inference / 1000.0) / (total_audio_seconds / n)
    else:
        mean_rtf = 0.0
    return {
        "count": n,
        "mean_cer": mean_cer,
        "mean_wer": mean_wer,
        "mean_inference_ms": mean_inference,
        "mean_rtf": mean_rtf,
    }


def main(
    args: argparse.Namespace, backend: Optional[ASRBackend] = None
) -> None:
    manifest = load_manifest(
        args.manifest, args.audio_field, args.text_field
    )
    if backend is None:
        from industrial_asr.asr_backend.factory import create_backend

        try:
            import yaml  # type: ignore
        except ImportError as exc:  # pragma: no cover - explicit guidance
            raise SystemExit(
                "PyYAML is required when --backend-config is used; "
                "install pyyaml or pass a backend instance directly."
            ) from exc

        with open(args.backend_config, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f)
        backend = create_backend(config)

    total_audio_seconds = collect_total_audio_seconds(
        manifest,
        args.audio_root,
        args.audio_field,
        duration_field=getattr(args, "audio_duration_field", None),
    )

    predictions = transcribe_manifest(
        backend, manifest, args.audio_root, args.audio_field, args.text_field
    )
    summary = summarize(predictions, total_audio_seconds=total_audio_seconds)

    out_preds_path = Path(args.output_predictions)
    out_summary_path = Path(args.output_summary)
    out_preds_path.parent.mkdir(parents=True, exist_ok=True)
    out_summary_path.parent.mkdir(parents=True, exist_ok=True)

    with open(out_preds_path, "w", encoding="utf-8") as f:
        for p in predictions:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    with open(out_summary_path, "w", encoding="utf-8") as f:
        json.dump(
            {"backend": backend.name, "summary": summary},
            f,
            ensure_ascii=False,
            indent=2,
        )

    print(f"Backend: {backend.name}")
    print(f"Count: {summary['count']}")
    print(f"Mean CER: {summary['mean_cer']:.4f}")
    print(f"Mean WER: {summary['mean_wer']:.4f}")
    print(f"Mean RTF: {summary['mean_rtf']:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--audio-root", default=".")
    parser.add_argument("--audio-field", default="audio_path")
    parser.add_argument("--text-field", default="text")
    parser.add_argument(
        "--backend-config", default="configs/asr_backends.yaml"
    )
    parser.add_argument(
        "--audio-duration-field",
        default=None,
        help="Manifest field holding per-sample audio duration in seconds. "
        "If absent, soundfile is used to probe each audio file.",
    )
    parser.add_argument("--output-predictions", required=True)
    parser.add_argument("--output-summary", required=True)
    args = parser.parse_args()
    main(args)
