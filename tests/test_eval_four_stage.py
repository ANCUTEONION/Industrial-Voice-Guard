"""Eval script computes CER/WER/keyword-recall over four-stage pipeline output."""

import importlib.util
import json
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "eval_four_stage.py"


def test_eval_computes_cer_and_summary(tmp_path):
    spec = importlib.util.spec_from_file_location("eval_four_stage", SCRIPT)
    mod = importlib.util.module_from_spec(spec)

    predictions = tmp_path / "pred.jsonl"
    predictions.write_text(
        json.dumps({"reference": "你好世界", "final_text": "你好世界", "degradation_chain": []}) + "\n"
        + json.dumps({"reference": "今天天气不错", "final_text": "今天天气不好", "degradation_chain": []}) + "\n",
        encoding="utf-8",
    )

    out_summary = tmp_path / "summary.json"
    keywords = tmp_path / "keywords.json"
    keywords.write_text(json.dumps({"ACOPOStrak": ["ArcPos Track"]}), encoding="utf-8")

    predictions_str = str(predictions)
    output_str = str(out_summary)
    keyword_dict_str = str(keywords)

    class Args:
        predictions = predictions_str
        output = output_str
        keyword_dict = keyword_dict_str

    spec.loader.exec_module(mod)
    mod.main(Args())

    summary = json.loads(out_summary.read_text(encoding="utf-8"))
    assert "mean_cer" in summary
    assert summary["count"] == 2
    assert 0.0 < summary["mean_cer"] < 1.0
