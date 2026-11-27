from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path


def test_main_records_failed_backend_and_continues(tmp_path, monkeypatch):
    import scripts.run_report_full_pipeline_benchmarks as mod

    output_root = tmp_path / "bench"
    calls: list[str] = []

    monkeypatch.setattr(
        mod,
        "parse_args",
        lambda: argparse.Namespace(
            manifest="manifest.jsonl",
            config="configs/four_stage_pipeline.yaml",
            output_root=str(output_root),
            gpu_index="1",
            cuda_visible_devices="1",
            sample_interval=0.01,
            skip_existing=False,
            evaluation_mode="full_pipeline",
        ),
    )
    monkeypatch.setattr(
        mod,
        "backend_specs",
        lambda root: [
            {"backend": "sensevoice", "model_name": "sense", "output_dir": root / "sense", "args": []},
            {"backend": "paraformer", "model_name": "para", "output_dir": root / "para", "args": []},
        ],
    )

    def fake_run_one(spec, **_kwargs):
        calls.append(spec["backend"])
        return {
            "backend": spec["backend"],
            "model_name": spec["model_name"],
            "output_dir": str(spec["output_dir"]),
            "summary_path": str(Path(spec["output_dir"]) / "summary.json"),
            "log_path": str(Path(spec["output_dir"]) / "run.log"),
            "return_code": -11 if spec["backend"] == "sensevoice" else 0,
            "summary_overall": {},
        }

    monkeypatch.setattr(mod, "run_one", fake_run_one)
    monkeypatch.setattr(mod, "collect_environment", lambda _gpu_index: {})

    try:
        mod.main()
    except SystemExit as exc:
        assert exc.code == 1
    else:
        raise AssertionError("main should keep nonzero final status when any backend fails")

    assert calls == ["sensevoice", "paraformer"]
    report = json.loads((output_root / "benchmark_summary.json").read_text(encoding="utf-8"))
    assert [result["backend"] for result in report["results"]] == ["sensevoice", "paraformer"]
    assert [result["return_code"] for result in report["results"]] == [-11, 0]


def test_run_one_passes_requested_evaluation_mode(tmp_path, monkeypatch):
    import scripts.run_report_full_pipeline_benchmarks as mod

    commands: list[list[str]] = []

    class FakeProcess:
        returncode = 0

        def __init__(self, command, **_kwargs):
            commands.append(command)
            self._polled = False

        def poll(self):
            if self._polled:
                return self.returncode
            self._polled = True
            return None

    monkeypatch.setattr(subprocess, "Popen", FakeProcess)
    monkeypatch.setattr(mod, "query_gpu_used_mib", lambda _gpu_index: 100)
    monkeypatch.setattr(mod.time, "sleep", lambda _seconds: None)
    monkeypatch.setattr(mod, "REPO_ROOT", tmp_path)

    output_dir = tmp_path / "out"
    output_dir.mkdir()
    (output_dir / "summary.json").write_text(json.dumps({"overall": {"count": 1}}), encoding="utf-8")

    mod.run_one(
        spec={"backend": "sensevoice", "model_name": "sense", "output_dir": output_dir, "args": []},
        config="configs/four_stage_pipeline.yaml",
        manifest="manifest.jsonl",
        gpu_index="1",
        cuda_visible_devices="1",
        sample_interval=0.01,
        evaluation_mode="asr_only",
    )

    assert "--evaluation-mode" in commands[0]
    mode_index = commands[0].index("--evaluation-mode") + 1
    assert commands[0][mode_index] == "asr_only"
