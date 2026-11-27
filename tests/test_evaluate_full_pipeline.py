import json
from pathlib import Path
from unittest.mock import MagicMock


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n",
        encoding="utf-8",
    )


def test_run_evaluation_scores_final_text_from_full_pipeline(tmp_path, monkeypatch):
    import scripts.evaluate_full_pipeline as mod
    from industrial_asr.pipeline.four_stage import PipelineResult

    manifest = tmp_path / "test.jsonl"
    _write_jsonl(
        manifest,
        [
            {
                "audio": str(tmp_path / "a.wav"),
                "reference_text": "ACOPOSD1驱动器范围。",
                "speaker": "s1",
                "domain": "industrial",
                "source_dataset": "industrial_real",
            }
        ],
    )

    fake_pipeline = MagicMock()
    fake_pipeline.run.return_value = PipelineResult(
        audio_path=str(tmp_path / "a.wav"),
        asr_text="ArkPos 第1驱动器范位",
        asr_backend="paraformer-large",
        punc_text="ArkPos 第1驱动器范位。",
        rule_text="ACOPOSD1驱动器范围。",
        final_text="ACOPOSD1驱动器范围。",
        triggered_rules=[{"pattern": "acopos_d1_canonical"}],
        degradation_chain=["llm_modified"],
    )

    monkeypatch.setattr(mod, "build_pipeline", lambda _config: fake_pipeline)
    monkeypatch.setattr(mod, "load_pipeline_config", lambda _path: {"asr_backend": "paraformer"})
    monkeypatch.setattr(mod, "probe_audio_seconds", lambda _audio: 2.0)

    outputs = mod.run_evaluation(
        config_path="unused.yaml",
        manifest=manifest,
        output_dir=tmp_path / "out",
        model_name="paraformer-full",
        keywords_path=tmp_path / "missing_keywords.json",
    )

    rows = [
        json.loads(line)
        for line in outputs["predictions"].read_text(encoding="utf-8").splitlines()
    ]
    summary = json.loads(outputs["summary"].read_text(encoding="utf-8"))

    assert rows[0]["raw_prediction"] == "ArkPos 第1驱动器范位"
    assert rows[0]["punc_text"] == "ArkPos 第1驱动器范位。"
    assert rows[0]["rule_text"] == "ACOPOSD1驱动器范围。"
    assert rows[0]["prediction"] == "ACOPOSD1驱动器范围。"
    assert rows[0]["postprocess"] == "full_pipeline"
    assert rows[0]["degradation_chain"] == ["llm_modified"]
    assert rows[0]["triggered_rules"] == [{"pattern": "acopos_d1_canonical"}]
    assert summary["overall"]["mean_cer"] == 0.0


def test_run_evaluation_compare_mode_scores_asr_only_and_full_pipeline(tmp_path, monkeypatch):
    import scripts.evaluate_full_pipeline as mod
    from industrial_asr.pipeline.four_stage import PipelineResult

    manifest = tmp_path / "test.jsonl"
    _write_jsonl(
        manifest,
        [
            {
                "audio": str(tmp_path / "a.wav"),
                "reference_text": "ACOPOSD1驱动器范围。",
                "speaker": "s1",
                "domain": "industrial",
                "source_dataset": "industrial_real",
            }
        ],
    )

    class FakePipeline:
        def __init__(self, mode):
            self.mode = mode

        def run(self, audio):
            final_text = (
                "ArkPos 第1驱动器范位"
                if self.mode == "asr_only"
                else "ACOPOSD1驱动器范围。"
            )
            return PipelineResult(
                audio_path=audio,
                asr_text="ArkPos 第1驱动器范位",
                asr_backend="sensevoice-small",
                punc_text="ArkPos 第1驱动器范位",
                rule_text=final_text,
                final_text=final_text,
            )

    built_modes = []

    def build_fake_pipeline(config):
        mode = "asr_only" if config["enable_rules"] is False else "full_pipeline"
        built_modes.append(
            {
                "mode": mode,
                "enable_punctuation": config["enable_punctuation"],
                "enable_llm": config["enable_llm"],
                "knowledge_enabled": config["knowledge"]["enabled"],
                "asr_prompt_enabled": config["asr_prompt"]["enabled"],
            }
        )
        return FakePipeline(mode)

    monkeypatch.setattr(mod, "build_pipeline", build_fake_pipeline)
    monkeypatch.setattr(
        mod,
        "load_pipeline_config",
        lambda _path: {
            "asr_backend": "sensevoice",
            "enable_punctuation": True,
            "enable_llm": True,
            "knowledge": {"enabled": True},
            "asr_prompt": {"enabled": True},
        },
    )
    monkeypatch.setattr(mod, "probe_audio_seconds", lambda _audio: 2.0)

    outputs = mod.run_evaluation(
        config_path="unused.yaml",
        manifest=manifest,
        output_dir=tmp_path / "out",
        model_name="sensevoice-compare",
        keywords_path=tmp_path / "missing_keywords.json",
        evaluation_mode="compare",
    )

    rows = [
        json.loads(line)
        for line in outputs["predictions"].read_text(encoding="utf-8").splitlines()
    ]
    summary = json.loads(outputs["summary"].read_text(encoding="utf-8"))

    assert [mode["mode"] for mode in built_modes] == ["asr_only", "full_pipeline"]
    assert built_modes[0] == {
        "mode": "asr_only",
        "enable_punctuation": False,
        "enable_llm": False,
        "knowledge_enabled": False,
        "asr_prompt_enabled": False,
    }
    assert [row["postprocess"] for row in rows] == ["asr_only", "full_pipeline"]
    assert rows[0]["prediction"] == "ArkPos 第1驱动器范位"
    assert rows[1]["prediction"] == "ACOPOSD1驱动器范围。"
    assert summary["by_postprocess"]["full_pipeline"]["mean_cer"] == 0.0
    assert (
        summary["by_postprocess"]["asr_only"]["mean_cer"]
        > summary["by_postprocess"]["full_pipeline"]["mean_cer"]
    )


def test_collect_audio_dir_records_without_references(tmp_path):
    import scripts.evaluate_full_pipeline as mod

    audio_dir = tmp_path / "audio"
    audio_dir.mkdir()
    (audio_dir / "b.mp3").write_bytes(b"fake")
    (audio_dir / "a.wav").write_bytes(b"fake")
    (audio_dir / "ignored.txt").write_text("x", encoding="utf-8")

    records = mod.collect_audio_records(audio_dir)

    assert [record.audio for record in records] == [
        str(audio_dir / "a.wav"),
        str(audio_dir / "b.mp3"),
    ]
    assert all(record.reference == "" for record in records)


def test_cli_can_override_backend_model_and_checkpoint(tmp_path):
    import scripts.evaluate_full_pipeline as mod

    config = {
        "asr_backend": "sensevoice",
        "sensevoice": {"model": "old", "device": "cpu"},
        "paraformer": {"model": "old-paraformer"},
    }

    updated = mod.apply_backend_overrides(
        config,
        backend="paraformer",
        model="outputs/models/funasr/paraformer-industrial-lora",
        checkpoint="model.pt.best",
        device="cuda:0",
        base_model=None,
        adapter=None,
    )

    assert updated["asr_backend"] == "paraformer"
    assert updated["paraformer"]["model"] == "outputs/models/funasr/paraformer-industrial-lora"
    assert updated["paraformer"]["checkpoint"] == "model.pt.best"
    assert updated["paraformer"]["device"] == "cuda:0"
    assert updated["sensevoice"]["model"] == "old"


def test_whisper_adapter_override_populates_lora_backend_config():
    import scripts.evaluate_full_pipeline as mod

    config = {
        "asr_backend": "whisper",
        "whisper": {"model_path": "old", "device": "cpu"},
    }

    updated = mod.apply_backend_overrides(
        config,
        backend="whisper",
        model=None,
        checkpoint=None,
        device="cuda",
        base_model="models/ct2-whisper",
        adapter="outputs/models/lora-adapter",
    )

    assert updated["whisper"]["model_path"] == "models/ct2-whisper"
    assert updated["whisper"]["adapter_path"] == "outputs/models/lora-adapter"
    assert updated["whisper"]["device"] == "cuda"


def test_run_evaluation_uses_pipeline_rules_without_canonical_double_expansion(tmp_path, monkeypatch):
    import scripts.evaluate_full_pipeline as mod
    from industrial_asr.asr_backend.base import ASRResult
    from industrial_asr.pipeline.four_stage import FourStagePipeline
    from industrial_asr.postprocess.rules import RuleNormalizer

    class FakeBackend:
        name = "fake"

        def __init__(self, outputs: dict[str, str]):
            self.outputs = outputs

        def transcribe(self, audio_path: str) -> ASRResult:
            return ASRResult(
                text=self.outputs[audio_path],
                has_punctuation=True,
                backend_name=self.name,
            )

        def transcribe_batch(self, audio_paths: list[str]) -> list[ASRResult]:
            return [self.transcribe(path) for path in audio_paths]

    audio_a = str(tmp_path / "a.wav")
    audio_b = str(tmp_path / "b.wav")
    manifest = tmp_path / "test.jsonl"
    _write_jsonl(
        manifest,
        [
            {"audio": audio_a, "reference_text": "mcTCs坐标系"},
            {"audio": audio_b, "reference_text": "Error -1067186135"},
        ],
    )

    def build_fake_pipeline(config):
        return FourStagePipeline(
            config=config,
            asr_backend=FakeBackend(
                {
                    audio_a: "mcTCs坐标系",
                    audio_b: "Error -1067186135",
                }
            ),
            punctuation=None,
            rule_normalizer=RuleNormalizer(),
            llm_corrector=None,
            knowledge_retriever=None,
        )

    monkeypatch.setattr(mod, "build_pipeline", build_fake_pipeline)
    monkeypatch.setattr(
        mod,
        "load_pipeline_config",
        lambda _path: {
            "asr_backend": "sensevoice",
            "enable_punctuation": False,
            "enable_llm": False,
        },
    )
    monkeypatch.setattr(mod, "probe_audio_seconds", lambda _audio: 1.0)

    outputs = mod.run_evaluation(
        config_path="unused.yaml",
        manifest=manifest,
        output_dir=tmp_path / "out",
        model_name="full-pipeline-double-expansion-regression",
        keywords_path=tmp_path / "missing_keywords.json",
    )

    rows = [
        json.loads(line)
        for line in outputs["predictions"].read_text(encoding="utf-8").splitlines()
    ]

    assert [row["rule_text"] for row in rows] == [
        "mcTCs坐标系",
        "Error -1067186135",
    ]
    assert [row["prediction"] for row in rows] == [
        "mcTCs坐标系",
        "Error -1067186135",
    ]
    assert "mcTCs坐标系坐标系" not in outputs["predictions"].read_text(encoding="utf-8")
    assert "Error -Error -1067186135" not in outputs["predictions"].read_text(encoding="utf-8")
