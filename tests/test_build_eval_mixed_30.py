from __future__ import annotations

import importlib.util
import json
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "build_eval_mixed_30.py"


def load_module():
    spec = importlib.util.spec_from_file_location("build_eval_mixed_30", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def write_fake_sample_programs(root: Path) -> Path:
    sample_root = root / "sample_programs" / "人声样本"
    sample_root.mkdir(parents=True)
    (sample_root / "测试语音文本原稿.txt").write_text(
        "\n".join(
            [
                "1.如何检查AcOPOstrak轨道上的导轨是否正确安装?",
                "2.压片机的供料靴底板调整时，什么情况下需要将铜质密封条更换为尼龙密封条?",
                "3.AcOPOSmulti和AcOPOs P3的编码器接口有什么差别?",
            ]
        ),
        encoding="utf-8",
    )
    for speaker in ("人声样本1", "人声样本2"):
        folder = sample_root / speaker
        folder.mkdir()
        for label_id in (1, 2, 3):
            for group_id in (1, 2):
                (folder / f"SPK-{group_id}-{label_id}.mp3").write_bytes(f"{speaker}-{group_id}-{label_id}".encode())
    return sample_root


def test_select_human_samples_keeps_one_audio_per_label(tmp_path: Path):
    module = load_module()
    sample_root = write_fake_sample_programs(tmp_path)

    samples = module.select_human_samples(sample_root, count=3, seed=7)

    assert len(samples) == 3
    assert sorted(sample["label_id"] for sample in samples) == [1, 2, 3]
    assert len({sample["reference_text"] for sample in samples}) == 3
    assert all(Path(sample["source_audio"]).exists() for sample in samples)


def test_tts_specs_have_unique_non_training_texts():
    module = load_module()
    existing = {module.normalize_text("今天天气不错，我们下班后去吃饭吧。")}

    daily = module.make_daily_tts_specs(existing_texts=existing)
    industrial = module.make_industrial_tts_specs(existing_texts=existing)

    all_texts = [item["reference_text"] for item in daily + industrial]
    assert len(daily) == 10
    assert len(industrial) == 10
    assert len(set(map(module.normalize_text, all_texts))) == 20
    assert all(item["difficulty"] == index for index, item in enumerate(daily, start=1))
    assert all(item["difficulty"] == index for index, item in enumerate(industrial, start=1))
    assert module.normalize_text("今天天气不错，我们下班后去吃饭吧。") not in set(map(module.normalize_text, all_texts))


def test_load_minimax_api_key_reads_claude_local_minimax_settings(tmp_path: Path, monkeypatch):
    module = load_module()
    monkeypatch.delenv("MINIMAX_API_KEY", raising=False)
    claude_dir = tmp_path / ".claude"
    claude_dir.mkdir()
    (claude_dir / "settings.local-minimax.json").write_text(
        json.dumps({"ANTHROPIC_AUTH_TOKEN": "minimax-test-token"}),
        encoding="utf-8",
    )

    key = module.load_minimax_api_key(tmp_path)

    assert key == "minimax-test-token"


def test_load_minimax_api_key_reads_nested_claude_env_token(tmp_path: Path, monkeypatch):
    module = load_module()
    monkeypatch.delenv("MINIMAX_API_KEY", raising=False)
    claude_dir = tmp_path / ".claude"
    claude_dir.mkdir()
    (claude_dir / "settings.local-minimax.json").write_text(
        json.dumps({"env": {"ANTHROPIC_AUTH_TOKEN": "nested-minimax-token"}}),
        encoding="utf-8",
    )

    key = module.load_minimax_api_key(tmp_path)

    assert key == "nested-minimax-token"


def test_build_dataset_writes_manifest_labels_and_copies_human_audio(tmp_path: Path):
    module = load_module()
    sample_root = write_fake_sample_programs(tmp_path)
    out_dir = tmp_path / "voice_datasets" / "eval_mixed_30"

    records = module.build_dataset(
        sample_root=sample_root,
        output_dir=out_dir,
        count_per_group=3,
        skip_tts=True,
        existing_texts=set(),
    )

    assert len(records) == 9
    assert (out_dir / "manifest.jsonl").exists()
    assert (out_dir / "labels_merged.json").exists()
    assert len(list((out_dir / "labels").glob("*.json"))) == 9
    assert len(list((out_dir / "audio").glob("human_*.mp3"))) == 3

    manifest_rows = [
        json.loads(line)
        for line in (out_dir / "manifest.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(manifest_rows) == 9
    assert all(row["audio"] for row in manifest_rows)
    assert all(row["reference_text"] for row in manifest_rows)
    assert {row["source_dataset"] for row in manifest_rows} == {
        "sample_programs",
        "daily_tts",
        "industrial_tts",
    }

    merged = json.loads((out_dir / "labels_merged.json").read_text(encoding="utf-8"))
    assert len(merged["records"]) == 9
    assert merged["summary"]["total"] == 9
