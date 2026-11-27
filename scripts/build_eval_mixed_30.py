#!/usr/bin/env python3
"""Build a 30-sample mixed evaluation dataset for the full pipeline."""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
import shutil
import sys
import time
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SAMPLE_ROOT = REPO_ROOT / "sample_programs" / "人声样本"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "voice_datasets" / "eval_mixed_30"
PROMPT = "<|ASR|>"
TEXT_LANGUAGE = "<|zh|>"
WITH_ITN = "<|withitn|>"


DAILY_TEXTS = [
    "好的，我现在去楼下取快递。",
    "你把会议链接发给我，我十分钟后加入。",
    "今天晚饭简单一点，煮面再加两个鸡蛋就行。",
    "如果地铁晚点，你先到门口等我，不用再打电话。",
    "请帮我查一下明天上午九点到上海虹桥的高铁票。",
    "我刚才把文档改完了，标题和摘要还需要你再看一遍。",
    "下午三点半提醒我给物业打电话，顺便确认水电费有没有缴清。",
    "外面雨下得有点大，你出门记得带伞，最好再穿一双防滑鞋。",
    "我们把周末计划改到星期天上午，先去医院取报告，再去超市买东西。",
    "如果导航显示前方拥堵超过二十分钟，就改走高架，到了以后给我发定位。",
]


INDUSTRIAL_TEXTS = [
    "查看一号产线当前的运行状态。",
    "读取变频器的母线电压和输出电流。",
    "把机器人回零后，再切换到自动模式。",
    "查询伺服轴三的跟随误差是否超过设定范围。",
    "将包装机输送带速度调整到每分钟二十四米。",
    "如果安全门被打开，立即停止主轴并保持报警状态。",
    "记录温控模块二的实时温度，并在超过六十五度时触发告警。",
    "检查 ACOPOS P3 驱动器的编码器反馈，确认没有断线或相位错误。",
    "把 B&R 控制器的任务周期改为两毫秒，然后重新下载配置并热启动。",
    "当工位 C 的光电传感器连续三次未检测到物料时，暂停小车并提示操作员复位。",
]


VOICE_ROTATION = [
    "Chinese (Mandarin)_Straightforward_Boy",
    "female-shaonv",
    "Chinese (Mandarin)_Sincere_Adult",
    "female-yujie",
]


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", "", text).strip().lower()


def parse_label_texts(sample_root: str | Path) -> dict[int, str]:
    path = Path(sample_root) / "测试语音文本原稿.txt"
    labels: dict[int, str] = {}
    pattern = re.compile(r"^\s*(\d+)[.、]\s*(.+?)\s*$")
    for line in path.read_text(encoding="utf-8").splitlines():
        match = pattern.match(line)
        if not match:
            continue
        label_id, text = match.groups()
        labels[int(label_id)] = text
    if not labels:
        raise ValueError(f"{path}: no numbered labels found")
    return labels


def select_human_samples(sample_root: str | Path, count: int = 10, seed: int = 20260705) -> list[dict[str, Any]]:
    root = Path(sample_root)
    labels = parse_label_texts(root)
    selected_ids = sorted(labels)[:count]
    rng = random.Random(seed)
    samples: list[dict[str, Any]] = []
    for label_id in selected_ids:
        candidates = sorted(root.glob(f"人声样本*/*-*-{label_id}.mp3"))
        if not candidates:
            raise FileNotFoundError(f"{root}: missing audio for label {label_id}")
        audio = rng.choice(candidates)
        samples.append(
            {
                "key": f"human_{label_id:02d}_{audio.stem}",
                "source_audio": str(audio),
                "reference_text": labels[label_id],
                "label_id": label_id,
                "difficulty": label_id,
                "source_dataset": "sample_programs",
                "domain": "industrial",
                "speaker": audio.parent.name,
            }
        )
    return samples


def _make_tts_specs(
    prefix: str,
    texts: list[str],
    domain: str,
    source_dataset: str,
    existing_texts: set[str],
) -> list[dict[str, Any]]:
    seen = set(existing_texts)
    specs = []
    for index, text in enumerate(texts, start=1):
        normalized = normalize_text(text)
        if normalized in seen:
            raise ValueError(f"duplicate TTS text detected: {text}")
        seen.add(normalized)
        specs.append(
            {
                "key": f"{prefix}_{index:02d}",
                "reference_text": text,
                "label_id": index,
                "difficulty": index,
                "source_dataset": source_dataset,
                "domain": domain,
                "speaker": "minimax",
                "voice_id": VOICE_ROTATION[(index - 1) % len(VOICE_ROTATION)],
                "speed": 0.92 + min(index, 6) * 0.02,
            }
        )
    return specs


def make_daily_tts_specs(existing_texts: set[str] | None = None) -> list[dict[str, Any]]:
    return _make_tts_specs("daily_tts", DAILY_TEXTS, "daily", "daily_tts", existing_texts or set())


def make_industrial_tts_specs(existing_texts: set[str] | None = None) -> list[dict[str, Any]]:
    return _make_tts_specs(
        "industrial_tts",
        INDUSTRIAL_TEXTS,
        "industrial",
        "industrial_tts",
        existing_texts or set(),
    )


def collect_existing_texts(repo_root: str | Path, exclude_output_dir: str | Path | None = None) -> set[str]:
    root = Path(repo_root)
    excluded = Path(exclude_output_dir).resolve() if exclude_output_dir else None
    texts: set[str] = set()

    def add(value: object) -> None:
        if isinstance(value, str) and value.strip():
            texts.add(normalize_text(value))

    for manifest in (root / "voice_datasets").glob("manifests/**/*.jsonl"):
        if excluded and excluded in manifest.resolve().parents:
            continue
        for line in manifest.read_text(encoding="utf-8", errors="ignore").splitlines():
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            for field in ("reference_text", "target", "text"):
                add(row.get(field))

    sample_text = root / "sample_programs" / "人声样本" / "测试语音文本原稿.txt"
    if sample_text.exists():
        for label in parse_label_texts(sample_text.parent).values():
            add(label)

    tts_csv = root / "voice_datasets" / "industrial_tts" / "tts_texts.csv"
    if tts_csv.exists():
        with tts_csv.open("r", encoding="utf-8", errors="ignore", newline="") as file:
            for row in csv.DictReader(file):
                for value in row.values():
                    add(value)

    return texts


def load_minimax_api_key(repo_root: str | Path = REPO_ROOT) -> str:
    import os

    root = Path(repo_root)
    key = os.environ.get("MINIMAX_API_KEY", "").strip()
    if key:
        return key

    minimax_key = root / ".minimax_key"
    if minimax_key.exists():
        key = minimax_key.read_text(encoding="utf-8").strip()
        if key:
            return key

    claude_minimax = root / ".claude" / "settings.local-minimax.json"
    if claude_minimax.exists():
        try:
            data = json.loads(claude_minimax.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"{claude_minimax}: invalid JSON") from exc
        key = str(data.get("ANTHROPIC_AUTH_TOKEN", "")).strip()
        if key:
            return key
        env = data.get("env", {})
        if isinstance(env, dict):
            key = str(env.get("ANTHROPIC_AUTH_TOKEN", "")).strip()
            if key:
                return key
    return ""


def _record_with_paths(sample: dict[str, Any], audio_path: Path, label_path: Path, status: str) -> dict[str, Any]:
    record = {
        "key": sample["key"],
        "audio": str(audio_path),
        "source": str(audio_path),
        "target": sample["reference_text"],
        "reference_text": sample["reference_text"],
        "source_len": len(str(audio_path)),
        "target_len": len(sample["reference_text"]),
        "speaker": sample.get("speaker", "unknown"),
        "domain": sample["domain"],
        "noise_level": "clean",
        "source_dataset": sample["source_dataset"],
        "accent_label": "",
        "subset": "eval_mixed_30",
        "canonical_text_id": sample["key"],
        "sample_weight": 1.0,
        "prompt": PROMPT,
        "text_language": TEXT_LANGUAGE,
        "with_or_wo_itn": WITH_ITN,
        "label_json": str(label_path),
        "difficulty": sample["difficulty"],
        "label_id": sample["label_id"],
        "audio_status": status,
    }
    if "voice_id" in sample:
        record["voice_id"] = sample["voice_id"]
        record["tts_speed"] = sample["speed"]
    return record


def synthesize_tts_audio(sample: dict[str, Any], audio_dir: Path, audio_format: str = "mp3") -> str:
    sys.path.insert(0, str(REPO_ROOT / "voice_gen"))
    from minimax_t2a_lib import MODEL_TURBO, synthesize  # type: ignore
    import minimax_t2a_lib as minimax_lib  # type: ignore

    api_key = load_minimax_api_key(REPO_ROOT)
    if not api_key:
        raise RuntimeError("MINIMAX_API_KEY, .minimax_key, or .claude/settings.local-minimax.json is required for TTS synthesis")
    minimax_lib.API_KEY = api_key

    expected = audio_dir / f"{sample['key']}.{audio_format}"
    if expected.exists() and expected.stat().st_size > 0:
        return "existing"
    synthesize(
        text=sample["reference_text"],
        model=MODEL_TURBO,
        voice_id=sample["voice_id"],
        speed=sample["speed"],
        audio_format=audio_format,
        sample_rate=32000,
        bitrate=128000,
        channel=1,
        output_dir=str(audio_dir),
        filename=sample["key"],
    )
    if not expected.exists() or expected.stat().st_size == 0:
        raise RuntimeError(f"TTS synthesis did not create {expected}")
    return "generated"


def build_dataset(
    sample_root: str | Path = DEFAULT_SAMPLE_ROOT,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    count_per_group: int = 10,
    seed: int = 20260705,
    skip_tts: bool = False,
    existing_texts: set[str] | None = None,
    delay: float = 0.5,
) -> list[dict[str, Any]]:
    out = Path(output_dir)
    audio_dir = out / "audio"
    label_dir = out / "labels"
    audio_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)

    existing = set(existing_texts) if existing_texts is not None else collect_existing_texts(REPO_ROOT, out)
    human = select_human_samples(sample_root, count=count_per_group, seed=seed)
    daily = make_daily_tts_specs(existing)[:count_per_group]
    expanded_existing = existing | {normalize_text(item["reference_text"]) for item in daily}
    industrial = make_industrial_tts_specs(expanded_existing)[:count_per_group]

    records: list[dict[str, Any]] = []
    for sample in human + daily + industrial:
        audio_path = audio_dir / f"{sample['key']}.mp3"
        status = "ready"
        if sample["source_dataset"] == "sample_programs":
            shutil.copy2(sample["source_audio"], audio_path)
        elif skip_tts:
            status = "pending_audio"
        else:
            status = synthesize_tts_audio(sample, audio_dir)
            time.sleep(delay)

        label_path = label_dir / f"{sample['key']}.json"
        record = _record_with_paths(sample, audio_path, label_path, status)
        label_path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        records.append(record)

    manifest_path = out / "manifest.jsonl"
    manifest_path.write_text(
        "\n".join(json.dumps(record, ensure_ascii=False) for record in records) + "\n",
        encoding="utf-8",
    )
    merged_path = out / "labels_merged.json"
    merged_path.write_text(
        json.dumps(
            {
                "summary": {
                    "total": len(records),
                    "sample_programs": sum(1 for r in records if r["source_dataset"] == "sample_programs"),
                    "daily_tts": sum(1 for r in records if r["source_dataset"] == "daily_tts"),
                    "industrial_tts": sum(1 for r in records if r["source_dataset"] == "industrial_tts"),
                    "pending_audio": sum(1 for r in records if r["audio_status"] == "pending_audio"),
                },
                "records": records,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    (out / "README.md").write_text(_readme_text(out, records), encoding="utf-8")
    return records


def _readme_text(out: Path, records: list[dict[str, Any]]) -> str:
    return "\n".join(
        [
            "# Eval Mixed 30",
            "",
            "用于 `scripts/evaluate_full_pipeline.py` 的 30 条混合评测集。",
            "",
            f"- 输出目录：`{out}`",
            f"- 样本总数：{len(records)}",
            f"- 人声样本：{sum(1 for r in records if r['source_dataset'] == 'sample_programs')}",
            f"- 日常 TTS：{sum(1 for r in records if r['source_dataset'] == 'daily_tts')}",
            f"- 工业 TTS：{sum(1 for r in records if r['source_dataset'] == 'industrial_tts')}",
            "",
            "运行示例：",
            "",
            "```bash",
            "PYTHONNOUSERSITE=1 python scripts/evaluate_full_pipeline.py \\",
            "  --config configs/four_stage_pipeline.yaml \\",
            "  --manifest voice_datasets/eval_mixed_30/manifest.jsonl \\",
            "  --backend sensevoice \\",
            "  --model outputs/models/funasr/sensevoice-industrial-finetune \\",
            "  --checkpoint model.pt.best \\",
            "  --device cuda:0 \\",
            "  --model-name sensevoice-eval-mixed-30 \\",
            "  --evaluation-mode full_pipeline \\",
            "  --output-dir outputs/evaluations/sensevoice-eval-mixed-30",
            "```",
            "",
        ]
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-root", type=Path, default=DEFAULT_SAMPLE_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--count-per-group", type=int, default=10)
    parser.add_argument("--seed", type=int, default=20260705)
    parser.add_argument("--skip-tts", action="store_true", help="Write TTS labels without calling MiniMax.")
    parser.add_argument("--delay", type=float, default=0.8)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    records = build_dataset(
        sample_root=args.sample_root,
        output_dir=args.output_dir,
        count_per_group=args.count_per_group,
        seed=args.seed,
        skip_tts=args.skip_tts,
        delay=args.delay,
    )
    summary = {
        "total": len(records),
        "ready_audio": sum(1 for record in records if Path(record["audio"]).exists()),
        "pending_audio": sum(1 for record in records if record["audio_status"] == "pending_audio"),
        "manifest": str(args.output_dir / "manifest.jsonl"),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
