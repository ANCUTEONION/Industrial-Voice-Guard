"""Text cleaning and manifest item validation."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from dataclasses import replace
from pathlib import Path
from typing import Iterable

from industrial_asr.audio.convert import probe_audio_seconds
from industrial_asr.data.dataset_builders import DatasetItem


_SPACE_RE = re.compile(r"\s+")

# 模块加载时检查 ffprobe 可用性
_FFPROBE_AVAILABLE = shutil.which("ffprobe") is not None


def clean_text(text: str) -> str:
    return _SPACE_RE.sub(" ", text.strip())


def filter_items(
    items: Iterable[DatasetItem],
    require_audio_exists: bool,
    probe_audio: bool,
    min_audio_seconds: float,
    max_audio_seconds: float,
    min_text_chars: int,
    max_text_chars: int,
    reject_report: str | Path,
) -> list[DatasetItem]:
    # 首次调用时检查 ffprobe
    if probe_audio and not _FFPROBE_AVAILABLE:
        print("[WARN] ffprobe 未找到，无法探测音频时长。"
              " 请安装 ffmpeg 或设置 probe_audio=false。"
              " 本次将对所有音频跳过探测，仍保留在 manifest 中。")

    kept: list[DatasetItem] = []
    rejected: list[dict[str, str]] = []

    for item in items:
        cleaned_text = clean_text(item.text)
        reason = ""
        if len(cleaned_text) < min_text_chars:
            reason = "empty_or_too_short_text"
        elif len(cleaned_text) > max_text_chars:
            reason = "too_long_text"
        elif require_audio_exists and not Path(item.audio).exists():
            reason = "missing_audio"
        elif probe_audio and _FFPROBE_AVAILABLE:
            try:
                duration = probe_audio_seconds(item.audio)
            except (subprocess.CalledProcessError, FileNotFoundError, ValueError):
                reason = "unreadable_audio"
            else:
                if duration < min_audio_seconds:
                    reason = "audio_too_short"
                elif duration > max_audio_seconds:
                    reason = "audio_too_long"

        if reason:
            rejected.append(
                {
                    "audio": item.audio,
                    "text": item.text,
                    "speaker": item.speaker,
                    "source": item.source,
                    "reason": reason,
                }
            )
            continue

        kept.append(replace(item, text=cleaned_text))

    output = Path(reject_report)
    output.parent.mkdir(parents=True, exist_ok=True)
    # 追加模式写入，避免多次调用覆盖之前的拒绝记录
    with output.open("a", encoding="utf-8") as file:
        for row in rejected:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")

    return kept