from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class MHelpFeedbackRecord:
    audio_path: str
    asr_backend: str
    asr_text: str
    final_text: str
    mhelp_query: str
    mhelp_answer: str
    mhelp_matched_docs: list[str] = field(default_factory=list)
    detected_terms: list[str] = field(default_factory=list)
    candidate_aliases: dict[str, list[str]] = field(default_factory=dict)
    confidence: float = 0.0
    allowed_usage: list[str] = field(default_factory=list)
    review_status: str = "pending"


def append_feedback_record(path: str | Path, record: MHelpFeedbackRecord) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("a", encoding="utf-8") as file:
        file.write(json.dumps(asdict(record), ensure_ascii=False))
        file.write("\n")
