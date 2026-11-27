import json

from industrial_asr.feedback.mhelp_log import MHelpFeedbackRecord, append_feedback_record
from scripts.mhelp_feedback_mine_candidates import mine_candidate_aliases


def test_append_feedback_record_preserves_asr_and_mhelp_texts(tmp_path):
    path = tmp_path / "mhelp_feedback.jsonl"
    record = MHelpFeedbackRecord(
        audio_path="audio.wav",
        asr_backend="sensevoice-small",
        asr_text="功料学底板",
        final_text="供料靴底板",
        mhelp_query="供料靴底板如何调整",
        mhelp_answer="按维护手册调整。",
        mhelp_matched_docs=["brhelp:tablet"],
        detected_terms=["供料靴底板"],
        candidate_aliases={"供料靴底板": ["功料学底板"]},
        confidence=0.82,
        allowed_usage=["rules", "llm"],
        review_status="pending",
    )

    append_feedback_record(path, record)

    row = json.loads(path.read_text(encoding="utf-8").strip())
    assert row["asr_text"] == "功料学底板"
    assert row["mhelp_query"] == "供料靴底板如何调整"
    assert row["allowed_usage"] == ["rules", "llm"]
    assert row["review_status"] == "pending"


def test_mine_candidate_aliases_extracts_asr_to_final_pairs():
    rows = [
        {
            "asr_text": "功料学底板",
            "final_text": "供料靴底板",
            "detected_terms": ["供料靴底板"],
            "confidence": 0.9,
            "review_status": "pending",
        },
        {
            "asr_text": "低置信错误",
            "final_text": "供料靴底板",
            "detected_terms": ["供料靴底板"],
            "confidence": 0.2,
            "review_status": "pending",
        },
    ]

    candidates = mine_candidate_aliases(rows, min_confidence=0.8)

    assert candidates == {"供料靴底板": ["功料学底板"]}
