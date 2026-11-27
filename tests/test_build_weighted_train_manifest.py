import json
from pathlib import Path

import pytest

from scripts.build_weighted_train_manifest import (
    build_weighted_rows,
    read_jsonl,
    write_jsonl,
)


def test_build_weighted_rows_repeats_sources_to_target_counts_without_mutating_inputs():
    industrial_rows = [
        {"audio": "industrial-1.wav", "text": "设备报警"},
        {"audio": "industrial-2.wav", "text": "压力异常"},
    ]
    kespeech_rows = [
        {"audio": "kespeech-1.wav", "text": "方言样本"},
    ]
    aishell_rows = [
        {"audio": "aishell-1.wav", "text": "普通话样本"},
    ]
    candidate_rows = [
        {"audio": "candidate-1.wav", "text": "生产线温度"},
    ]
    source_rows = {
        "industrial": industrial_rows,
        "kespeech": kespeech_rows,
        "aishell": aishell_rows,
        "kespeech_candidate": candidate_rows,
    }
    target_counts = {
        "industrial": 5,
        "kespeech": 3,
        "aishell": 2,
        "kespeech_candidate": 4,
    }

    rows = build_weighted_rows(source_rows, target_counts, seed=2026)

    assert len(rows) == sum(target_counts.values())
    counts_by_source = {
        source_name: sum(
            1 for row in rows
            if row["sample_weight_source"] == source_name
        )
        for source_name in target_counts
    }
    assert counts_by_source == target_counts
    assert {row["sample_weight_source"] for row in rows} == set(target_counts)
    assert all("sample_weight_source" in row for row in rows)
    assert all("sample_weight_source" not in row for group in source_rows.values() for row in group)
    assert sum(1 for row in rows if row["audio"] == "industrial-1.wav") > 1
    assert sum(1 for row in rows if row["audio"] == "kespeech-1.wav") == 3


def test_build_weighted_rows_rejects_empty_source_with_positive_target():
    with pytest.raises(ValueError, match="empty source"):
        build_weighted_rows(
            {"industrial": []},
            {"industrial": 1},
            seed=2026,
        )


def test_build_weighted_rows_rejects_negative_target_count():
    with pytest.raises(ValueError, match="negative target_count"):
        build_weighted_rows(
            {"industrial": [{"audio": "industrial.wav", "text": "设备"}]},
            {"industrial": -1},
            seed=2026,
        )


def test_build_weighted_rows_is_deterministic_for_same_seed():
    source_rows = {
        "industrial": [
            {"audio": "industrial-1.wav", "text": "设备报警"},
            {"audio": "industrial-2.wav", "text": "压力异常"},
        ],
        "kespeech": [
            {"audio": "kespeech-1.wav", "text": "方言样本"},
            {"audio": "kespeech-2.wav", "text": "口音样本"},
        ],
    }
    target_counts = {"industrial": 5, "kespeech": 4}

    first = build_weighted_rows(source_rows, target_counts, seed=2026)
    second = build_weighted_rows(source_rows, target_counts, seed=2026)

    assert first == second


def test_jsonl_helpers_skip_blank_lines_and_write_utf8_jsonl(tmp_path: Path):
    input_path = tmp_path / "input.jsonl"
    input_path.write_text(
        '{"audio": "a.wav", "text": "设备"}\n\n{"audio": "b.wav", "text": "报警"}\n',
        encoding="utf-8",
    )

    rows = read_jsonl(input_path)

    assert rows == [
        {"audio": "a.wav", "text": "设备"},
        {"audio": "b.wav", "text": "报警"},
    ]

    output_path = tmp_path / "nested" / "weighted.jsonl"
    write_jsonl(output_path, rows)

    written = output_path.read_text(encoding="utf-8").splitlines()
    assert [json.loads(line) for line in written] == rows
    assert "设备" in written[0]
