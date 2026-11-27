from pathlib import Path

import pytest

from industrial_asr.data.dataset_builders import DatasetItem
from scripts.build_dataset_manifests import (
    REPO_ROOT,
    _assert_disjoint_splits,
    _exclude_audio,
    _rebalance_quotas_by_availability,
    _resolve_path,
    _validate_quota_sum,
)


def test_exclude_audio_removes_evaluation_items_from_training_candidates():
    train_candidates = [
        DatasetItem("a.wav", "一", "s1", "accent", "accent_clean", "kespeech"),
        DatasetItem("b.wav", "二", "s2", "accent", "accent_clean", "kespeech"),
        DatasetItem("c.wav", "三", "s3", "accent", "accent_clean", "kespeech"),
    ]

    kept = _exclude_audio(train_candidates, {"b.wav", "c.wav"})

    assert [item.audio for item in kept] == ["a.wav"]


def test_assert_disjoint_splits_rejects_audio_overlap():
    item = DatasetItem("same.wav", "一", "s1", "accent", "accent_clean", "kespeech")

    with pytest.raises(ValueError, match="manifest split overlap"):
        _assert_disjoint_splits([item], [item], [])


def test_rebalance_quotas_by_availability_caps_short_labels_and_keeps_target():
    items = [
        DatasetItem(f"a{i}.wav", "一", "s", "accent", "clean", "kespeech", accent_label="A")
        for i in range(2)
    ] + [
        DatasetItem(f"b{i}.wav", "二", "s", "accent", "clean", "kespeech", accent_label="B")
        for i in range(5)
    ]

    quotas = _rebalance_quotas_by_availability(
        items,
        label_attr="accent_label",
        quotas={"A": 4, "B": 3},
        target_count=7,
    )

    assert quotas == {"A": 2, "B": 5}


def test_rebalance_quotas_by_availability_rejects_unreachable_target():
    items = [
        DatasetItem("a.wav", "一", "s", "accent", "clean", "kespeech", accent_label="A")
    ]

    with pytest.raises(ValueError, match="short by"):
        _rebalance_quotas_by_availability(
            items,
            label_attr="accent_label",
            quotas={"A": 1, "B": 1},
            target_count=2,
        )


def test_resolve_path_uses_repo_root_for_relative_paths():
    assert _resolve_path("voice_datasets").is_absolute()
    assert _resolve_path("voice_datasets") == REPO_ROOT / "voice_datasets"


def test_resolve_path_preserves_absolute_paths(tmp_path: Path):
    assert _resolve_path(tmp_path) == tmp_path


def test_validate_quota_sum_raises_value_error_instead_of_assert():
    with pytest.raises(ValueError, match="Phase1 quotas sum"):
        _validate_quota_sum("Phase1", {"A": 1}, target_count=2)
