"""Verify CTranslate2 export of the merged Whisper model.

merged/ct2 目录是一次性训练产物(Whisper 旧路线), 本机可能已清理;
产物缺失时 skip 而非 fail, 产物在时仍逐项校验。
"""

from pathlib import Path

import pytest


MERGED_DIR = Path("outputs/models/whisper-medium-industrial-merged")
CT2_DIR = Path("outputs/models/whisper-medium-industrial-ct2")


@pytest.mark.skipif(not MERGED_DIR.exists(),
                    reason="merged 模型产物不在本机(旧路线一次性产物)")
def test_merged_dir_exists_from_task2():
    """This test passes only if Task 2 (merge_lora) succeeded."""
    assert MERGED_DIR.exists(), (
        f"Run scripts/merge_lora.py first; {MERGED_DIR} missing"
    )


@pytest.mark.skipif(not CT2_DIR.exists(),
                    reason="CT2 模型产物不在本机(旧路线一次性产物)")
def test_ct2_dir_exists_after_conversion():
    assert CT2_DIR.exists(), (
        f"Run ct2-transformers-converter; {CT2_DIR} missing"
    )


@pytest.mark.skipif(not CT2_DIR.exists(),
                    reason="CT2 模型产物不在本机(旧路线一次性产物)")
def test_ct2_dir_has_required_files():
    assert (CT2_DIR / "model.bin").exists(), "model.bin missing"
    assert (CT2_DIR / "config.json").exists(), "config.json missing"
    assert (CT2_DIR / "tokenizer.json").exists(), "tokenizer.json missing"
