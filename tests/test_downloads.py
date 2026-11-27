import tarfile
from pathlib import Path

import pytest

from industrial_asr.data.downloads import safe_extract_tar


def test_safe_extract_tar_rejects_path_traversal(tmp_path: Path):
    archive = tmp_path / "bad.tgz"
    payload = tmp_path / "payload.txt"
    payload.write_text("bad", encoding="utf-8")

    with tarfile.open(archive, "w:gz") as tar:
        tar.add(payload, arcname="../escape.txt")

    with pytest.raises(ValueError, match="unsafe tar member"):
        safe_extract_tar(archive, tmp_path / "out")


def test_safe_extract_tar_rejects_symlink_members(tmp_path: Path):
    archive = tmp_path / "bad-link.tgz"
    link = tarfile.TarInfo("inside-link")
    link.type = tarfile.SYMTYPE
    link.linkname = "/tmp/outside"

    with tarfile.open(archive, "w:gz") as tar:
        tar.addfile(link)

    with pytest.raises(ValueError, match="unsafe tar member type"):
        safe_extract_tar(archive, tmp_path / "out")


def test_safe_extract_tar_rejects_hardlink_members(tmp_path: Path):
    archive = tmp_path / "bad-hardlink.tgz"
    link = tarfile.TarInfo("inside-hardlink")
    link.type = tarfile.LNKTYPE
    link.linkname = "/tmp/outside"

    with tarfile.open(archive, "w:gz") as tar:
        tar.addfile(link)

    with pytest.raises(ValueError, match="unsafe tar member type"):
        safe_extract_tar(archive, tmp_path / "out")
