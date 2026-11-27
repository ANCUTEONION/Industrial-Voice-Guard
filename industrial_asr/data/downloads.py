"""Download and extract public ASR datasets."""

from __future__ import annotations

import tarfile
import urllib.request
from pathlib import Path


def download_file(url: str, output_path: str | Path, skip_existing: bool = True) -> Path:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    if skip_existing and output.exists() and output.stat().st_size > 0:
        return output
    urllib.request.urlretrieve(url, output)
    return output


def safe_extract_tar(archive_path: str | Path, extract_dir: str | Path) -> None:
    archive = Path(archive_path)
    destination = Path(extract_dir)
    destination.mkdir(parents=True, exist_ok=True)
    destination_root = destination.resolve()

    with tarfile.open(archive, "r:*") as tar:
        for member in tar.getmembers():
            if member.issym() or member.islnk() or member.isdev():
                raise ValueError(f"unsafe tar member type: {member.name}")
            member_path = (destination / member.name).resolve()
            if destination_root not in [member_path, *member_path.parents]:
                raise ValueError(f"unsafe tar member: {member.name}")
        tar.extractall(destination)


def ensure_aishell1_downloaded(
    url: str,
    archive_path: str | Path,
    extract_dir: str | Path,
    marker_path: str | Path,
) -> Path:
    marker = Path(marker_path)
    if marker.exists():
        return marker
    archive = download_file(url, archive_path)
    safe_extract_tar(archive, extract_dir)
    if not marker.exists():
        raise FileNotFoundError(f"AISHELL-1 marker not found after extraction: {marker}")
    return marker
