"""Safe handling of archive files."""

import zipfile
from pathlib import Path


def safe_extract_zip(archive_path: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    resolved_destination = destination.resolve()
    with zipfile.ZipFile(archive_path) as archive:
        for member in archive.infolist():
            target = (resolved_destination / member.filename).resolve()
            if target != resolved_destination and resolved_destination not in target.parents:
                raise ValueError(
                    f"Unsafe path in archive: {member.filename}"
                )
        archive.extractall(resolved_destination)
