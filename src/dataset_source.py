"""Resolve the production training dataset from Kaggle or an explicit local path."""

import os
import shutil
import tempfile
import zipfile
from pathlib import Path


KAGGLE_DATASET_HANDLE = "bnhanhongth/group3-food-images"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}


def _is_image_root(path: Path) -> bool:
    if not path.is_dir():
        return False

    class_dirs = [child for child in path.iterdir() if child.is_dir()]
    image_class_count = sum(
        any(
            image.is_file() and image.suffix.lower() in IMAGE_SUFFIXES
            for image in class_dir.iterdir()
        )
        for class_dir in class_dirs
    )
    return image_class_count >= 2


def _find_image_root(root: Path) -> Path:
    candidates = [root]
    if root.is_dir():
        candidates.extend(child for child in root.iterdir() if child.is_dir())
        candidates.extend(
            path for path in root.rglob("Images") if path.is_dir()
        )

    seen = set()
    for candidate in candidates:
        resolved = candidate.resolve()
        if resolved not in seen and _is_image_root(resolved):
            return resolved
        seen.add(resolved)
    raise FileNotFoundError(
        f"No class-folder image dataset found under: {root}"
    )


def _safe_extract_zip(archive_path: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    resolved_destination = destination.resolve()
    with zipfile.ZipFile(archive_path) as archive:
        for member in archive.infolist():
            target = (resolved_destination / member.filename).resolve()
            if target != resolved_destination and resolved_destination not in target.parents:
                raise ValueError(
                    f"Unsafe path in dataset archive: {member.filename}"
                )
        archive.extractall(resolved_destination)


def resolve_training_data_dir() -> Path:
    """Return the directory whose immediate children are food-class folders."""
    local_path = os.environ.get("FOOD_DATASET_DIR")
    if local_path:
        return _find_image_root(Path(local_path).expanduser())

    try:
        import kagglehub
    except ImportError as error:
        raise RuntimeError(
            "Kaggle download support is missing. Install the project requirements."
        ) from error

    downloaded_path = Path(kagglehub.dataset_download(KAGGLE_DATASET_HANDLE))
    try:
        return _find_image_root(downloaded_path)
    except FileNotFoundError:
        pass

    archives = sorted(downloaded_path.rglob("*.zip"))
    if len(archives) != 1:
        raise FileNotFoundError(
            "Expected one ZIP file containing class folders in the Kaggle dataset; "
            f"found {len(archives)} under {downloaded_path}."
        )

    cache_base = Path(
        os.environ.get(
            "FOOD_DATA_CACHE",
            Path.home() / ".cache" / "nhan_dien_mon_an",
        )
    )
    cache_parent = cache_base / KAGGLE_DATASET_HANDLE.replace("/", "_")
    cache_parent.mkdir(parents=True, exist_ok=True)
    extracted_path = cache_parent / downloaded_path.name
    if extracted_path.exists():
        return _find_image_root(extracted_path)

    temporary_path = Path(
        tempfile.mkdtemp(prefix="dataset-", dir=cache_parent)
    )
    try:
        _safe_extract_zip(archives[0], temporary_path)
        _find_image_root(temporary_path)
        temporary_path.replace(extracted_path)
    finally:
        if temporary_path.exists():
            shutil.rmtree(temporary_path)

    return _find_image_root(extracted_path)
