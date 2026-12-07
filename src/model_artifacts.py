"""Package and retrieve the production inference artifacts."""

import os
import zipfile
from pathlib import Path

from src.archive_utils import safe_extract_zip


MODEL_DATASET_HANDLE = "bnhanhongth/group3-food-models"
MODEL_ARCHIVE_NAME = "inference-artifacts.zip"
MODEL_ARTIFACTS = (
    Path("models") / "SoftVoting.joblib",
    Path("models") / "feature_pipeline.joblib",
    Path("models") / "mobilenet_v2_features.pt",
    Path("models") / "feature_config.json",
    Path("data") / "splits" / "label_map.json",
)


def create_inference_bundle(project_root: Path, archive_path: Path) -> Path:
    project_root = Path(project_root)
    archive_path = Path(archive_path)
    missing = [
        str(relative_path)
        for relative_path in MODEL_ARTIFACTS
        if not (project_root / relative_path).is_file()
    ]
    if missing:
        raise FileNotFoundError(
            "Cannot package inference artifacts; missing: " + ", ".join(missing)
        )

    archive_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_STORED) as archive:
        for relative_path in MODEL_ARTIFACTS:
            archive.write(
                project_root / relative_path,
                relative_path.as_posix(),
            )
    return archive_path


def install_inference_bundle(archive_path: Path, project_root: Path) -> None:
    project_root = Path(project_root)
    with zipfile.ZipFile(archive_path) as archive:
        members = set(archive.namelist())
    missing = [
        relative_path.as_posix()
        for relative_path in MODEL_ARTIFACTS
        if relative_path.as_posix() not in members
    ]
    if missing:
        raise ValueError(
            "Inference bundle is incomplete; missing: " + ", ".join(missing)
        )

    safe_extract_zip(Path(archive_path), project_root)


def download_inference_bundle(project_root: Path) -> Path:
    import kagglehub

    dataset_handle = os.environ.get(
        "KAGGLE_MODEL_DATASET", MODEL_DATASET_HANDLE
    )
    download_root = Path(
        os.environ.get(
            "FOOD_DATA_CACHE",
            Path.home() / ".cache" / "nhan_dien_mon_an",
        )
    ) / "model-downloads"
    download_root.mkdir(parents=True, exist_ok=True)

    archive_path = Path(
        kagglehub.dataset_download(
            dataset_handle,
            path=MODEL_ARCHIVE_NAME,
            output_dir=str(download_root),
        )
    )
    if not archive_path.is_file():
        raise FileNotFoundError(
            f"Kaggle did not download the model bundle: {archive_path}"
        )

    install_inference_bundle(archive_path, project_root)
    return archive_path
