import os
from pathlib import Path

from src.model_artifacts import MODEL_ARCHIVE_NAME, create_inference_bundle


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent
    cache_root = Path(
        os.environ.get(
            "FOOD_DATA_CACHE",
            Path.home() / ".cache" / "nhan_dien_mon_an",
        )
    )
    archive_path = create_inference_bundle(
        project_root,
        cache_root / MODEL_ARCHIVE_NAME,
    )
    print(f"Inference bundle created: {archive_path}")
