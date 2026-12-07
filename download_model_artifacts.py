from pathlib import Path

from src.model_artifacts import download_inference_bundle


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent
    archive_path = download_inference_bundle(project_root)
    print(f"Inference artifacts installed. Download cache: {archive_path}")
