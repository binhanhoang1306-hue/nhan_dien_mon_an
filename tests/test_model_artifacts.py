import tempfile
import unittest
import zipfile
from pathlib import Path

from src.model_artifacts import (
    MODEL_ARTIFACTS,
    create_inference_bundle,
    install_inference_bundle,
)


class ModelArtifactTests(unittest.TestCase):
    def test_bundle_contains_only_required_inference_files(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            for relative_path in MODEL_ARTIFACTS:
                artifact = root / relative_path
                artifact.parent.mkdir(parents=True, exist_ok=True)
                artifact.write_bytes(relative_path.name.encode("utf-8"))
            bundle = root / "cache" / "inference-artifacts.zip"

            create_inference_bundle(root, bundle)

            with zipfile.ZipFile(bundle) as archive:
                self.assertEqual(
                    set(archive.namelist()),
                    {path.as_posix() for path in MODEL_ARTIFACTS},
                )

    def test_install_bundle_restores_artifacts_to_project_paths(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            source = root / "source"
            destination = root / "destination"
            for relative_path in MODEL_ARTIFACTS:
                artifact = source / relative_path
                artifact.parent.mkdir(parents=True, exist_ok=True)
                artifact.write_bytes(relative_path.name.encode("utf-8"))
            bundle = root / "inference-artifacts.zip"
            create_inference_bundle(source, bundle)

            install_inference_bundle(bundle, destination)

            for relative_path in MODEL_ARTIFACTS:
                self.assertEqual(
                    (destination / relative_path).read_bytes(),
                    relative_path.name.encode("utf-8"),
                )

    def test_install_rejects_incomplete_bundle(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            bundle = root / "incomplete.zip"
            with zipfile.ZipFile(bundle, "w") as archive:
                archive.writestr("models/SoftVoting.joblib", b"partial")

            with self.assertRaises(ValueError):
                install_inference_bundle(bundle, root / "destination")


if __name__ == "__main__":
    unittest.main()
