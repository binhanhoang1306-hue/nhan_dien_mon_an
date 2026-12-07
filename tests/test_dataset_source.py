import os
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from src.dataset_source import (
    _find_image_root,
    resolve_training_data_dir,
)
from src.archive_utils import safe_extract_zip


class DatasetSourceTests(unittest.TestCase):
    def test_find_image_root_accepts_class_folders(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir) / "Images"
            for class_name in ("dish_a", "dish_b"):
                class_dir = root / class_name
                class_dir.mkdir(parents=True)
                (class_dir / "sample.jpg").write_bytes(b"image")

            self.assertEqual(_find_image_root(root), root.resolve())

    def test_safe_extract_zip_preserves_class_folder_layout(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            archive_path = root / "food.zip"
            with zipfile.ZipFile(archive_path, "w") as archive:
                archive.writestr("dish_a/one.jpg", b"one")
                archive.writestr("dish_b/two.jpg", b"two")

            extraction_path = root / "extracted"
            safe_extract_zip(archive_path, extraction_path)

            self.assertEqual(
                _find_image_root(extraction_path),
                extraction_path.resolve(),
            )

    def test_safe_extract_zip_rejects_paths_outside_cache(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            archive_path = root / "unsafe.zip"
            with zipfile.ZipFile(archive_path, "w") as archive:
                archive.writestr("../outside.jpg", b"unsafe")

            with self.assertRaises(ValueError):
                safe_extract_zip(archive_path, root / "extracted")

    def test_resolve_training_data_dir_downloads_and_unpacks_kaggle_zip(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            download_dir = root / "download"
            download_dir.mkdir()
            archive_path = download_dir / "northern-food-images.zip"
            with zipfile.ZipFile(archive_path, "w") as archive:
                archive.writestr("dish_a/one.jpg", b"one")
                archive.writestr("dish_b/two.jpg", b"two")

            fake_kagglehub = SimpleNamespace(
                dataset_download=Mock(return_value=str(download_dir))
            )
            environment = {
                "FOOD_DATASET_DIR": "",
                "FOOD_DATA_CACHE": str(root / "cache"),
            }
            with patch.dict(sys.modules, {"kagglehub": fake_kagglehub}):
                with patch.dict(os.environ, environment):
                    image_root = resolve_training_data_dir()

            fake_kagglehub.dataset_download.assert_called_once_with(
                "bnhanhongth/group3-food-images"
            )
            self.assertEqual(
                image_root,
                (root / "cache" / "bnhanhongth_group3-food-images" / "download")
                .resolve(),
            )
            self.assertEqual(
                sorted(path.name for path in image_root.iterdir()),
                ["dish_a", "dish_b"],
            )


if __name__ == "__main__":
    unittest.main()
