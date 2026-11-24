import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from train_production_model import collect_training_items
from train_production_model import audit_training_images, extract_dataset_features


class ProductionTrainingDataTests(unittest.TestCase):
    def test_collection_removes_duplicates_and_conflicting_labels(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            class_a = root / "class_a"
            class_b = root / "class_b"
            class_a.mkdir()
            class_b.mkdir()

            (class_a / "duplicate_1.jpg").write_bytes(b"same image")
            (class_a / "duplicate_2.jpg").write_bytes(b"same image")
            (class_a / "conflict.jpg").write_bytes(b"conflicting image")
            (class_a / "unique_a.jpg").write_bytes(b"unique A")
            (class_b / "conflict.jpg").write_bytes(b"conflicting image")
            (class_b / "unique_b.jpg").write_bytes(b"unique B")

            classes, class_to_idx, items = collect_training_items(root)

        self.assertEqual(classes, ["class_a", "class_b"])
        self.assertEqual(len(items), 3)
        self.assertEqual(
            {Path(path).name for path, _ in items},
            {"duplicate_1.jpg", "unique_a.jpg", "unique_b.jpg"},
        )
        self.assertEqual({label for _, label in items}, set(class_to_idx.values()))

    def test_feature_extraction_augments_only_when_requested(self):
        class StubFeatureExtractor:
            def extract_batch(self, images):
                return images.mean(axis=(1, 2))

        with tempfile.TemporaryDirectory() as temp_dir:
            image_path = Path(temp_dir) / "sample.png"
            pixels = np.zeros((224, 224, 3), dtype=np.uint8)
            pixels[40:180, 60:160] = (220, 100, 40)
            Image.fromarray(pixels).save(image_path)

            _, validation_labels = extract_dataset_features(
                [(str(image_path), 0)],
                StubFeatureExtractor(),
                augment=False,
            )
            train_groups, train_labels = extract_dataset_features(
                [(str(image_path), 0)],
                StubFeatureExtractor(),
                augment=True,
                random_state=42,
            )

        self.assertEqual(validation_labels.tolist(), [0])
        self.assertEqual(train_labels.tolist(), [0, 0])
        self.assertEqual(train_groups["mobilenet"].shape[0], 2)

    def test_quality_audit_writes_reviewable_flags(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            image_path = root / "small.png"
            corrupt_path = root / "corrupt.png"
            Image.new("RGB", (20, 20), color=(0, 0, 0)).save(image_path)
            corrupt_path.write_bytes(b"not an image")
            report_path = root / "reports" / "audit.csv"

            records = audit_training_images(
                [(str(image_path), 3), (str(corrupt_path), 3)],
                report_path,
            )

            self.assertTrue(report_path.is_file())
            self.assertIn("too_small", records[0]["flags"])
            self.assertIn("possibly_too_dark", records[0]["flags"])
            self.assertIn("unreadable", records[1]["flags"])


if __name__ == "__main__":
    unittest.main()
