import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from src.predict import DishPredictor


class PredictionInputValidationTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        root = Path(self.temp_dir.name)
        self.predictor = DishPredictor(
            models_dir=root / "models",
            splits_dir=root / "splits",
            dishes_info_path=root / "dishes_info.json",
        )

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_validate_accepts_supported_image(self):
        image_bytes = io.BytesIO()
        Image.new("RGB", (20, 20)).save(image_bytes, format="PNG")

        valid, message = self.predictor.validate_image(image_bytes.getvalue())

        self.assertTrue(valid)
        self.assertEqual(message, "OK")

    def test_validate_rejects_corrupt_image(self):
        valid, message = self.predictor.validate_image(b"not an image")

        self.assertFalse(valid)
        self.assertEqual(message, "Tệp không phải hình ảnh hợp lệ.")

    def test_validate_rejects_unsupported_format(self):
        image_bytes = io.BytesIO()
        Image.new("RGB", (20, 20)).save(image_bytes, format="BMP")

        valid, message = self.predictor.validate_image(image_bytes.getvalue())

        self.assertFalse(valid)
        self.assertEqual(message, "Vui lòng tải lên ảnh JPG, PNG hoặc WebP.")

    def test_validate_rejects_images_over_pixel_limit(self):
        with patch("src.predict.Image.open") as image_open:
            image = image_open.return_value.__enter__.return_value
            image.format = "PNG"
            image.width = 10_000
            image.height = 10_000

            valid, message = self.predictor.validate_image(b"image bytes")

        self.assertFalse(valid)
        self.assertEqual(message, "Ảnh có kích thước quá lớn để xử lý.")
        image.verify.assert_not_called()

    def test_read_image_rejects_images_over_pixel_limit(self):
        with patch("src.predict.Image.open") as image_open:
            image = image_open.return_value
            image.width = 10_000
            image.height = 10_000

            result = self.predictor._read_pil_image(b"image bytes")

        self.assertIsNone(result)


if __name__ == "__main__":
    unittest.main()
