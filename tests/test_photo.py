import unittest
from io import BytesIO

from PIL import Image

from scripts.photo import InvalidPhoto, prepare_photo


class PhotoTests(unittest.TestCase):
    def test_uploaded_image_is_resized_and_composited_on_white(self):
        with BytesIO() as buffer:
            Image.new("RGBA", (1600, 800), (0, 0, 0, 0)).save(buffer, format="PNG")
            prepared = prepare_photo(buffer.getvalue())
        with Image.open(BytesIO(prepared)) as photo:
            self.assertEqual((photo.size, photo.format), ((1280, 640), "JPEG"))
            self.assertEqual(photo.getpixel((0, 0)), (255, 255, 255))

    def test_renamed_non_image_is_rejected(self):
        with self.assertRaises(InvalidPhoto):
            prepare_photo(b"%PDF-this-is-not-an-image")

    def test_jpeg_without_animation_metadata_is_accepted(self):
        with BytesIO() as buffer:
            Image.new("RGB", (32, 32), "gray").save(buffer, format="JPEG")
            normalized = prepare_photo(buffer.getvalue())
        with Image.open(BytesIO(normalized)) as photo:
            self.assertEqual(photo.format, "JPEG")
