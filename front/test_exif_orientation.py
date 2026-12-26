"""#1229: a phone JPEG stored turned (EXIF Orientation 6 or 8) is turned upright before the vision encoder reads it."""
import io
import unittest
from unittest.mock import patch

from front.server import DeepSeekVision, Vision, check_config_keys

try:
    from PIL import Image
except ImportError:                 # Pillow is optional: the image then goes through as it was
    Image = None


def jpeg(size, orientation=None) -> bytes:
    im = Image.new("RGB", size, (200, 30, 30))
    exif = Image.Exif()
    if orientation is not None:
        exif[0x0112] = orientation
    out = io.BytesIO()
    im.save(out, format="JPEG", exif=exif)
    return out.getvalue()


@unittest.skipIf(Image is None, "Pillow is not installed")
class ExifOrientation(unittest.TestCase):
    def test_a_turned_jpeg_comes_out_upright_as_a_png(self):
        for tag in (6, 8):
            out = Vision.normalize(jpeg((40, 20), tag))
            self.assertEqual(out[:8], b"\x89PNG\r\n\x1a\n")
            self.assertEqual(Image.open(io.BytesIO(out)).size, (20, 40))

    def test_a_jpeg_without_the_tag_or_with_tag_1_passes_through_unchanged(self):
        for tag in (None, 1):
            data = jpeg((40, 20), tag)
            self.assertIs(Vision.normalize(data), data)

    def test_png_passes_through(self):
        out = io.BytesIO()
        Image.new("RGB", (4, 4)).save(out, format="PNG")
        self.assertEqual(Vision.normalize(out.getvalue()), out.getvalue())

    def test_a_broken_jpeg_is_left_as_it_was_sent(self):
        data = b"\xff\xd8\xff" + b"not a jpeg"
        self.assertEqual(Vision.normalize(data), data)


@unittest.skipIf(Image is None, "Pillow is not installed")
class DeepSeekDecode(unittest.TestCase):
    def test_fp32_attention_can_be_selected_for_the_worker(self):
        cfg = {"exe": "worker", "mmproj": "projector", "model": "target", "gpu": True}
        self.assertNotIn("--flash-attn", DeepSeekVision.reader_args(cfg))
        configured = cfg | {"flash_attn": "off"}
        check_config_keys({"vision": configured}, "vision.json")
        self.assertEqual(DeepSeekVision.reader_args(configured)[-2:], ["--flash-attn", "off"])
        with self.assertRaisesRegex(ValueError, "vision.flash_attn"):
            DeepSeekVision.reader_args(cfg | {"flash_attn": "fp32"})

    def test_turned_phone_jpeg_passes_upright_rgb_pixels(self):
        im = Image.new("RGB", (40, 20), (240, 0, 0))
        im.paste((0, 0, 240), (20, 0, 40, 20))
        exif = Image.Exif()
        exif[0x0112] = 6
        out = io.BytesIO()
        im.save(out, format="JPEG", exif=exif)
        with Image.open(out) as source:
            expected = source.transpose(Image.Transpose.ROTATE_270).convert("RGB")
        with Image.open(io.BytesIO(DeepSeekVision.normalize(out.getvalue()))) as actual:
            self.assertEqual(actual.size, (20, 40))
            self.assertEqual(actual.tobytes(), expected.tobytes())
            self.assertIsNone(actual.getexif().get(0x0112))

    def test_png_and_webp_drop_alpha_like_the_reference_decoder(self):
        im = Image.new("RGBA", (3, 1))
        im.putdata([(240, 20, 40, 0), (7, 19, 97, 128), (5, 6, 7, 255)])
        for fmt in ("PNG", "WEBP"):
            with self.subTest(format=fmt):
                out = io.BytesIO()
                im.save(out, format=fmt, lossless=True, exact=True)
                with Image.open(out) as source:
                    expected = source.convert("RGB").tobytes()
                with Image.open(io.BytesIO(DeepSeekVision.normalize(out.getvalue()))) as actual:
                    self.assertEqual((actual.format, actual.mode), ("PNG", "RGB"))
                    self.assertEqual(actual.tobytes(), expected)

    def test_dimension_limit_precedes_pixel_decode(self):
        out = io.BytesIO()
        Image.new("RGB", (65537, 1)).save(out, format="PNG")
        with patch("PIL.ImageOps.exif_transpose", side_effect=AssertionError("would decode pixels")):
            with self.assertRaisesRegex(ValueError, "image dimensions exceed the decode limit"):
                DeepSeekVision.normalize(out.getvalue())


if __name__ == "__main__":
    unittest.main()
