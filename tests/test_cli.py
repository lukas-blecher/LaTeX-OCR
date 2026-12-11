import unittest

from PIL import Image, ImageDraw

from pix2tex.cli import minmax_size


class MinMaxSizeTest(unittest.TestCase):
    def test_resize_keeps_thin_images_at_least_one_pixel_wide_or_high(self):
        for size, expected in [((32768, 32), (672, 1)), ((32, 8192), (1, 192))]:
            with self.subTest(size=size):
                image = Image.new('L', size, 255)
                ImageDraw.Draw(image).line((0, 0, size[0] - 1, size[1] - 1), fill=0)

                resized = minmax_size(image, max_dimensions=(672, 192))

                self.assertEqual(resized.size, expected)
