import unittest

from PIL import Image

from measure import compare


class FrameMetrics(unittest.TestCase):
    def setUp(self):
        self.frame = Image.new("RGB", (10, 10))
        self.frame.putpixel((9, 9), (255, 224, 32))

    def test_full_match(self):
        report = compare(self.frame, self.frame.copy())
        self.assertTrue(report["passes_99_exact"])
        self.assertEqual(report["exact_pixels"], 100)
        self.assertEqual(report["mae"], 0)

    def test_inclusive_cutoff_and_channel_tolerances(self):
        other = self.frame.copy()
        other.putpixel((0, 0), (0, 0, 3))
        report = compare(self.frame, other)
        self.assertEqual(report["exact_percent"], 99)
        self.assertTrue(report["passes_99_exact"])
        self.assertEqual(report["within_3_percent"], 100)
        other.putpixel((9, 9), (0, 224, 32))
        report = compare(self.frame, other)
        self.assertEqual(report["exact_percent"], 98)
        self.assertFalse(report["passes_99_exact"])
        self.assertEqual(report["within_3_percent"], 99)
        self.assertAlmostEqual(report["mae"], 258 / 300)

    def test_unusable_pairs(self):
        with self.assertRaisesRegex(ValueError, "Resolution"):
            compare(self.frame, Image.new("RGB", (9, 10)))
        for color in ("black", "red", "white"):
            blank = Image.new("RGB", self.frame.size, color)
            for frames in ((blank, self.frame), (self.frame, blank), (blank, blank)):
                with self.assertRaisesRegex(ValueError, "blank"):
                    compare(*frames)


if __name__ == "__main__":
    unittest.main()
