from __future__ import annotations

import unittest

import numpy as np
from PIL import Image

from aigid_robustness.source_preprocess import (
    apply_source_preprocess,
    source_preprocess_id,
    validate_source_preprocess,
)


class SourcePreprocessTests(unittest.TestCase):
    def test_center_square_resize_is_deterministic_and_symmetric(self) -> None:
        array = np.zeros((4, 8, 3), dtype=np.uint8)
        array[:, :2] = 255
        image = Image.fromarray(array, mode="RGB")
        config = {"name": "center_square_resize", "size": 2, "interpolation": "bicubic"}

        first = apply_source_preprocess(image, config)
        second = apply_source_preprocess(image, config)

        self.assertEqual(first.size, (2, 2))
        self.assertTrue(np.array_equal(np.asarray(first), np.asarray(second)))
        self.assertLess(int(np.asarray(first).max()), 255)

    def test_none_keeps_dimensions_and_returns_rgb_copy(self) -> None:
        image = Image.new("L", (7, 5), color=42)
        result = apply_source_preprocess(image, None)
        self.assertEqual(result.mode, "RGB")
        self.assertEqual(result.size, (7, 5))
        self.assertIsNot(result, image)
        self.assertEqual(source_preprocess_id(None), "none")

    def test_validation_rejects_ambiguous_configuration(self) -> None:
        with self.assertRaisesRegex(ValueError, "positive integer"):
            validate_source_preprocess(
                {"name": "center_square_resize", "size": 0, "interpolation": "bicubic"}
            )
        with self.assertRaisesRegex(ValueError, "unexpected"):
            validate_source_preprocess(
                {
                    "name": "center_square_resize",
                    "size": 256,
                    "interpolation": "bicubic",
                    "crop": "random",
                }
            )

    def test_identifier_is_stable(self) -> None:
        config = {"name": "center_square_resize", "size": 512, "interpolation": "bicubic"}
        self.assertEqual(source_preprocess_id(config), "center_square_resize_512_bicubic")


if __name__ == "__main__":
    unittest.main()
