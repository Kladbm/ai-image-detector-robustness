from __future__ import annotations

import unittest

import numpy as np

from aigid_robustness.bootstrap_auc import (
    binary_auc,
    bootstrap_auc_replicates,
    macro_auc_bootstrap,
    percentile_interval,
)


class BootstrapAucTests(unittest.TestCase):
    def test_binary_auc_handles_perfect_reverse_and_ties(self) -> None:
        self.assertEqual(binary_auc(np.array([0.0, 0.1]), np.array([0.9, 1.0])), 1.0)
        self.assertEqual(binary_auc(np.array([0.9, 1.0]), np.array([0.0, 0.1])), 0.0)
        self.assertEqual(binary_auc(np.array([0.5]), np.array([0.5])), 0.5)

    def test_bootstrap_replicates_match_direct_auc(self) -> None:
        real = np.array([0.0, 0.2, 0.4])
        synthetic = np.array([0.6, 0.8, 1.0])
        indices = np.array([[0, 1, 2], [2, 2, 2]], dtype=np.int16)
        result = bootstrap_auc_replicates(real, synthetic, indices, indices, chunk_size=1)
        self.assertTrue(np.array_equal(result, np.array([1.0, 1.0])))

    def test_macro_uses_unweighted_generator_mean(self) -> None:
        real = np.array([0.0, 0.1])
        by_generator = {
            "a": np.array([0.9, 1.0]),
            "b": np.array([-1.0, -0.9]),
        }
        indices = np.array([[0, 1], [1, 0]], dtype=np.int16)
        points, replicates, point_macro, replicate_macro = macro_auc_bootstrap(
            real,
            by_generator,
            indices,
            {"a": indices, "b": indices},
            chunk_size=1,
        )
        self.assertEqual(points, {"a": 1.0, "b": 0.0})
        self.assertEqual(set(replicates), {"a", "b"})
        self.assertEqual(point_macro, 0.5)
        self.assertTrue(np.array_equal(replicate_macro, np.array([0.5, 0.5])))

    def test_percentile_interval_is_deterministic(self) -> None:
        low, high = percentile_interval(np.arange(100, dtype=np.float64), confidence=0.90)
        self.assertAlmostEqual(low, 4.95)
        self.assertAlmostEqual(high, 94.05)


if __name__ == "__main__":
    unittest.main()
