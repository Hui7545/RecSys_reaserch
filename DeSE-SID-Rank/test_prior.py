"""Small exact checks for the structural entropy tree's transition prior."""

import unittest

import numpy as np

from prior import build_prior


class TreePriorTests(unittest.TestCase):
    def setUp(self):
        self.history = [np.array([0, 1, 2])]
        # Token 0 is intentionally shared between the two parents at depth two.
        self.codes = np.array([
            [0, 0, 0, 0, 0], [0, 0, 0, 0, 1],
            [1, 0, 1, 1, 0], [1, 0, 1, 1, 1],
        ])

    def build(self, depth):
        return build_prior(self.history, self.codes, depth=depth, smoothing=2,
                           recency=0.5, max_lag=2, decay=0.5, reverse_weight=0)

    def test_flat_and_tree_shrinkage(self):
        # Training contains 0 -> 1 with count 1 and 0 -> 2 with count 1/2.
        # The add-half catalog marginal is (3, 3, 3, 1) / 10.
        # The smoothed depth-one mass of parents is (44, 26) / 70.
        expected = {
            0: np.array([6, 16, 11, 2]) / 35,
            1: np.array([44, 114, 74, 13]) / 245,
            2: np.array([316, 806, 506, 87]) / 1715,
        }
        for depth, probability in expected.items():
            with self.subTest(depth=depth):
                result = self.build(depth).score([np.array([0])])[0]
                np.testing.assert_allclose(result, probability, rtol=1e-6)

    def test_row_order_recency_and_cold_fallback(self):
        model = self.build(2)
        empty = np.array([], dtype=np.int64)
        scores = model.score([np.array([3]), np.array([0, 1]), empty, np.array([1, 0])])
        cold = np.array([3, 3, 3, 1]) / 10
        q0, q1 = model.score([np.array([0]), np.array([1])])
        np.testing.assert_allclose(scores, [cold, (q0 + 2 * q1) / 3, cold, (q1 + 2 * q0) / 3],
                                   rtol=1e-6)
        np.testing.assert_allclose(scores.sum(axis=1), np.ones(4), rtol=1e-6)
        self.assertTrue((scores > 0).all())
        self.assertEqual(model.score([]).shape, (0, 4))


if __name__ == "__main__":
    unittest.main()
