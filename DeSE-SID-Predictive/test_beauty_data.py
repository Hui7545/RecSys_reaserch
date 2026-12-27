"""Verify Beauty history weighting on synthetic leave-two-out sequences."""

import unittest

import numpy as np

from beauty_data import history_folds


class BeautyHistoryTests(unittest.TestCase):
    def setUp(self):
        self.sequences = {
            "0": [0, 1, 2, 3, 4, 5, 6, 14, 15],
            "1": [7, 8, 7, 8, 16, 17],
            "2": [9, 10, 11, 18, 19],
        }
        self.size = 20

    def test_default_history_normalizes_up_to_five_geometric_weights(self):
        first, _ = history_folds(self.sequences, self.size)
        expected = np.zeros((7, 7))
        expected[0, 1] = 1
        expected[:2, 2] = np.array([1, 2]) / 3
        expected[:3, 3] = np.array([1, 2, 4]) / 7
        expected[:4, 4] = np.array([1, 2, 4, 8]) / 15
        expected[:5, 5] = np.array([1, 2, 4, 8, 16]) / 31
        expected[1:6, 6] = expected[:5, 5]
        np.testing.assert_allclose(first[:7, :7].toarray(), expected)

        # Multiple occurrences of a source accumulate in the same entry.
        repeated = np.array([[1 / 3, 12 / 7], [2 / 3, 2 / 7]])
        np.testing.assert_allclose(first[7:9, 7:9].toarray(), repeated)

    def test_user_folds_exclude_both_held_out_interactions(self):
        folds = history_folds(self.sequences, self.size)
        # Seed 2026 places users 0 and 1 in the first fold and user 2 in the second.
        for fold, train_items in zip(folds, (range(9), range(9, 12)), strict=True):
            self.assertEqual(fold.format, "csr")
            self.assertEqual(fold.shape, (self.size, self.size))
            np.testing.assert_array_equal(np.union1d(*fold.nonzero()), list(train_items))

    def test_lag_one_matches_adjacent_counts_and_keeps_target_marginals(self):
        adjacent = history_folds(self.sequences, self.size, max_lag=1)
        history = history_folds(self.sequences, self.size)
        expected = np.zeros((2, self.size, self.size))
        expected[0, np.arange(6), np.arange(1, 7)] = 1
        expected[0, 7, 8] = 2
        expected[0, 8, 7] = 1
        expected[1, [9, 10], [10, 11]] = 1
        for fold, one_step, directed in zip(history, adjacent, expected, strict=True):
            np.testing.assert_array_equal(one_step.toarray(), directed)
            np.testing.assert_allclose(np.asarray(fold.sum(axis=0)).ravel(), directed.sum(axis=0))


if __name__ == "__main__":
    unittest.main()
