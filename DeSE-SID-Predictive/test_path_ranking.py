"""Check full-catalog ranks against an exhaustive conditional path calculation."""

import unittest

import numpy as np
from scipy.sparse import csr_matrix

from objective import path_bits
from path_ranking import rank


class PathRankingTests(unittest.TestCase):
    def test_matches_exhaustive_softened_code_lengths(self):
        codes = np.array([[5, 10, 0, 6], [5, 10, 1, 6], [5, 11, 0, 7], [8, 10, 0, 6], [8, 10, 0, 6]])
        counts = csr_matrix([[3, 5, 0, 2, 0], [7, 0, 1, 0, 0], [0, 2, 0, 0, 5],
                             [0, 0, 0, 0, 0], [0, 0, 0, 2, 1]])
        previous = np.array([1, 4, 0, 2, 1, 0, 2, 4, 0])
        target = np.array([0, 0, 0, 4, 4, 1, 1, 3, 4])
        items = np.arange(len(codes))
        for flat in (False, True):
            expected = []
            for x, y in zip(previous, target, strict=True):
                steps, flat_bits = path_bits(codes, counts, np.full(len(items), x), items, alpha=3.2)
                bits = flat_bits if flat else steps.sum(axis=1)
                order = np.lexsort((items, bits))
                expected.append(int(np.flatnonzero(order == y)[0]) + 1)
            actual = rank(codes, counts, previous, target, 3.2, flat=flat, batch_size=2)
            np.testing.assert_array_equal(actual, expected)
            self.assertEqual(actual.dtype, np.int64)

    def test_cold_path_ties_and_very_close_distinct_probabilities(self):
        # Cold row: all paths reduce to the marginal. Items 3 and 4 have the
        # same frequency and different prefixes. Item 1 very slightly beats 0.
        codes = np.array([[0, 0, 0, 0], [1, 0, 1, 0], [0, 1, 1, 1], [0, 1, 0, 0], [1, 0, 0, 0]])
        counts = csr_matrix([[1, 1 + 1e-11, 0, 2, 2], [0, 0, 0, 0, 0], [0, 0, 0, 0, 0],
                             [0, 0, 0, 0, 0], [0, 0, 0, 0, 0]])
        for flat in (False, True):
            actual = rank(codes, counts, [2] * 5, np.arange(5), 30, flat=flat)
            np.testing.assert_array_equal(actual, [4, 3, 5, 1, 2])

    def test_empty_queries_and_batch_validation(self):
        codes = np.zeros((1, 4), dtype=int)
        counts = csr_matrix((1, 1))
        self.assertEqual(rank(codes, counts, [], [], 30).shape, (0,))
        with self.assertRaisesRegex(ValueError, "positive integer"):
            rank(codes, counts, [0], [0], 30, batch_size=0)


if __name__ == "__main__":
    unittest.main()
