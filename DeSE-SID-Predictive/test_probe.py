"""Exact checks for the upstream held-out transition probe."""

import unittest

import numpy as np
from scipy.sparse import csr_matrix

from probe import evaluate, ranking


class ProbeTests(unittest.TestCase):
    def setUp(self):
        self.codes = np.array([[50, 7, 8, 9], [50, 8, 8, 9], [51, 7, 8, 9], [51, 7, 8, 9]])
        self.counts = csr_matrix([[0, 2, 1, 0], [0, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 0]])

    def test_backoff_and_flat_prefix_probability(self):
        result = evaluate(self.codes, self.counts, [0] * 4, np.arange(4), alpha=2)
        # The first row has (2, 1) transitions into clusters of marginal mass 1/2.
        # Depth-one posterior masses (0.6, 0.4) are redistributed down the tree.
        expected = np.array([24, 6_210, 2_930, 211]) / 9_375
        marginal = np.array([1, 5, 5, 1]) / 12
        np.testing.assert_allclose(np.exp2(-result["item_nll_bits"]), expected)
        np.testing.assert_allclose(result["item_gain_bits"], np.log2(expected / marginal))
        ratios = np.array([[1.2, .4, .4, .4], [1.2, 1.36, 1.36, 1.36], [.8, .8, .8, .8], [.8, .8, .8, .8]])
        np.testing.assert_allclose(result["prefix_gain_bits"], np.log2(ratios))
        np.testing.assert_array_equal(result["prefix_supported"],
                                      [[True, False, False, False], [True] * 4, [True] * 4, [True] * 4])

    def test_normalization_self_transitions_and_no_context(self):
        previous = np.repeat(np.arange(4), 4)
        target = np.tile(np.arange(4), 4)
        results = evaluate(self.codes, self.counts, previous, target)
        probabilities = np.exp2(-results["item_nll_bits"]).reshape(4, 4)
        np.testing.assert_allclose(probabilities.sum(axis=1), 1)
        marginal = np.array([1, 5, 5, 1]) / 12
        prefix_ratios = np.exp2(results["prefix_gain_bits"]).reshape(4, 4, 4)
        np.testing.assert_allclose(np.einsum("sid,i->sd", prefix_ratios, marginal), 1)
        for source in (1, 3):
            np.testing.assert_allclose(probabilities[source], marginal)
            np.testing.assert_allclose(results["prefix_gain_bits"][previous == source], 0)
            self.assertFalse(results["prefix_supported"][previous == source].any())
        self.assertTrue(results["prefix_supported"][(previous == 2) & (target == 2)].all())
        self.assertGreater(probabilities[2, 2], marginal[2])
        self.assertTrue((probabilities > 0).all())

    def test_empty_queries_and_invalid_ids(self):
        result = evaluate(self.codes, self.counts, [], [])
        self.assertEqual(result["item_nll_bits"].shape, (0,))
        self.assertEqual(result["prefix_gain_bits"].shape, (0, 4))
        with self.assertRaisesRegex(ValueError, "invalid catalog index"):
            evaluate(self.codes, self.counts, [0], [4])

    def test_catalog_ranks_match_hand_calculation(self):
        # On row zero, the hand-calculated probabilities rank items 1, 2, 3, 0.
        result = ranking(self.codes, self.counts, [0] * 4, np.arange(4), alpha=2, batch_size=3)
        ranks = np.array([4, 1, 2, 3])
        np.testing.assert_array_equal(result["rank"], ranks)
        np.testing.assert_array_equal(result["hit10"], np.ones(4, dtype=bool))
        np.testing.assert_allclose(result["ndcg10"], 1 / np.log2(ranks + 1))

    def test_rank_ties_and_top_ten_cutoff(self):
        codes = np.tile(np.arange(12).reshape(-1, 1), (1, 4))
        result = ranking(codes, csr_matrix((12, 12)), [0] * 4, [0, 9, 10, 11], batch_size=1)
        # The previous item remains available. Identical scores favor lower IDs.
        np.testing.assert_array_equal(result["rank"], [1, 10, 11, 12])
        np.testing.assert_array_equal(result["hit10"], [True, True, False, False])
        np.testing.assert_allclose(result["ndcg10"], [1, 1 / np.log2(11), 0, 0])
        self.assertEqual(ranking(codes, csr_matrix((12, 12)), [], [])["rank"].shape, (0,))


if __name__ == "__main__":
    unittest.main()
