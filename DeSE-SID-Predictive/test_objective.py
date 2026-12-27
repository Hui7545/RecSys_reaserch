"""Check structural entropy and conditional code costs on exact small examples."""

import unittest

import numpy as np
from scipy.sparse import csr_matrix

from objective import behavior_graph, cross_fit, entropy, path_bits


class ObjectiveTests(unittest.TestCase):
    def setUp(self):
        self.codes = np.array([[50, 10, 23, 91], [50, 11, 25, 92],
                               [51, 12, 29, 93], [51, 12, 29, 93]])
        self.counts = csr_matrix([[0, 2, 1, 0], [0, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 0]])

    def test_behavior_graph_and_structural_entropy(self):
        codes = np.repeat([[7], [7], [20], [20]], 4, axis=1)
        counts = csr_matrix([[3, 1, 0, 0], [1, 0, 1, 0], [0, 0, 0, 0], [0, 0, 0, 0]])
        graph = behavior_graph(counts)
        self.assertEqual(graph.format, "csr")
        np.testing.assert_array_equal(graph.toarray(), [[0, 2, 0, 0], [2, 0, 1, 0],
                                                      [0, 1, 0, 0], [0, 0, 0, 0]])
        # Terms for leaves 0 and 1, followed by both root edges.
        expected = (2 * np.log2(5 / 2) + 3 * np.log2(5 / 3) + np.log2(6 / 5) + np.log2(6)) / 6
        self.assertAlmostEqual(entropy(codes, graph), expected)
        self.assertEqual(entropy(codes, csr_matrix((4, 4))), 0.0)

    def test_conditional_and_flat_item_probabilities(self):
        steps, flat = path_bits(self.codes, self.counts, [0] * 4, np.arange(4), alpha=2)
        expected = [[3 / 5, 1 / 12, 1, 1, 1], [3 / 5, 11 / 12, 1, 1, 1],
                    [2 / 5, 1, 1, 1, 8 / 9], [2 / 5, 1, 1, 1, 1 / 9]]
        np.testing.assert_allclose(np.exp2(-steps), expected)
        np.testing.assert_allclose(np.exp2(-steps.sum(axis=1)), [1 / 20, 11 / 20, 16 / 45, 2 / 45])
        np.testing.assert_allclose(np.exp2(-flat), np.array([1, 17, 11, 1]) / 30)

    def test_normalizes_for_every_source_and_falls_back_to_marginal(self):
        previous = np.repeat(np.arange(4), 4)
        target = np.tile(np.arange(4), 4)
        steps, flat = path_bits(self.codes, self.counts, previous, target, alpha=2)
        marginal = np.array([1, 5, 5, 1]) / 12
        for costs in (steps.sum(axis=1), flat):
            probabilities = np.exp2(-costs).reshape(4, 4)
            np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)
            np.testing.assert_allclose(probabilities[1], marginal)
            np.testing.assert_allclose(probabilities[3], marginal)
            self.assertGreater(probabilities[2, 2], marginal[2])

    def test_cross_fit_weights_each_held_out_event(self):
        second = csr_matrix([[0, 1, 3, 1], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]])
        first_steps, first_flat = path_bits(self.codes, second, [0, 0, 0, 2], [1, 1, 2, 2], alpha=2)
        second_steps, second_flat = path_bits(self.codes, self.counts, [0] * 5, [1, 2, 2, 2, 3], alpha=2)
        expected = ((first_steps.sum() + second_steps.sum()) / 9, (first_flat.sum() + second_flat.sum()) / 9)
        np.testing.assert_allclose(cross_fit(self.codes, (self.counts, second), alpha=2), expected)


if __name__ == "__main__":
    unittest.main()
