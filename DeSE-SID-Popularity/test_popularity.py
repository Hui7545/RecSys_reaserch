import unittest

import numpy as np

from main import corrected_graph, user_support
from hierarchy import build_training_graph


class PopularityTests(unittest.TestCase):
    def test_support_and_weight_scale(self):
        # The first user crosses 0--1 three times and contributes one support vote.
        sequences = {"a": [0, 1, 0, 1, 2, 3, 4], "b": [1, 0, 4, 3]}
        graph, _ = build_training_graph(sequences, 5)
        support = user_support(sequences, 5)
        self.assertEqual(support[0, 1], 2)
        self.assertEqual(support[1, 2], 1)
        self.assertEqual(support.nnz, 4)
        self.assertEqual(graph[0, 1], 4)
        actual = corrected_graph(graph, support, alpha=0.25, tau=1.0)
        a, b = np.log(5), np.log(2)
        expected = np.array([a * 2 / 3 / (a * (a + b))**0.25, b / 2 / (b * (a + b))**0.25])
        np.testing.assert_allclose([actual[0, 1], actual[1, 2]], expected / expected.mean(), rtol=1e-6)
        self.assertEqual((actual != actual.T).nnz, 0)
        self.assertEqual(actual.nnz, graph.nnz)
        self.assertAlmostEqual(float(actual.sum()), float(graph.nnz), places=5)

    def test_no_correction_uses_normalized_log_counts(self):
        seq = {"u": [0, 1, 2, 1, 0, 3, 2, 3]}
        graph, _ = build_training_graph(seq, 4)
        actual = corrected_graph(graph, user_support(seq, 4), 0, 0)
        expected = np.log1p(graph.toarray())
        np.testing.assert_allclose(actual.toarray(), expected * graph.nnz / expected.sum(), rtol=1e-6)
