"""Check sibling exchanges against the full objective on a synthetic SID tree."""

from itertools import combinations
import unittest

import numpy as np
from scipy.sparse import csr_matrix

from objective import behavior_graph, cross_fit, entropy
from optimize import group_gain, layer_data, refine_layer


class OptimizeTests(unittest.TestCase):
    def setUp(self):
        # Use noncontiguous cluster IDs and uneven branch and item counts.
        fine = np.repeat(np.arange(16), [1, 3, 2, 2] * 4)
        middle = np.repeat(np.arange(8), [1, 3, 2, 2] * 2)[fine]
        coarse = np.repeat(np.arange(4), [1, 3, 2, 2])[middle]
        self.codes = 3 * np.column_stack((coarse // 2, coarse, middle, fine)) + 1

        size = len(self.codes)
        rng = np.random.default_rng(133)
        counts = rng.integers(1, 9, size=(2, size, size)).astype(np.float64)
        counts[rng.random(counts.shape) < 0.78] = 0
        counts[0, 0] = 0
        self.folds = tuple(csr_matrix(fold) for fold in counts)
        self.graph = behavior_graph(self.folds[0] + self.folds[1])
        self.alpha = 3.2
        self.strengths = (0.0, 2.5)

    def objective_terms(self, codes):
        predictive, _ = cross_fit(codes, self.folds, self.alpha)
        return np.array([entropy(codes, self.graph), predictive])

    def test_every_valid_exchange_matches_full_objective(self):
        original = self.objective_terms(self.codes)
        different_preference = False
        for depth in range(self.codes.shape[1]):
            index, labels, parents, layer = layer_data(self.codes, depth, self.graph, self.folds)
            selected = np.zeros(len(labels), dtype=np.bool_)
            context = np.zeros((len(self.codes), 2))
            valid = 0
            for i, j in combinations(np.flatnonzero(layer.volume > 0), 2):
                if labels[i] == labels[j] or parents[i] != parents[j]:
                    continue
                valid += 1
                parent = parents[i]
                clusters = (labels[i], labels[j])
                swapped = labels.copy()
                swapped[i], swapped[j] = labels[j], labels[i]
                candidate = self.codes.copy()
                candidate[:, depth] = swapped[index]
                entropy_gain, prediction_gain = original - self.objective_terms(candidate)
                if entropy_gain * (entropy_gain + self.strengths[1] * prediction_gain) < -1e-12:
                    different_preference = True

                for strength in self.strengths:
                    with self.subTest(depth=depth, i=i, j=j, strength=strength):
                        local_gain = 0.0
                        for cluster in clusters:
                            before = np.flatnonzero(labels == cluster)
                            after = np.flatnonzero(swapped == cluster)
                            local_gain += group_gain(layer, after, parent, self.alpha, strength, selected, context)
                            local_gain -= group_gain(layer, before, parent, self.alpha, strength, selected, context)
                        self.assertAlmostEqual(local_gain, entropy_gain + strength * prediction_gain, places=12)
            self.assertGreater(valid, 0)
        self.assertTrue(different_preference)

    def assert_tree_shape_preserved(self, codes):
        for depth in range(codes.shape[1]):
            np.testing.assert_array_equal(np.unique(codes[:, depth]), np.unique(self.codes[:, depth]))
            if depth:
                edges = np.unique(codes[:, depth - 1:depth + 1], axis=0)
                original_edges = np.unique(self.codes[:, depth - 1:depth + 1], axis=0)
                self.assertEqual(len(edges), len(np.unique(edges[:, 1])))
                np.testing.assert_array_equal(np.unique(edges[:, 0], return_counts=True),
                                              np.unique(original_edges[:, 0], return_counts=True))
        np.testing.assert_array_equal(np.unique(codes[:, -1], return_counts=True),
                                      np.unique(self.codes[:, -1], return_counts=True))

    def test_continuous_updates_preserve_tree_shape_for_both_objectives(self):
        results = []
        for strength in self.strengths:
            codes = self.codes.copy()
            rng = np.random.default_rng(18)
            weights = np.array([1.0, strength])
            before = self.objective_terms(codes) @ weights
            total_swaps = 0
            for depth in (3, 2, 1, 0, 3, 2, 1, 0):
                with self.subTest(strength=strength, depth=depth):
                    swaps, gain = refine_layer(codes, depth, self.graph, self.folds, self.alpha, strength, rng)
                    after = self.objective_terms(codes) @ weights
                    self.assertAlmostEqual(gain, before - after, places=12)
                    self.assertGreaterEqual(gain, 0.0)
                    self.assert_tree_shape_preserved(codes)
                    total_swaps += swaps
                    before = after
            self.assertGreater(total_swaps, 0)
            results.append(codes[:, None, :] == codes[None, :, :])
        self.assertFalse(np.array_equal(*results))

    def test_rejects_wrong_number_of_folds(self):
        rng = np.random.default_rng(18)
        for folds in ((), self.folds[:1], (*self.folds, self.folds[0])):
            with self.subTest(fold_count=len(folds)), self.assertRaises(ValueError):
                refine_layer(self.codes.copy(), 3, self.graph, folds, self.alpha, 1.0, rng)

    def test_rejects_two_empty_folds(self):
        empty = csr_matrix(self.graph.shape)
        rng = np.random.default_rng(18)
        for strength in self.strengths:
            with self.subTest(strength=strength), self.assertRaises(ValueError):
                refine_layer(self.codes.copy(), 3, self.graph, (empty, empty), self.alpha, strength, rng)

    def test_rejects_tables_with_wrong_catalog_shape(self):
        first, second = self.folds
        cases = {
            "graph": (self.graph[:-1, :-1], self.folds),
            "first fold": (self.graph, (first[:, :-1], second)),
            "second fold": (self.graph, (first, second[:-1, :])),
        }
        rng = np.random.default_rng(18)
        for table, (graph, folds) in cases.items():
            with self.subTest(table=table), self.assertRaises(ValueError):
                refine_layer(self.codes.copy(), 3, graph, folds, self.alpha, 1.0, rng)


if __name__ == "__main__":
    unittest.main()
