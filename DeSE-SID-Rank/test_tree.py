"""Regression checks for nested SID export from the hard entropy optimizer."""

import unittest
from unittest.mock import patch

import numpy as np
import scipy.sparse as sp

import hard_tree
from hard_tree import build_tree


class HardTreeTest(unittest.TestCase):
    def test_nested_widths_capacity_and_fixed_seed(self):
        # The final three items have text embeddings but no training edges.
        features = np.zeros((21, 3))
        edges = np.zeros((len(features), len(features)))
        for group in range(3):
            members = slice(6 * group, 6 * (group + 1))
            edges[members, members] = 2
            features[members, group] = 1
            features[18 + group, group] = 1
        np.fill_diagonal(edges, 0)
        for left, right in [(5, 6), (11, 12)]:
            edges[left, right] = edges[right, left] = 0.1
        graph = sp.csr_matrix(edges)
        widths = (2, 3, 4, 6)
        with patch.object(hard_tree, "WIDTHS", widths), patch.object(hard_tree, "LEAF_LIMIT", 4):
            first = build_tree(graph, features, seed=42)
            second = build_tree(graph, features, seed=42)

        self.assertEqual(len(first), len(widths))
        for width, actual, again in zip(widths, first, second, strict=True):
            np.testing.assert_array_equal(actual, again)
            np.testing.assert_array_equal(np.unique(actual), np.arange(width))
            self.assertEqual(actual.shape, (len(features),))
        self.assertLessEqual(np.bincount(first[-1]).max(), 4)
        for parent, child in zip(first[:-1], first[1:], strict=True):
            for branch in np.unique(child):
                self.assertEqual(len(np.unique(parent[child == branch])), 1)

    def test_validates_graph_and_feature_inputs(self):
        graph = sp.csr_matrix([[0, 2], [2, 0]])
        for bad_graph in (sp.csr_matrix([[0, 1], [0, 0]]), sp.eye(2, format="csr")):
            with self.assertRaisesRegex(ValueError, "symmetric graph without self-loops"):
                build_tree(bad_graph, np.eye(2))
        with self.assertRaisesRegex(ValueError, "finite, real text features"):
            build_tree(graph, np.array([[np.nan], [1.0]]))


if __name__ == "__main__":
    unittest.main()
