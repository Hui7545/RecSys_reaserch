import itertools
import unittest

import numpy as np
import scipy.sparse as sp
import torch

from main import prefix_gains
from dese import direct_assignments, structural_entropy
from hierarchy import _level_gain


def gains(graph, assignments):
    masses = []
    structural_entropy(graph, assignments, cluster_masses=masses)
    return prefix_gains(assignments, masses)


class GainTests(unittest.TestCase):
    def setUp(self):
        self.graph = torch.tensor([[0., 2., 1., 0.], [2., 0., 3., 0.], [1., 3., 0., 4.], [0., 0., 4., 0.]],
                                  dtype=torch.double)

    def test_soft_paths_against_explicit_enumeration(self):
        generator = torch.Generator().manual_seed(17)
        logits = [torch.randn(m, n, dtype=torch.double, generator=generator, requires_grad=True)
                  for m, n in [(4, 3), (3, 2), (2, 2)]]
        assignments = [z.softmax(1) for z in logits]
        actual = gains(self.graph.to_sparse(), assignments)
        expected = []
        degree = self.graph.sum(1)
        volume = {(): degree.sum()}
        direct = direct_assignments(assignments)[::-1]
        for level, current in enumerate(direct):
            total = 0
            for path in itertools.product(*(range(m.size(1)) for m in direct[:level + 1])):
                p = current[:, path[-1]]
                for k in range(1, len(path)):
                    p = p * assignments[-k][path[k], path[k-1]]
                volume[path] = degree @ p
                total = total + (p @ self.graph @ p) * (volume[path[:-1]] / volume[path]).log2()
            expected.append(total / degree.sum())
        expected = torch.stack(expected)
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(gains(17 * self.graph, assignments), expected)
        self.assertTrue((actual >= 0).all())
        actual_grad = torch.autograd.grad(actual.sum(), logits, retain_graph=True)
        expected_grad = torch.autograd.grad(expected.sum(), logits)
        for a, b in zip(actual_grad, expected_grad):
            torch.testing.assert_close(a, b)

    def test_one_hot_matches_hard_gains(self):
        fine = torch.eye(3, dtype=torch.double)[[0, 0, 1, 2]]
        coarse = torch.eye(2, dtype=torch.double)[[0, 1, 1]]
        actual = gains(self.graph, [fine, coarse])
        edges = sp.coo_matrix(self.graph.numpy())
        degree = self.graph.sum(1).numpy()
        root = np.zeros(4, dtype=int)
        c, f = np.array([0, 0, 1, 1]), np.array([0, 0, 1, 2])
        expected = [_level_gain(edges, degree, root, c), _level_gain(edges, degree, c, f)]
        np.testing.assert_allclose(actual.numpy(), expected)
