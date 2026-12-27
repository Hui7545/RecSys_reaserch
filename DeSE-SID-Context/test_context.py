import unittest
from types import SimpleNamespace

import numpy as np
import scipy.sparse as sp
import torch

from main import context_graph, make_objective
from dese import structural_entropy
from hierarchy import build_training_graph


class ContextTests(unittest.TestCase):
    def test_common_source_and_leave_out(self):
        seq = {"a": [0, 1, 4, 2], "b": [0, 1, 3, 1], "c": [0, 2, 0, 4], "d": [3, 1, 4, 0]}
        _, _, directed = build_training_graph(seq, 5, return_directed=True)
        self.assertEqual(directed[0, 1], 2)
        self.assertEqual(directed[1, 0], 0)
        self.assertEqual(directed.sum(), 4)
        graph = context_graph(directed)
        self.assertEqual(graph.nnz, 2)
        self.assertAlmostEqual(graph[1, 2], 2 / 3, places=6)
        self.assertEqual((graph != graph.T).nnz, 0)
        self.assertEqual(np.count_nonzero(graph.diagonal()), 0)

    def test_independent_scales_and_gradients(self):
        directed = sp.csr_matrix(np.array([[0, 2, 1], [0, 0, 1], [1, 0, 0]], dtype=np.float32))
        graph = directed + directed.T
        weights = (0.2, 0.5, 0.3)
        objective, _ = make_objective(SimpleNamespace(weights=weights), graph, directed, {}, np.arange(3),
                                      torch.device("cpu"))
        behavior = torch.from_numpy(graph.toarray())
        semantic = torch.tensor([[0., 0.5, 0.], [0.5, 0., 0.5], [0., 0.5, 0.]])
        enhanced = ((behavior > 0).float() + semantic).to_sparse()
        logits = torch.tensor([[1., 0.], [0., 1.], [0.1, 0.4]], requires_grad=True)
        assignments = [logits.softmax(1)]
        actual, _, details = objective(enhanced, assignments)
        context = torch.from_numpy(context_graph(directed).toarray())
        expected = torch.stack([structural_entropy(g, assignments) for g in (semantic, behavior, context)])
        torch.testing.assert_close(expected, torch.tensor(details["relation_se_bits"]))
        torch.testing.assert_close(actual, expected @ torch.tensor(weights))
        actual.backward()
        self.assertTrue(torch.isfinite(logits.grad).all())
        self.assertGreater(logits.grad.abs().sum(), 0)
