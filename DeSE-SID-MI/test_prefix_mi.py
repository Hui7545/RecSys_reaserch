"""Regression checks for the directed, train-only prefix objective."""

import unittest

import numpy as np
import scipy.sparse as sp
import torch

from main import directed_counts, fit, prefix_information, transition_probabilities
from hierarchy import TrainConfig, build_training_graph, fit_hierarchy


class PrefixInformationTests(unittest.TestCase):
    def test_train_only_counts(self):
        sequences = {"u": [2, 0, 2, 0, 4, 1], "v": [0, 2, 3, 4]}
        counts = directed_counts(sequences, 5)
        self.assertEqual(counts.nnz, 2)
        self.assertEqual(counts[2, 0], 2)
        self.assertEqual(counts[0, 2], 2)
        changed = {user: seq[:-2] + [3, 3] for user, seq in sequences.items()}
        self.assertEqual((counts != directed_counts(changed, 5)).nnz, 0)

    def test_direction_and_empty_rows(self):
        # 0 and 2 share a label. Their respective targets 1 and 3 have distinct labels.
        counts = sp.csr_matrix(([1.0, 1.0], ([0, 2], [1, 3])), shape=(4, 4))
        labels = torch.tensor([[1., 0.], [1., 0.], [1., 0.], [0., 1.]], dtype=torch.double)
        for matrix, expected in [(counts, 1.), (counts.T.tocsr(), 0.)]:
            p, mass = transition_probabilities(matrix, torch.device("cpu"))
            marginal, conditional = prefix_information([labels], p, mass)
            self.assertAlmostEqual((marginal - conditional).item(), expected)

    def test_dense_reference_and_gradients(self):
        counts = np.array([[0, 3, 1, 0], [1, 0, 0, 0], [2, 0, 0, 1], [0, 0, 0, 0]], dtype=np.float64)
        p, mass = transition_probabilities(sp.csr_matrix(counts), torch.device("cpu"))
        generator = torch.Generator().manual_seed(42)
        logits = [torch.randn(m, n, dtype=torch.double, generator=generator, requires_grad=True)
                  for m, n in [(4, 3), (3, 2)]]
        fine, coarse = [values.softmax(1) for values in logits]
        marginal, conditional = prefix_information([fine, coarse], p, mass)
        actual = marginal - conditional
        expected = []
        for assignment in (fine @ coarse, fine):
            joint = torch.tensor(counts) @ assignment / counts.sum()
            independent = joint.sum(1, keepdim=True) * joint.sum(0)
            positive = joint > 0
            expected.append((joint[positive] * (joint[positive] / independent[positive]).log2()).sum())
        expected = torch.stack(expected)
        torch.testing.assert_close(actual, expected)
        gradients = torch.autograd.grad(-actual.sum(), logits, retain_graph=True)
        reference = torch.autograd.grad(-expected.sum(), logits)
        for grad, ref in zip(gradients, reference):
            torch.testing.assert_close(grad, ref)
            self.assertGreater(grad.abs().sum().item(), 0)

    def test_zero_weight_reproduces_base_and_positive_weight_rewards_information(self):
        sequences = {"a": list(range(12)), "b": [2, 3, 6, 4, 0, 11, 1]}
        text = np.random.default_rng(42).normal(size=(12, 8)).astype(np.float32)
        graph, _ = build_training_graph(sequences, len(text))
        directed = directed_counts(sequences, len(text))
        config = TrainConfig(epochs=3, widths=(7, 5, 3, 2), temperature=0.2, final_temperature=0.1)
        cpu = torch.device("cpu")
        levels, _, baseline = fit_hierarchy(text, graph, config, cpu)
        control, _, _, zero = fit(text, graph, directed, config, cpu, 0.0)
        np.testing.assert_array_equal(control, levels)
        self.assertEqual([row["loss"] for row in zero["history"]], [row["loss"] for row in baseline["history"]])
        _, _, _, experiment = fit(text, graph, directed, config, cpu, 0.05)
        first = experiment["history"][0]
        self.assertGreater(sum(first["mi_bits"]), 0)
        self.assertAlmostEqual(first["loss"], baseline["history"][0]["loss"] - 0.05 * sum(first["mi_bits"]), places=6)
        self.assertNotEqual(experiment["history"][1]["mi_bits"], zero["history"][1]["mi_bits"])


if __name__ == "__main__":
    unittest.main()
