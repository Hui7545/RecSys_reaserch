"""Regression checks for the leakage boundary, entropy objective and SID format."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

from beauty import EMBEDDINGS_FILE, INTERACTIONS_FILE, load_beauty
from dese import (
    ASS, DeSE, assignment_regularization, attention_messages, attribute_graph, direct_assignments,
    edge_cross_entropy, graph_mean, sample_nonedges, structural_entropy,
)
from export_sid import encode_prefixes, export_sids
from hierarchy import TrainConfig, build_text_graph, build_training_graph, fit_hierarchy
from main import main


class BeautySidTest(unittest.TestCase):
    def test_text_neighbors_are_unprojected_cosine_with_stable_ties(self):
        vectors = np.array([[1, 0], [0, 2], [0, 1], [3, 0], [-1, 0], [0, -2]], dtype=np.float32)
        graph, choices = build_text_graph(vectors, 3)
        unit = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
        similarity = unit @ unit.T
        np.fill_diagonal(similarity, -np.inf)
        expected = np.argsort(-similarity, axis=1, kind="stable")[:, :3]
        np.testing.assert_array_equal(choices, expected)
        directed = np.zeros_like(similarity)
        directed[np.arange(len(vectors))[:, None], expected] = 1
        np.testing.assert_array_equal(graph.toarray(), (directed + directed.T) / 2)
        self.assertEqual(set(graph.data), {0.5, 1.0})
        with self.assertRaises(ValueError):
            build_text_graph(np.zeros_like(vectors), 3)

    def test_text_only_entry_uses_one_fixed_graph_and_no_interactions(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            items = [f"asin-{i}" for i in range(17)]
            vectors = np.random.default_rng(12).normal(size=(len(items), 8)).astype(np.float32)
            (root / "items.json").write_text(json.dumps(items))
            np.save(root / EMBEDDINGS_FILE, vectors)
            out = root / "result"
            args = ["main.py", "--text-only", "--cache-dir", str(root), "--output-dir", str(out),
                    "--widths", "8", "5", "3", "2", "--epochs", "2", "--device", "cpu"]
            graph, neighbors = build_text_graph(vectors, 3)
            with (patch("sys.argv", args), redirect_stdout(io.StringIO()),
                  patch("main.torch.set_num_threads"), patch("main.torch.use_deterministic_algorithms"),
                  patch.dict("os.environ"),
                  patch("main.load_beauty", side_effect=AssertionError("read interactions")),
                  patch("main.build_training_graph", side_effect=AssertionError("built transition graph")),
                  patch("dese.attribute_graph", side_effect=AssertionError("extra SLL edges")),
                  patch("dese.attention_messages", wraps=attention_messages) as attention):
                main()
            for call in attention.call_args_list[::4]:
                np.testing.assert_array_equal(call.args[0].to_dense().numpy(), graph.toarray())
            self.assertEqual(attention.call_count, 16)  # initialization, two updates, decoding
            info = json.loads((out / "training.json").read_text())
            self.assertEqual(info["graph_items"], len(items))
            self.assertEqual(info["text_routed_items"], 0)
            self.assertNotIn("split", info)
            self.assertTrue(all("text_edge_retention" in level for level in info["levels"]))
            np.testing.assert_array_equal(np.load(out / "text_knn_neighbors.npy"), neighbors)
            codes = json.loads((out / "Beauty.sem_ids").read_text())
            self.assertEqual(len(set(map(tuple, codes.values()))), len(items))

    def test_precomputed_features_require_no_t5_cache_or_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            gris = root / "gris"
            gris.mkdir()
            cache = root / "cache"
            path = root / "qwen.npy"
            items = ["asin-b", "asin-a"]
            sequences = {"0": list(range(len(items))) * 5}
            (gris / INTERACTIONS_FILE).write_text(json.dumps(sequences))
            (gris / "item_raw2id.mapping.json").write_text(json.dumps({"asin-a": 1, "asin-b": 0}))
            features = np.arange(2048, dtype=np.float32).reshape(2, 1024)
            np.save(path, features)
            with patch("beauty._encode_beauty") as encode:
                actual_items, actual_sequences, actual = load_beauty(
                    cache, device="cpu", gris_cache=gris, embedding_path=path,
                )
                encode.assert_not_called()
                self.assertEqual(actual_items, items)
                self.assertEqual(actual_sequences, sequences)
                np.testing.assert_array_equal(actual, features)
                self.assertFalse((cache / EMBEDDINGS_FILE).exists())

                invalid_features = (
                    np.array(1), np.zeros(2), np.zeros((3, 1024)), np.zeros((2, 0)),
                    np.full((2, 1024), np.nan), np.full((2, 1024), "x"),
                )
                for invalid in invalid_features:
                    with self.subTest(shape=invalid.shape, dtype=invalid.dtype):
                        np.save(path, invalid)
                        with self.assertRaisesRegex(ValueError, "Expected finite floating-point vectors"):
                            load_beauty(cache, device="cpu", embedding_path=path)
                encode.assert_not_called()

    def test_default_t5_uses_gris_vectors_without_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            gris = root / "gris"
            gris.mkdir()
            cache = root / "cache"
            (gris / INTERACTIONS_FILE).write_text(json.dumps({"0": [0] * 5}))
            (gris / "item_raw2id.mapping.json").write_text(json.dumps({"asin-a": 0}))
            t5 = np.ones((1, 768), dtype=np.float32)
            np.save(gris / EMBEDDINGS_FILE, t5)
            path = root / "qwen.npy"
            qwen = np.ones((1, 1024), dtype=np.float32)
            np.save(path, qwen)

            np.testing.assert_array_equal(load_beauty(cache, device="cpu", gris_cache=gris)[2], t5)
            np.testing.assert_array_equal(
                load_beauty(cache, device="cpu", gris_cache=gris, embedding_path=path)[2], qwen,
            )
            np.testing.assert_array_equal(load_beauty(cache, device="cpu")[2], t5)

    def test_holdouts_never_change_the_graph(self):
        sequences = {"a": [0, 1, 2, 3, 4], "b": [1, 0, 2, 4, 3]}
        graph, stats = build_training_graph(sequences, 5)
        changed, _ = build_training_graph({k: row[:-2] + [2, 0] for k, row in sequences.items()}, 5)
        np.testing.assert_array_equal(changed.toarray(), graph.toarray())
        self.assertEqual(stats["undirected_weight"], 4)
        self.assertEqual(graph[0, 1], 2)
        self.assertEqual(graph[1, 0], 2)
        self.assertEqual(graph[3:].nnz, 0)

    def test_attribute_graph_and_negative_edges(self):
        projected = torch.tensor([[0.], [1.], [3.], [8.]])
        graph = attribute_graph(projected, 1)
        expected = torch.tensor([[0., 1., 0., 0.], [1., 0., .5, 0.],
                                 [0., .5, 0., .5], [0., 0., .5, 0.]])
        torch.testing.assert_close(graph.to_dense(), expected)
        negative = sample_nonedges(graph, torch.Generator().manual_seed(3))
        self.assertEqual(negative.shape, graph.indices().shape)
        self.assertTrue((negative[0] != negative[1]).all())
        self.assertFalse(expected[negative[0], negative[1]].any())
        pairs = torch.cat((graph.indices(), negative), dim=1)
        logits = 2 - (projected[pairs[0]] - projected[pairs[1]]).abs().flatten()
        positive_logit, negative_logit = logits.chunk(2)
        reference = -(positive_logit.sigmoid().log() + (-negative_logit).sigmoid().log()).mean()
        torch.testing.assert_close(
            edge_cross_entropy(graph, projected, torch.Generator().manual_seed(3)), reference,
        )

    def test_full_tree_matches_dense_entropy_and_gradients(self):
        torch.manual_seed(17)
        graph = torch.tensor([[.1, 1., .5, 0.], [1., 0., 0., .3],
                              [.5, 0., 0., 2.], [0., .3, 2., 0.]], dtype=torch.float64)
        logits = [torch.randn(n, c, dtype=graph.dtype, requires_grad=True) for n, c in [(4, 3), (3, 2)]]
        assignments = [scores.softmax(dim=1) for scores in logits]
        # Dense oracle with explicit leaf identity, each C, and the deterministic root.
        degree = graph.sum(dim=1)
        direct = torch.eye(4, dtype=graph.dtype)
        reference = 0.0
        for assignment in [*assignments, graph.new_ones(2, 1)]:
            volume = direct.T @ degree
            cut = volume - (direct.T @ graph @ direct).diagonal()
            direct = direct @ assignment
            parent = assignment @ (direct.T @ degree)
            reference -= (cut * torch.log2((volume + 1e-6) / (parent + 1e-6))).sum() / degree.sum()
        actual = structural_entropy(graph.to_sparse(), assignments)
        torch.testing.assert_close(actual, reference)
        actual_grad = torch.autograd.grad(actual, logits, retain_graph=True)
        expected_grad = torch.autograd.grad(reference, logits)
        for got, expected in zip(actual_grad, expected_grad):
            torch.testing.assert_close(got, expected)
            self.assertGreater(got.abs().sum().item(), 0)

    def test_sll_uses_three_other_nodes_before_symmetrizing(self):
        k = TrainConfig().neighbors
        self.assertEqual(k, 3)
        x = torch.tensor([[0.], [1.], [3.], [7.], [12.], [21.]])
        distances = torch.cdist(x, x).fill_diagonal_(torch.inf)
        chosen = distances.argsort(dim=1)[:, :3]
        directed = torch.zeros_like(distances).scatter_(1, chosen, 1.)
        actual = attribute_graph(x, k).to_dense()
        torch.testing.assert_close(actual, (directed + directed.T) / 2)
        self.assertFalse(actual.diagonal().any())
        self.assertGreater((actual > 0).sum(dim=1).max().item(), 3)
        torch.testing.assert_close(attribute_graph(x[:3], k).to_dense(), 1 - torch.eye(3))

    def test_attention_normalizes_weights_and_scores_per_neighbor_set(self):
        torch.manual_seed(7)
        x = torch.randn(5, 3, dtype=torch.float64, requires_grad=True)
        theta = torch.randn(6, dtype=x.dtype, requires_grad=True)
        graph = x.new_tensor([[0., 2., .2, 0., 0.], [2., .4, 0., 3., 0.], [.2, 0., 0., 0., 0.],
                              [0., 3., 0., 0., 0.], [0., 0., 0., 0., 0.]], requires_grad=True)
        # Direct definition W_ij * exp(score_ij), omitting non-neighbors entirely.
        rows = []
        for i, weights in enumerate(graph):
            neighbors = torch.where(weights > 0)[0]
            if not len(neighbors):
                rows.append(torch.zeros_like(x[i]))
                continue
            pairs = torch.cat((x[i].expand(len(neighbors), -1), x[neighbors]), dim=1)
            mass = weights[neighbors] * F.leaky_relu(pairs @ theta).exp()
            rows.append((mass / mass.sum()) @ x[neighbors])
        expected = torch.stack(rows)
        expected_grad = torch.autograd.grad(expected.square().sum(), (x, theta, graph))
        for adjacency in (graph, graph.to_sparse()):
            actual = attention_messages(adjacency, x, theta)
            torch.testing.assert_close(actual, expected)
            actual_grad = torch.autograd.grad(actual.square().sum(), (x, theta, graph))
            for got, reference in zip(actual_grad, expected_grad):
                torch.testing.assert_close(got, reference)
            uniform = attention_messages(adjacency, x, torch.zeros_like(theta))
            torch.testing.assert_close(uniform, graph_mean(graph, x))
            torch.testing.assert_close(attention_messages(adjacency * 7, x, theta), expected)

    def test_attention_ignores_zero_edges_and_is_stable_on_large_logits(self):
        features = torch.eye(4)
        weights = torch.tensor([[0., 2., 1., 0.], [0., 0., 0., 0.],
                                [0., 0., 0., .2], [0., 1., 1., 0.]])
        # Store explicit zeros, including an empty row, in the sparse input.
        indices = torch.cartesian_prod(torch.arange(4), torch.arange(4)).T
        sparse = torch.sparse_coo_tensor(indices, weights.flatten(), weights.shape)
        theta = torch.tensor([0., 0., 0., 0., 1e9, 1e8, 1e8, 1e7])
        for graph in (weights, sparse):
            alpha = attention_messages(graph, features, theta)
            torch.testing.assert_close(alpha, graph_mean(weights, features), atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(alpha.sum(dim=1), torch.tensor([1., 0., 1., 1.]))

    def test_only_attention_gets_repeats_at_every_level(self):
        torch.manual_seed(5)
        x = torch.randn(10, 4, dtype=torch.float64)
        binary = torch.eye(10, dtype=x.dtype).roll(1, dims=0)
        binary = binary + binary.T
        repeats = torch.zeros_like(binary)
        repeats[0, 1] = repeats[1, 0] = 3.
        model = DeSE(4, (8, 6, 4, 2), hidden_dim=5, neighbors=3, beta=.4, dropout=0.).double()
        with patch('dese.attention_messages', wraps=attention_messages) as attention:
            assignments, leaf_graph, leaf_embedding = model(x, binary.to_sparse(), repeats.to_sparse())
        _, reference_graph, reference_embedding = model(x, binary.to_sparse())
        torch.testing.assert_close(leaf_graph.to_dense(), reference_graph.to_dense())
        torch.testing.assert_close(leaf_embedding, reference_embedding)
        self.assertEqual(attention.call_count, 4)
        counts = binary + repeats
        for structure, call, assignment in zip(model.structures, attention.call_args_list, assignments):
            graph, features, _ = call.args
            expected = structure(counts, x if structure is model.structures[0] else features)
            torch.testing.assert_close(graph.to_dense(), expected)
            counts = assignment.T @ counts @ assignment

    def test_ass_uses_current_embedding_and_coarsens_only_behavior(self):
        torch.manual_seed(9)
        features = torch.randn(8, 5)
        behavior = torch.eye(8).roll(1, dims=0)
        behavior = behavior + behavior.T
        enhanced = behavior + 0.4 * attribute_graph(features, 1).to_dense()
        ass = ASS(5, 4)
        assignment, pooled_features, pooled_graph = ass(features, behavior.to_sparse(), enhanced.to_sparse())
        hidden = graph_mean(enhanced, ass.embedding(features)).relu() + .5 * features
        messages = attention_messages(enhanced, features, ass.attention.weight[0])
        mixed = messages + .5 * features
        unit = F.normalize(mixed - mixed.mean(dim=0), dim=1)
        scores = unit @ F.normalize(ass.assignment.weight, dim=1).T
        torch.testing.assert_close(assignment, (scores / .025).softmax(dim=1))
        torch.testing.assert_close(pooled_features, assignment.T @ hidden)
        torch.testing.assert_close(pooled_graph, assignment.T @ behavior @ assignment)
        self.assertGreater(pooled_graph.diagonal().sum().item(), 0)

    def test_one_stack_rebuilds_graph_and_backpropagates_across_levels(self):
        torch.manual_seed(25)
        features = torch.randn(14, 8, dtype=torch.float64)
        behavior = torch.eye(14, dtype=features.dtype).roll(1, dims=0)
        behavior = (behavior + behavior.T).to_sparse()
        model = DeSE(8, (9, 6, 4, 2), hidden_dim=12, neighbors=3, beta=.4, dropout=0.).double()
        graph_sizes = []
        for structure in model.structures:
            structure.register_forward_hook(lambda layer, inputs, output: graph_sizes.append(output.size(0)))
        assignments, enhanced, leaf = model(features, behavior, temperature=.25)
        self.assertEqual(graph_sizes, [14, 9, 6, 4])
        self.assertEqual([tuple(a.shape) for a in assignments], [(14, 9), (9, 6), (6, 4), (4, 2)])
        for assignment in assignments:
            torch.testing.assert_close(assignment.sum(dim=1), features.new_ones(len(assignment)))
        self.assertEqual(leaf.shape, (14, 12))
        gradient = torch.autograd.grad(assignments[-1][0, 0], assignments[0], retain_graph=True)[0]
        self.assertGreater(gradient.abs().sum().item(), 0)
        structural_entropy(enhanced, assignments).backward()
        for layer in model.layers:
            for parameter in (layer.assignment.weight, layer.attention.weight):
                self.assertTrue(torch.isfinite(parameter.grad).all())
                self.assertGreater(parameter.grad.abs().sum().item(), 0)
        for layer in model.layers[:-1]:
            self.assertGreater(layer.embedding.weight.grad.abs().sum().item(), 0)
        self.assertTrue(all(p.grad is None for p in model.structures.parameters()))

    def test_assignment_regularizer_balances_items_and_discourages_ties(self):
        # Two equally represented children could hide very unequal item masses.
        fine = torch.eye(2, dtype=torch.float64)[[0, 0, 0, 1]]
        coarse = torch.eye(2, dtype=fine.dtype)
        usage = fine.mean(dim=0)
        expected = (usage * (2 * usage).log2()).sum()
        torch.testing.assert_close(assignment_regularization([fine, coarse], 1., 0.), 2 * expected)
        uniform = torch.full_like(fine, .5)
        certain = coarse.repeat(2, 1)
        root = torch.ones(2, 1, dtype=fine.dtype)
        self.assertAlmostEqual(assignment_regularization([uniform, root], 1., 1.).item(), 1.)
        self.assertAlmostEqual(assignment_regularization([certain, root], 1., 1.).item(), 0.)
        self.assertGreater(assignment_regularization([fine], 1., 1.).item(), 0.)

    def test_negative_scores_retain_distinct_assignments_and_gradients(self):
        layer = ASS(2, 2).double()
        features = torch.tensor([[-1., 0.], [0., -1.], [1., 1.]], dtype=torch.float64)
        with torch.no_grad():
            layer.assignment.weight.copy_(features.new_tensor([[1., 2.], [2., 1.]]))
        graph = torch.eye(3, dtype=features.dtype)
        assignment, _, _ = layer(features, graph, graph, temperature=.25)
        # Both logits in each of the first two rows are negative. ReLU would tie them.
        self.assertEqual(assignment[:2].argmax(dim=1).tolist(), [0, 1])
        assignment[0, 0].backward()
        self.assertGreater(layer.assignment.weight.grad.abs().sum().item(), 0.)

    def test_paper_argmax_keeps_distinct_parent_prefixes(self):
        # Both items choose fine label 0 but have different cumulative coarse maxima.
        assignments = [torch.tensor([[.51, .49, 0.], [.51, 0., .49]]),
                       torch.tensor([[.51, .49], [1., 0.], [0., 1.]]), torch.eye(2), torch.eye(2)]
        raw = [c.argmax(dim=1).numpy() for c in direct_assignments(assignments)]
        np.testing.assert_array_equal(raw[0], [0, 0])
        np.testing.assert_array_equal(raw[-1], [0, 1])
        levels, stats = encode_prefixes(raw)
        np.testing.assert_array_equal(levels[-1], [0, 1])
        self.assertEqual(stats[-1]["raw_used_clusters"], 1)
        self.assertEqual(stats[-1]["split_raw_clusters"], 1)
        self.assertEqual(stats[-1]["extra_prefixes"], 1)

    def test_cold_routing_and_export(self):
        graph, _ = build_training_graph({"a": list(range(11))}, 11)
        text = np.random.default_rng(42).normal(size=(11, 8)).astype(np.float32)
        config = TrainConfig(epochs=2, widths=(7, 5, 3, 2))
        levels, raw, report = fit_hierarchy(text, graph, config, torch.device("cpu"))
        self.assertEqual(report["text_routed_items"], 2)
        self.assertEqual(report["method"], "bottom_up_dese")
        self.assertEqual(len(report["history"]), 2)
        self.assertAlmostEqual(report["history"][0]["temperature"], config.temperature)
        self.assertAlmostEqual(report["history"][-1]["temperature"], config.final_temperature)
        self.assertTrue(all(level["raw_used_clusters"] > 1 for level in report["levels"]))
        for record in report["history"]:
            expected = config.se_weight * record["se_bits"] + config.link_weight * record["ce"]
            self.assertAlmostEqual(record["loss"], expected + record["assignment_regularization"], places=5)
        self.assertEqual([level["configured_clusters"] for level in report["levels"]], [2, 3, 5, 7])
        changed = text.copy()
        changed[9:] *= -10
        _, raw_changed, _ = fit_hierarchy(changed, graph, config, torch.device("cpu"))
        np.testing.assert_array_equal(raw_changed, raw)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            items = [f"asin{i}" for i in range(len(text))]
            stats = export_sids(root, items, levels, np.arange(9), report, raw_fine_to_coarse=raw)
            sids = json.loads((root / "Beauty.sem_ids").read_text())
            labels = json.loads((root / "graph_hierarchy_labels.json").read_text())
            self.assertEqual(len(labels["coarse_to_fine_graph_labels"]["level_1"]), 9)
            np.testing.assert_array_equal(labels["paper_fine_to_coarse_graph_labels"]["level_1"], raw[0])
            self.assertEqual(len(set(map(tuple, sids.values()))), len(items))
            self.assertEqual(stats["after_leaf"]["collision_rate"], 0)
            for sid in sids.values():
                self.assertEqual(len(sid), 5)
                self.assertTrue(all(0 <= x < size for x, size in zip(sid, stats["codebook_sizes"])))


if __name__ == "__main__":
    unittest.main()
