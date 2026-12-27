from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
from scipy.sparse import csr_matrix

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "DeSE-SID"))

from swing_graph import SWING_SOURCE, build_swing_graph, run_path


class SwingGraphTest(unittest.TestCase):
    def test_strict_threshold_topk_ties_and_max_union(self):
        raw = csr_matrix(np.array([
            [.99, .8, .8, .01, 0],
            [.5, 0, 0, 0, .9],
            [.4, 0, 0, 0, 0],
            [.01, 0, 0, 0, 0],
            [0, .99, 0, 0, 0],
        ]))
        scorer = run_path(str(SWING_SOURCE))
        with patch.dict(scorer, {"swing": lambda train, n_items: raw.copy()}), patch(
            "swing_graph.run_path", return_value=scorer
        ):
            graph, stats = build_swing_graph({"user": [0, 1, 2]}, 5, topk=1, min_score=.01, reference_mass=20)

        expected = np.array([
            [0, .8, .4, 0, 0],
            [.8, 0, 0, 0, .99],
            [.4, 0, 0, 0, 0],
            [0, 0, 0, 0, 0],
            [0, .99, 0, 0, 0],
        ])
        np.testing.assert_allclose(graph.toarray(), expected * (20 / expected.sum()), rtol=1e-7)
        self.assertEqual(graph.dtype, np.dtype(np.float32))
        self.assertEqual(stats["raw_directed_edges"], 8)
        self.assertEqual(stats["above_threshold_directed_edges"], 6)
        self.assertEqual(stats["selected_directed_edges"], 4)
        self.assertEqual(stats["undirected_edges"], 3)
        self.assertEqual(stats["isolated_items"], 1)
        self.assertAlmostEqual(stats["normalized_undirected_mass"], 10, places=6)

    def test_scoring_uses_only_training_prefix(self):
        sequences = {"a": [0, 0, 1, 3, 4], "b": [0, 1, 2, 4, 3], "c": [1, 2, 2, 0, 3]}
        changed = {user: sequence[:-2] + [4, 4] for user, sequence in sequences.items()}
        args = dict(topk=30, min_score=0, reference_mass=10)
        first, stats = build_swing_graph(sequences, 5, **args)
        second, _ = build_swing_graph(changed, 5, **args)
        self.assertEqual((first != second).nnz, 0)
        self.assertEqual(stats["train_interactions"], 9)
        self.assertEqual(stats["undirected_edges"], 2)
        self.assertEqual(stats["isolated_items"], 2)


if __name__ == "__main__":
    unittest.main()
