"""Improvement 1. Popularity correction and distinct-user confidence for the SE graph."""

import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "DeSE-SID"))

from beauty import TRAIN_HOLDOUT
from dese import structural_entropy
from experiment import experiment_parser, run_experiment
from hierarchy import _to_sparse_tensor


def user_support(sequences: dict[str, list[int]], n_items: int) -> sp.csr_matrix:
    """Count each user once per unordered, non-self training pair."""
    support = Counter()
    for sequence in sequences.values():
        train = sequence[:-TRAIN_HOLDOUT]
        pairs = {(min(a, b), max(a, b)) for a, b in zip(train, train[1:]) if a != b}
        support.update(pairs)
    if not support:
        raise ValueError("No non-self training pairs")
    row, col = zip(*support)
    upper = sp.csr_matrix((list(support.values()), (row, col)), shape=(n_items, n_items))
    return upper + upper.T


def corrected_graph(counts: sp.csr_matrix, support: sp.csr_matrix, alpha: float, tau: float) -> sp.csr_matrix:
    if not math.isfinite(alpha) or not math.isfinite(tau) or min(alpha, tau) < 0:
        raise ValueError("Expected finite nonnegative alpha and tau")
    weights = counts.astype(np.float64).log1p()
    degree = np.asarray(weights.sum(axis=1)).ravel()
    edges = weights.tocoo()
    users = np.asarray(support[edges.row, edges.col]).ravel()
    if not len(users) or (users <= 0).any():
        raise ValueError("Every training edge needs positive user support")
    edges.data *= users / (users + tau)
    edges.data /= (degree[edges.row] * degree[edges.col]) ** alpha
    # Preserve the baseline total behavioral mass relative to the semantic edges.
    edges.data *= counts.nnz / edges.data.sum()
    return edges.tocsr().astype(np.float32)


def make_objective(args, graph, directed, sequences, active, device):
    support = user_support(sequences, graph.shape[0])
    corrected = corrected_graph(graph, support, args.alpha, args.tau)
    weights = corrected[active][:, active]
    # Enhanced already includes binary behavior. Replace that term only for SE.
    delta = weights.copy()
    delta.data -= 1.0
    delta = _to_sparse_tensor(delta, device)

    def objective(enhanced, assignments):
        se_graph = (enhanced + delta).coalesce()
        return structural_entropy(se_graph, assignments), 0.0, {}

    return objective, {
        "alpha": args.alpha, "tau": args.tau, "normalization": "mean_one_on_behavior_edges",
        "support": "distinct_training_users", "behavior_edges": weights.nnz // 2,
        "min_weight": float(weights.data.min()), "max_weight": float(weights.data.max()),
    }


if __name__ == "__main__":
    parser = experiment_parser(__doc__, ROOT)
    parser.add_argument("--alpha", type=float, default=0.25, help="Log-count degree exponent")
    parser.add_argument("--tau", type=float, default=1.0, help="Distinct-user confidence smoothing")
    run_experiment(parser.parse_args(), "popularity_corrected_se", make_objective)
