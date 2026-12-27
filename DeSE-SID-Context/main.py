"""Improvement 2. Optimize three separate entropies on one shared SID tree."""

import math
import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "DeSE-SID"))

from dese import structural_entropy
from experiment import experiment_parser, run_experiment
from hierarchy import _to_sparse_tensor


def context_graph(directed: sp.csr_matrix) -> sp.csr_matrix:
    """Join targets sharing the same source, weighted by inverse source frequency."""
    counts = directed.astype(np.float64)
    outgoing = np.asarray(counts.sum(axis=1)).ravel()
    inverse = np.divide(1.0, outgoing, out=np.zeros_like(outgoing), where=outgoing > 0)
    context = (counts.T @ counts.multiply(inverse[:, None])).tocsr()
    context.setdiag(0)
    context.eliminate_zeros()
    context.sort_indices()
    if not context.nnz:
        raise ValueError("The training graph contains no distinct targets sharing a source")
    return context.astype(np.float32)


def make_objective(args, graph, directed, sequences, active, device):
    weights = args.weights
    if any(not math.isfinite(w) or w < 0 for w in weights) or not math.isclose(sum(weights), 1.0):
        raise ValueError("Use three nonnegative weights summing to one")
    behavior = graph[active][:, active]
    binary = behavior.copy()
    binary.data.fill(1.0)
    binary = _to_sparse_tensor(binary, device)
    transition = _to_sparse_tensor(behavior, device)
    context = context_graph(directed[active][:, active])
    shared = _to_sparse_tensor(context, device)

    def objective(enhanced, assignments):
        # Recover the SLL kNN graph, including semantic edges also present in behavior.
        # Its global multiplier cancels in SE. Preserve the stochastic SLL of this step.
        semantic = (enhanced - binary).coalesce()
        present = semantic.values() > 0
        semantic = torch.sparse_coo_tensor(
            semantic.indices()[:, present], semantic.values()[present], semantic.shape, is_coalesced=True,
        )
        if not semantic._nnz():
            raise ValueError("The semantic relation needs a positive SLL weight and nonzero neighbors")
        se = torch.stack([structural_entropy(relation, assignments) for relation in (semantic, transition, shared)])
        return se @ se.new_tensor(weights), 0.0, {"relation_se_bits": se.tolist()}

    return objective, {
        "relation_order": ["semantic_knn", "undirected_transition_counts", "shared_previous_item"],
        "weights": list(weights), "directed_pairs": directed.nnz, "directed_weight": int(directed.sum()),
        "context_edges": context.nnz // 2, "context_isolates": int((context.getnnz(axis=1) == 0).sum()),
    }


if __name__ == "__main__":
    parser = experiment_parser(__doc__, ROOT)
    parser.add_argument("--weights", type=float, nargs=3, default=(0.2, 0.5, 0.3),
                        metavar=("SEMANTIC", "TRANSITION", "CONTEXT"), help="Relative entropy weights")
    run_experiment(parser.parse_args(), "multi_relation_context_se", make_objective)
