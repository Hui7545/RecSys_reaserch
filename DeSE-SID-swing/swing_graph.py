"""Build weighted item graphs with the Swing scorer used by RecModel-Analysis."""

import math
from hashlib import sha256
from numbers import Integral
from pathlib import Path
from runpy import run_path

import numpy as np
from scipy.sparse import csr_matrix

from beauty import TRAIN_HOLDOUT


SWING_SOURCE = Path(__file__).resolve().parents[2] / "RecModel-Analysis/paper/ManCAR/probe.py"


def build_swing_graph(
    sequences: dict[str, list[int]],
    n_items: int,
    *,
    topk: int,
    min_score: float,
    reference_mass: float,
) -> tuple[csr_matrix, dict]:
    """Filter directed training scores, take the max union, and scale total edge weight.

    The input uses the Beauty cache's zero-based item order and full sequences.
    Reference mass and normalization use the sum of both triangles of the matrix.
    """
    if not isinstance(topk, Integral) or topk < 1:
        raise ValueError("Swing topk must be a positive integer")
    if not math.isfinite(min_score) or min_score < 0:
        raise ValueError("Swing min_score must be finite and nonnegative")
    if not math.isfinite(reference_mass) or reference_mass <= 0:
        raise ValueError("Swing reference_mass must be finite and positive")
    if not isinstance(n_items, Integral) or n_items < 1:
        raise ValueError("Swing n_items must be a positive integer")

    train = [sequence[:-TRAIN_HOLDOUT] for sequence in sequences.values()]
    if not any(train):
        raise ValueError("No Swing training events after holding out the last two interactions")
    if any(not isinstance(item, Integral) or not 0 <= item < n_items for seq in train for item in seq):
        raise ValueError("Swing training items must use the zero-based Beauty catalog order")

    # Run the existing scorer without importing another project's evaluation entry point.
    scorer = run_path(str(SWING_SOURCE), run_name="dese_sid_swing_probe")
    directed = scorer["swing"](train, n_items)
    directed.setdiag(0)
    directed.eliminate_zeros()
    raw_directed_edges = directed.nnz
    raw_directed_mass = float(directed.sum())
    directed.data[directed.data <= min_score] = 0
    directed.eliminate_zeros()
    if directed.nnz == 0:
        raise ValueError("Swing has no edges strictly above min_score on the training histories")

    rows = scorer["neighbors"](directed, topk)
    offsets = np.cumsum([0] + [len(row) for row in rows])
    destinations, scores = zip(*(pair for row in rows for pair in row))
    selected = csr_matrix((scores, destinations, offsets), shape=(n_items, n_items))
    graph = selected.maximum(selected.T).tocsr()
    graph.sort_indices()
    raw_mass = float(graph.sum())
    scale = reference_mass / raw_mass
    normalized = (graph * scale).astype(np.float32)
    if not np.isfinite(normalized.data).all() or (normalized.data <= 0).any():
        raise ValueError("Swing normalization produced non-finite or nonpositive edge weights")

    isolated = int((np.diff(graph.indptr) == 0).sum())
    normalized_mass = float(normalized.sum(dtype=np.float64))
    stats = {
        "source": str(SWING_SOURCE),
        "source_sha256": sha256(SWING_SOURCE.read_bytes()).hexdigest(),
        "alpha1": scorer["ALPHA1"],
        "alpha2": scorer["ALPHA2"],
        "beta": scorer["BETA"],
        "holdout_per_user": TRAIN_HOLDOUT,
        "train_interactions": sum(map(len, train)),
        "topk": int(topk),
        "min_score": float(min_score),
        "min_score_comparison": "strict_greater_than",
        "topk_tie_break": "ascending_item_id",
        "symmetry": "max_union_after_directed_filter",
        "weight_transform": "raw",
        "normalization": "scale_total_directed_weight_to_reference_mass",
        "reference_mass": float(reference_mass),
        "normalization_scale": float(scale),
        "raw_directed_edges": int(raw_directed_edges),
        "raw_directed_mass": raw_directed_mass,
        "above_threshold_directed_edges": int(directed.nnz),
        "selected_directed_edges": int(selected.nnz),
        "selected_directed_mass": float(selected.sum()),
        "symmetrized_directed_edges": int(graph.nnz),
        "undirected_edges": int(graph.nnz // 2),
        "graph_items": int(n_items - isolated),
        "isolated_items": isolated,
        "raw_undirected_mass": raw_mass / 2,
        "normalized_directed_mass": normalized_mass,
        "normalized_undirected_mass": normalized_mass / 2,
        "raw_undirected_weight_min": float(graph.data.min()),
        "raw_undirected_weight_median": float(np.median(graph.data)),
        "raw_undirected_weight_max": float(graph.data.max()),
        "normalized_undirected_weight_min": float(normalized.data.min()),
        "normalized_undirected_weight_max": float(normalized.data.max()),
    }
    return normalized, stats
