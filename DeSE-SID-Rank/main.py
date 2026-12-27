"""Optimize a capacity-limited entropy tree on session, sequence and text edges."""

import argparse
import json
from pathlib import Path

import numpy as np
import scipy.sparse as sp

from beauty_data import OUTPUT, REFERENCE, features, load_data, read
from hard_tree import build_tree
from export_sid import export_sids
from hierarchy import _level_gain, build_text_graph, build_training_graph


def make_graph(train, days, text):
    # Multiple lags distinguish within-session baskets from isolated transitions.
    blocks = []
    for seq, times in zip(train, days, strict=True):
        left, right = np.triu_indices(len(seq), 1)
        keep = right - left <= 5
        left, right = left[keep], right[keep]
        gap = times[right] - times[left]
        weight = (0.4 + 0.6 * np.exp(-gap / 14.0)) / (right - left)
        blocks.append((seq[left], seq[right], weight))
    src, dst, weights = [np.concatenate(values) for values in zip(*blocks)]
    pairs = sp.csr_matrix((weights, (src, dst)), shape=(len(text), len(text)))
    edges = (pairs + pairs.T).tocoo()
    degree = np.bincount(edges.row, weights=edges.data, minlength=len(text))
    edges.data = np.log1p(edges.data) / (degree[edges.row] * degree[edges.col]) ** 0.18
    graph = edges.tocsr()
    graph /= graph.sum()
    semantic, _ = build_text_graph(text, 4)
    semantic /= semantic.sum()
    return (graph + 0.18 * semantic).tocsr()


def tree_stats(graph, levels):
    edges = graph.tocoo()
    degree = np.asarray(graph.sum(axis=1)).ravel().astype(float)
    p = degree[degree > 0] / degree.sum()
    entropy = float(-p @ np.log2(p))
    parent = np.zeros(len(degree), dtype=int)
    rows = []
    for labels in levels:
        gain = _level_gain(edges, degree, parent, labels)
        entropy -= gain
        same = labels[edges.row] == labels[edges.col]
        rows.append({"entropy_bits": entropy, "gain_bits": gain,
                     "retention": float(edges.data[same].sum() / degree.sum())})
        parent = labels
    return rows


def leaf_ranks(buckets, frequency):
    """Rank by training popularity within each bucket, breaking ties in catalog order."""
    order = np.argsort(-frequency, kind="stable")
    rank = np.zeros(len(buckets), dtype=np.int64)
    next_rank = np.zeros(int(buckets.max()) + 1, dtype=np.int64)
    for item in order:
        bucket = buckets[item]
        rank[item] = next_rank[bucket]
        next_rank[bucket] += 1
    return rank


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    args = parser.parse_args()
    if (args.output_dir / "training.json").exists() or (args.output_dir / "tiger").exists():
        parser.error("Choose a new output directory for a fresh run")
    items, users, sequences, days = load_data()
    text = features()
    reference = read(REFERENCE / "training.json")
    counts, split = build_training_graph(dict(zip(users, sequences)), len(items))
    if split != reference["split"] or list(text.shape) != reference["embedding_shape"]:
        raise ValueError("Unexpected Beauty split or text features")
    train = [seq[:-2] for seq in sequences]
    graph = make_graph(train, [times[:-2] for times in days], text)
    levels = build_tree(graph, text)
    stats = {
        "method": "capacity_limited_session_entropy", "encoder": reference["encoder"],
        "dataset": reference["dataset"], "split": split, "embedding_shape": list(text.shape),
        "seed": 42, "objective_graph": tree_stats(graph, levels),
        "adjacent_graph": tree_stats(counts, levels), "leaf_order": "descending_training_frequency",
    }
    # Give each rank a consistent meaning across buckets. Preserve catalog order in all exports.
    freq = np.bincount(np.concatenate(train), minlength=len(items))
    rank = leaf_ranks(levels[-1], freq)
    sid = export_sids(args.output_dir, items, levels, np.arange(len(items)), stats, leaf_ranks=rank)
    if sum(sid["codebook_sizes"]) > 1535:
        raise ValueError("SID widths exceed the original T5 vocabulary")
    sp.save_npz(args.output_dir / "graph.npz", graph)
    print(json.dumps({"widths": sid["codebook_sizes"], "adjacent": stats["adjacent_graph"]}))


if __name__ == "__main__":
    main()
