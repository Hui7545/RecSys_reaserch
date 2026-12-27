"""Fit hard SE, two real-edge variants, and the degree-preserving edge control."""

from pathlib import Path
import sys

import numpy as np

STUDY = Path(__file__).resolve().parents[1]
WORKSPACE = STUDY.parent
sys.path.insert(0, str(WORKSPACE / "DeSE-SID-Rank"))
from hard_tree import build_tree

sys.path.insert(0, str(STUDY))
from chains.build import (ROUNDS, STRENGTH, UNIFORM_TRIALS, edge_metrics, entropy, improve, slots_for,
                          verify)
from roles.build import SEED, SWAP_TRIALS_PER_EVENT, path_order, rewire


NAMES = ("se", "reverse", "joint", "rewired")


def orders(bucket, directed):
    order_seed, switch_seed = np.random.SeedSequence(SEED).spawn(2)
    tie = np.random.default_rng(order_seed).permutation(len(bucket))
    rng = np.random.default_rng(switch_seed)
    reverse, switched = np.empty_like(bucket), np.empty_like(bucket)
    diagnostics = dict(proposed=0, accepted=0, original_events=0, shared_events=0,
                       buckets_with_edges=0, buckets_changed=0)
    for b in np.unique(bucket):
        ids = np.flatnonzero(bucket == b)
        counts = directed[ids][:, ids].toarray()
        null, proposed, accepted = rewire(counts, rng)
        diagnostics["proposed"] += proposed
        diagnostics["accepted"] += accepted
        diagnostics["original_events"] += int(counts.sum())
        diagnostics["shared_events"] += int(np.minimum(counts, null).sum())
        diagnostics["buckets_with_edges"] += int(counts.any())
        diagnostics["buckets_changed"] += int((counts != null).any())
        for ranks, edges in ((reverse, counts), (switched, null)):
            order = path_order(edges, tie[ids])[::-1]
            ranks[ids[order]] = np.arange(len(ids))
    diagnostics["weighted_overlap"] = diagnostics["shared_events"] / diagnostics["original_events"]
    return reverse, switched, diagnostics


def test_rule(codes, test):
    source, target = test.pair
    source_code, target_code = codes[source], codes[target]
    same_parent = source_code[:, 2] == target_code[:, 2]
    same_bucket = source_code[:, 3] == target_code[:, 3]
    minus1 = same_bucket & (target_code[:, 4] == source_code[:, 4] - 1)
    plus1 = same_bucket & (target_code[:, 4] == source_code[:, 4] + 1)
    values = {}
    for name, match in (("same_parent", same_parent), ("same_bucket", same_bucket),
                        ("minus1", minus1), ("plus1", plus1)):
        target_matches = np.zeros(len(test.targets), dtype=bool)
        np.logical_or.at(target_matches, test.pair_owner, match)
        values[name] = target_matches
    return values


def fit(split):
    directed = split.directed
    graph = (directed + directed.T).tocsr()
    graph.sort_indices()
    active = graph.getnnz(axis=1) > 0
    prefixes = np.column_stack(build_tree(graph, split.embedding, seed=SEED))
    bucket = prefixes[:, 3]
    order = np.argsort(bucket, kind="stable")
    sizes = np.bincount(bucket)
    starts = np.repeat(np.r_[0, sizes.cumsum()[:-1]], sizes)
    leaves = np.empty(len(bucket), dtype=np.int64)
    leaves[order] = np.arange(len(bucket)) - starts
    initial = np.column_stack((prefixes, leaves))
    reverse, rewired, switch = orders(bucket, directed)
    reverse = np.column_stack((prefixes, reverse))
    rewired = np.column_stack((prefixes, rewired))
    at, trace = improve(initial, reverse, graph, directed, active)
    joint = initial[slots_for(initial)][np.argsort(at)]
    verify(joint, initial, active)
    books = dict(zip(NAMES, (initial, reverse, joint, rewired), strict=True))
    for name, codes in books.items():
        np.testing.assert_array_equal(codes[slots_for(codes)], initial[slots_for(initial)])
        if name != "joint":
            np.testing.assert_array_equal(codes[:, :4], initial[:, :4])
        if len(np.unique(codes, axis=0)) != len(bucket):
            raise ValueError(f"SID collision in {name}")

    edges = directed.tocoo()
    stats = {name: {"entropy_bits": entropy(codes[:, :4], graph),
                    "changed_buckets": int((codes[:, 3] != bucket).sum()),
                    "changed_leaves": int((codes[:, 4] != leaves).sum()),
                    "train_edge_counts": edge_metrics(codes, edges.row, edges.col, edges.data)}
             for name, codes in books.items()}
    return books, {"books": stats, "joint_trace": trace, "rewire": switch,
                   "widths": (initial.max(axis=0) + 1).tolist(), "tree_seed": SEED,
                   "rule_coefficient": STRENGTH, "joint_rounds": ROUNDS,
                   "joint_uniform_trials_per_active_item": UNIFORM_TRIALS,
                   "rewire_proposals_per_event": SWAP_TRIALS_PER_EVENT}
