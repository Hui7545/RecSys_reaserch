"""Optimize true-prefix log lift for individual histories alongside hard graph entropy."""

import argparse
from pathlib import Path
from typing import NamedTuple

import numpy as np
from numba import njit
from scipy import sparse

from train import (FOLDS, HERE, PRIOR, REFERENCE, ROUNDS, SEED, TOP_K, TRIALS, build_training_graph,
                   digest, entropy, evidence, export_sids, load_data, read, refine_layer, teacher_folds,
                   write_json)
from optimize import group_gain, layer_data
from prior import MAX_HISTORY, build_prior


STRENGTH = 0.25
DEPTHS = (3, 4)


class Queries(NamedTuple):
    target: np.ndarray
    fold: np.ndarray
    popularity: np.ndarray
    direct: sparse.csr_matrix


def training_queries(train, n_items):
    folds = list(teacher_folds(train, n_items))
    y = np.concatenate([row[0] for row in folds])
    index = np.repeat(np.arange(len(folds)), [len(row[0]) for row in folds])
    mass = np.stack([row[3] for row in folds]).astype(np.float64)
    mass /= mass.sum(axis=1, keepdims=True)
    return {name: Queries(y, index, mass, sparse.vstack([row[k] for row in folds], format="csr"))
            for k, name in ((1, "query"), (2, "query_shuffled"))}


def held_out_queries(train, sequences, n_items, end):
    prior = build_prior(train, np.zeros((n_items, 5)), depth=0, **PRIOR)
    histories = [seq[:end][-MAX_HISTORY:] for seq in sequences]
    y = np.array([seq[end] for seq in sequences])
    mass = prior.catalog_mass[None, :].astype(np.float64)
    mass /= mass.sum()
    direct = sparse.vstack([evidence(prior, histories[i:i + 256]) for i in range(0, len(y), 256)], format="csr")
    return Queries(y, np.zeros(len(y), dtype=np.int64), mass, direct)


def prefix_lift(codes, queries):
    """Full recomputation from the item memberships, independent of local changes."""
    y, fold, popularity, direct = queries
    rows = np.repeat(np.arange(len(y)), np.diff(direct.indptr))
    backoff = 1.0 - np.asarray(direct.sum(axis=1)).ravel()
    if backoff.min() <= 0:
        raise ValueError("Each query needs a positive backoff probability")
    values = []
    for depth in DEPTHS:
        bucket = codes[:, depth - 1]
        mass = np.array([np.bincount(bucket, weights=weights) for weights in popularity])
        same = bucket[direct.indices] == bucket[y[rows]]
        supported = np.bincount(rows[same], weights=direct.data[same], minlength=len(y))
        values.append(np.log2(backoff + supported / mass[fold, bucket[y]]))
    return np.stack(values, axis=1)


class QueryLayer(NamedTuple):
    child_mass: np.ndarray
    event_ptr: np.ndarray
    by_target_child: np.ndarray
    fold: np.ndarray
    backoff: np.ndarray
    candidate_ptr: np.ndarray
    candidate_child: np.ndarray
    weight: np.ndarray


def make_layer(index, queries):
    y, fold, popularity, direct = queries
    mass = np.column_stack([np.bincount(index, weights=weights) for weights in popularity])
    child = index[y]
    event_ptr = np.r_[0, np.cumsum(np.bincount(child, minlength=len(mass)))]
    backoff = 1.0 - np.asarray(direct.sum(axis=1)).ravel()
    return QueryLayer(mass, event_ptr, np.argsort(child, kind="stable"), fold, backoff,
                      direct.indptr, index[direct.indices], direct.data)


@njit
def gain(layer, queries, children, parent, strength, selected, context):
    # The base term is exactly the existing sibling SE gain. The query term
    # visits only events whose target is inside the proposed group.
    compression = group_gain(layer, children, parent, 4.0, 0.0, selected, context)
    mass = np.zeros(queries.child_mass.shape[1])
    for child in children:
        selected[child] = True
        for f in range(len(mass)):
            mass[f] += queries.child_mass[child, f]
    lift = 0.0
    for child in children:
        for position in range(queries.event_ptr[child], queries.event_ptr[child + 1]):
            event = queries.by_target_child[position]
            supported = 0.0
            for pos in range(queries.candidate_ptr[event], queries.candidate_ptr[event + 1]):
                if selected[queries.candidate_child[pos]]:
                    supported += queries.weight[pos]
            lift += np.log2(queries.backoff[event] + supported / mass[queries.fold[event]])
    for child in children:
        selected[child] = False
    return compression + strength * lift / len(queries.fold)


@njit
def exchange(layer, queries, labels, parents, candidates, strength):
    order = np.argsort(labels, kind="mergesort")
    starts = np.zeros(labels.max() + 2, dtype=np.int64)
    starts[1:] = np.cumsum(np.bincount(labels))
    position = np.empty_like(order)
    position[order] = np.arange(len(order))
    selected = np.zeros(len(labels), dtype=np.bool_)
    context = np.empty((0, 2))  # Unused by group_gain when the old NLL coefficient is zero.
    scores = np.zeros(len(starts) - 1)
    for label in range(len(scores)):
        members = order[starts[label]:starts[label + 1]]
        if len(members):
            scores[label] = gain(layer, queries, members, parents[members[0]], strength, selected, context)
    swaps, improvement = 0, 0.0
    for i, j in candidates:
        left, right = labels[i], labels[j]
        if left == right:
            continue
        a, b = position[i], position[j]
        order[a], order[b] = j, i
        first = order[starts[left]:starts[left + 1]]
        second = order[starts[right]:starts[right + 1]]
        left_gain = gain(layer, queries, first, parents[i], strength, selected, context)
        right_gain = gain(layer, queries, second, parents[j], strength, selected, context)
        delta = left_gain + right_gain - (scores[left] + scores[right])
        if delta > 1e-12:
            labels[i], labels[j] = right, left
            position[i], position[j] = b, a
            scores[left], scores[right] = left_gain, right_gain
            improvement += delta
            swaps += 1
        else:
            order[a], order[b] = i, j
    return swaps, improvement


def update(codes, depth, graph, tables, queries, rng, strength):
    if depth + 1 not in DEPTHS:
        return refine_layer(codes, depth, graph, tables, 4.0, 0.0, rng, TRIALS)
    index, labels, parents, layer = layer_data(codes, depth, graph, tables)
    query_layer = make_layer(index, queries)
    # Identical candidate order and active-item restriction to Predictive's refine_layer.
    active = np.flatnonzero(layer.volume > 0)
    by_parent = active[np.argsort(parents[active], kind="stable")]
    lengths = np.bincount(parents[active])
    ends = np.cumsum(lengths)
    starts = ends - lengths
    source = np.repeat(active, TRIALS)
    group = parents[source]
    partner = by_parent[rng.integers(starts[group], ends[group])]
    candidates = np.column_stack((source, partner))
    rng.shuffle(candidates)
    swaps, improvement = exchange(layer, query_layer, labels, parents, candidates, strength)
    codes[:, depth] = labels[index]
    return swaps, improvement


def fit(initial, graph, tables, queries, strength):
    codes = initial.copy()
    rng = np.random.default_rng(SEED)
    trajectory = []
    for epoch in range(ROUNDS + 1):
        moves = []
        if epoch:
            for depth in (3, 2, 1, 0):
                swaps, reduction = update(codes, depth, graph, tables, queries, rng, strength)
                moves.append({"depth": depth + 1, "swaps": swaps, "gain_bits": reduction})
        lift = prefix_lift(codes, queries).mean(axis=0)
        se = entropy(codes, graph)
        loss = float(se - strength * lift.sum())
        if epoch:
            expected = trajectory[-1]["loss"] - sum(row["gain_bits"] for row in moves)
            np.testing.assert_allclose(expected, loss, atol=1e-9, rtol=0)
            np.testing.assert_array_equal(np.bincount(codes[:, -1]), np.bincount(initial[:, -1]))
        trajectory.append({"epoch": epoch, "moves": moves, "entropy_bits": se,
                           "prefix_lift_bits": lift.tolist(), "loss": loss})
        print(f"Epoch {epoch}: entropy={se:.6f}, lift={lift}, loss={loss:.6f}", flush=True)
    return codes, trajectory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "outputs/Beauty")
    out = parser.parse_args().output
    items, users, sequences, _ = load_data()
    table = read(REFERENCE / "Beauty.sem_ids")
    initial = np.array([table[item][:4] for item in items])
    train = [row[:-2] for row in sequences]
    graph, split, directed = build_training_graph(dict(zip(users, sequences)), len(items), return_directed=True)
    graph = graph.astype(np.float64)
    tables = (directed.astype(np.float64), sparse.csr_matrix(graph.shape))
    warm = np.flatnonzero(graph.getnnz(axis=1))
    base = read(REFERENCE / "training.json")
    if split != base["split"]:
        raise ValueError("Unexpected training split")
    training = training_queries(train, len(items))
    metadata = {k: base[k] for k in ("dataset", "encoder", "embedding_shape", "split")}
    metadata.update(seed=SEED, prior=PRIOR, folds=FOLDS, queries=len(training["query"].target),
                    top_k=TOP_K, max_history=MAX_HISTORY, rounds=ROUNDS, trials=TRIALS, depths=list(DEPTHS),
                    leaf_order="catalog_index", initial_sha256=digest(REFERENCE / "Beauty.sem_ids"))
    codes = {"original": initial}
    checksums = {}
    for name, teacher in (("se", training["query"]), *training.items()):
        strength = 0.0 if name == "se" else STRENGTH
        print(name, strength, flush=True)
        codes[name], trajectory = fit(initial, graph, tables, teacher, strength)
        if name == "se":
            se_table = read(HERE.parents[1] / "DeSE-SID-Predictive/outputs/Beauty/se/seed-42/Beauty.sem_ids")
            np.testing.assert_array_equal(codes[name], [se_table[item][:4] for item in items])
            continue
        info = {**metadata, "method": name, "lambda": strength, "history": trajectory}
        stats = export_sids(out / name, items, list(codes[name].T), warm, info)
        if stats["codebook_sizes"] != [6, 36, 216, 1222, 46] or stats["after_leaf"]["collision_rate"]:
            raise ValueError("Unexpected widths or collisions")
        checksums[name] = digest(out / name / "Beauty.sem_ids")
    report = {**metadata, "lambda": STRENGTH, "sid_sha256": checksums}
    for split, end in (("val", -2), ("test", -1)):
        held = held_out_queries(train, sequences, len(items), end)
        lifts = {name: prefix_lift(code, held) for name, code in codes.items()}
        report[split] = {}
        for name, values in lifts.items():
            change = values - lifts["se"]
            diff = change.mean(axis=0)
            margin = 1.96 * change.std(axis=0, ddof=1) / np.sqrt(len(change))
            report[split][name] = {"mean_bits": values.mean(axis=0).tolist(),
                                   "delta_vs_se_bits": diff.tolist(),
                                   "ci95_vs_se": np.stack((diff - margin, diff + margin), axis=1).tolist()}
        print(split, report[split], flush=True)
    write_json(out / "query_results.json", report)


if __name__ == "__main__":
    main()
