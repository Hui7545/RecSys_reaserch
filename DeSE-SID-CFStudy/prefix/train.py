"""Optimize hard SID prefixes using cross-fitted next-item distributions on Beauty."""

import argparse
import sys
from pathlib import Path

import numpy as np
from scipy import sparse

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PREDICTIVE = ROOT / "DeSE-SID-Predictive"
sys.path.insert(0, str(ROOT / "DeSE-SID-Rank"))
from beauty_data import CACHE, REFERENCE, digest, features, load_data, read
from export_sid import export_sids
from hierarchy import build_training_graph
from prior import MAX_HISTORY, _transition_graph, build_prior
from provenance import write_json
from ranking import profile, top_items

# The Predictive optimizer checks full-tree entropy independently of local gains.
sys.path.insert(0, str(PREDICTIVE))
from objective import entropy
from optimize import refine_layer


PRIOR = dict(smoothing=50.0, recency=0.6, max_lag=16, decay=0.5, reverse_weight=0.35)
SEED = 42
FOLDS = 3
TOP_K = 20
MIX = 0.25
ROUNDS = 5
TRIALS = 8


def evidence(prior, histories):
    """Retain the direct part of the history mixture, without its popularity backoff."""
    n_items = len(prior.catalog_mass)
    recent = profile(histories, n_items, PRIOR["recency"])
    scores = (recent @ prior.direct).toarray()
    scores /= np.asarray(recent.sum(axis=1))
    scores[recent.nonzero()] = 0.0
    best = top_items(scores, TOP_K)
    values = np.take_along_axis(scores, best, axis=1)
    rows, col = np.nonzero(values)
    return sparse.csr_matrix((values[rows, col].astype(np.float64), (rows, best[rows, col])),
                             shape=(len(histories), n_items))


def teacher_folds(train, n_items):
    """Predict each training history using only users in the other two folds."""
    rng = np.random.default_rng(SEED)
    folds = np.empty(len(train), dtype=np.int8)
    folds[rng.permutation(len(train))] = np.arange(len(train)) % FOLDS
    for fold in range(FOLDS):
        fit = [train[u] for u in np.flatnonzero(folds != fold)]
        prior = build_prior(fit, np.zeros((n_items, 5), dtype=int), depth=0, **PRIOR)
        histories, targets = [], []
        for user in np.flatnonzero(folds == fold):
            seq = train[user]
            for step in range(1, len(seq)):
                histories.append(seq[max(0, step - MAX_HISTORY):step])
                targets.append(seq[step])
        y = np.asarray(targets)
        rows = np.arange(len(y))
        teacher = sparse.vstack([evidence(prior, histories[start:start + 256])
                                 for start in range(0, len(y), 256)], format="csr")
        assignment = rng.permutation(len(y))
        source = np.empty_like(assignment)
        source[assignment] = np.roll(assignment, 1)
        shuffled = teacher[source]
        np.testing.assert_allclose(teacher.sum(axis=0), shuffled.sum(axis=0), rtol=1e-12, atol=1e-12)
        if (source == rows).any() or (teacher.sum(axis=1) > 1.00001).any():
            raise ValueError("Unexpected teacher mass or shuffle")
        stats = {"fold": fold, "queries": len(y), "fit_users": len(fit),
                 "mean_top20_direct_mass": float(teacher.sum() / len(y))}
        for name, distribution in (("teacher", teacher), ("shuffled", shuffled)):
            stats[name + "_target_coverage"] = float((np.asarray(distribution[rows, y]) > 0).mean())
        yield y, teacher, shuffled, prior.catalog_mass, stats


def paired_graphs(train, n_items):
    """Pair each target with teacher alternatives. Shuffle whole rows within each fold."""
    graphs = {name: sparse.csr_matrix((n_items, n_items)) for name in ("teacher", "shuffled")}
    diagnostics = []
    for y, teacher, shuffled, _, stats in teacher_folds(train, n_items):
        labels = sparse.csr_matrix((np.ones(len(y)), (y, np.arange(len(y)))), shape=(n_items, len(y)))
        graphs["teacher"] += labels @ teacher
        graphs["shuffled"] += labels @ shuffled
        diagnostics.append(stats)
        print(stats, flush=True)
    if sum(f["queries"] for f in diagnostics) != sum(len(s) - 1 for s in train):
        raise ValueError("Lost a training history")
    for name, graph in graphs.items():
        graphs[name] = symmetric(graph)
    return graphs, diagnostics


def symmetric(graph):
    result = (graph + graph.T).tocsr()
    result.setdiag(0)
    result.eliminate_zeros()
    return result


def optimize(initial, graph, folds):
    """Use the original five-round discrete SE optimizer with fixed proposal budget."""
    rng = np.random.default_rng(SEED)
    codes = initial.copy()
    trajectory = [{"entropy_bits": entropy(codes, graph)}]
    for epoch in range(1, ROUNDS + 1):
        moves = []
        predicted = trajectory[-1]["entropy_bits"]
        for depth in (3, 2, 1, 0):
            swaps, gain = refine_layer(codes, depth, graph, folds, 4.0, 0.0, rng, TRIALS)
            predicted -= gain
            moves.append({"depth": depth + 1, "swaps": swaps, "gain_bits": gain})
        actual = entropy(codes, graph)
        np.testing.assert_allclose(actual, predicted, rtol=0, atol=1e-9)
        np.testing.assert_array_equal(np.bincount(codes[:, -1]), np.bincount(initial[:, -1]))
        trajectory.append({"epoch": epoch, "moves": moves, "entropy_bits": actual})
    return codes, trajectory


def report(codes, adjacent, alternatives, text):
    edges = alternatives.tocoo()
    shared = [(edges.data[labels[edges.row] == labels[edges.col]].sum() / edges.data.sum()).item()
              for labels in codes.T]
    bucket = codes[:, -1]
    sizes = np.bincount(bucket)[bucket]
    matrix = text.astype(np.float64)
    matrix /= np.linalg.norm(matrix, axis=1, keepdims=True)
    sums = np.zeros((bucket.max() + 1, matrix.shape[1]))
    np.add.at(sums, bucket, matrix)
    similarity = np.einsum("ij,ij->i", matrix, sums[bucket]) - 1.0
    mask = sizes > 1
    return {"adjacent_entropy_bits": entropy(codes, adjacent),
            "true_teacher_retention_by_depth": shared,
            "mean_bucket_text_cosine": float((similarity[mask] / (sizes[mask] - 1)).mean())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "outputs/Beauty")
    out = parser.parse_args().output
    items, users, sequences, _ = load_data()
    training = read(REFERENCE / "training.json")
    adjacent, split, directed = build_training_graph(dict(zip(users, sequences)), len(items), return_directed=True)
    if split != training["split"]:
        raise ValueError("Unexpected Beauty split")
    train = [seq[:-2] for seq in sequences]
    text = features()
    table = read(REFERENCE / "Beauty.sem_ids")
    initial = np.array([table[item][:4] for item in items])
    adjacent = adjacent.astype(np.float64)
    warm = np.flatnonzero(adjacent.getnnz(axis=1))
    graphs, folds = paired_graphs(train, len(items))
    # Control with the same distance kernel but no history-conditioned teacher.
    graphs["window"] = symmetric(_transition_graph(train, len(items), PRIOR["max_lag"], PRIOR["decay"],
                                                  PRIOR["reverse_weight"]).astype(np.float64))
    metadata = {key: training[key] for key in ("dataset", "encoder", "split", "embedding_shape")}
    metadata.update(seed=SEED, prior=PRIOR, top_k=TOP_K, max_history=MAX_HISTORY,
                    rounds=ROUNDS, trials=TRIALS, crossfit=folds, leaf_order="catalog_index",
                    initial_sha256=digest(REFERENCE / "Beauty.sem_ids"),
                    data_sha256=digest(CACHE / "Beauty.inter.json"))
    results = {"original": report(initial, adjacent, graphs["teacher"], text)}
    # The SE-only branch ignores the directed tables, which are required by
    # the existing optimizer's joint SE and predictive-loss interface.
    directed_tables = (directed.astype(np.float64), sparse.csr_matrix(adjacent.shape))
    for name, auxiliary in [("se", None), *graphs.items()]:
        mix = 0.0 if auxiliary is None else MIX
        graph = adjacent if auxiliary is None else (
            (1 - mix) * adjacent + mix * (adjacent.sum() / auxiliary.sum()) * auxiliary)
        if (graph != graph.T).nnz or graph.diagonal().any():
            raise ValueError("Expected symmetric graph without self-loops")
        np.testing.assert_array_equal(np.flatnonzero(graph.getnnz(axis=1)), warm)
        codes, trajectory = optimize(initial, graph, directed_tables)
        results[name] = report(codes, adjacent, graphs["teacher"], text)
        print(name, results[name], flush=True)
        if auxiliary is None:
            prior_run = read(PREDICTIVE / "outputs/Beauty/se/seed-42/Beauty.sem_ids")
            np.testing.assert_array_equal(codes, [prior_run[item][:4] for item in items])
        info = {**metadata, "method": name, "mix": mix, "history": trajectory,
                "auxiliary_edges": 0 if auxiliary is None else auxiliary.nnz // 2, **results[name]}
        stats = export_sids(out / name, items, list(codes.T), warm, info)
        if stats["codebook_sizes"] != [6, 36, 216, 1222, 46] or stats["after_leaf"]["collision_rate"]:
            raise ValueError("Changed SID budget or produced a collision")
        saved = read(out / name / "Beauty.sem_ids")
        np.testing.assert_array_equal(codes, [saved[item][:4] for item in items])
        results[name]["sid_sha256"] = digest(out / name / "Beauty.sem_ids")
    write_json(out / "summary.json", {**metadata, "mix": MIX, "metrics": results})


if __name__ == "__main__":
    main()
