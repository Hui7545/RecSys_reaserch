"""Fit Beauty codebooks and select the loss weight using validation queries only."""

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from beauty_data import CACHE, ROOT, RUNS, history_folds, load, load_codes
from objective import behavior_graph, cross_fit, entropy, path_bits
from optimize import refine_layer
from probe import evaluate

sys.path.append(str(ROOT / "DeSE-SID"))
from export_sid import export_sids


OUT = Path(__file__).resolve().parent / "outputs/Beauty"
SEEDS = (42, 43, 44)
WEIGHTS = (0.0, 0.25, 1.0, 4.0, 16.0)
SMOOTHING = (0.5, 1, 2, 4, 8, 16, 30, 50)
PROBE_ALPHA = 30.0
ROUNDS = 5
TRIALS = 8
GRAPH_CONTROLS = {"mix25": 0.25, "mix50": 0.5, "mix75": 0.75, "window": 1.0}


def save_json(path, data):
    temp = path.with_suffix(".part.json")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def candidate_name(scope, seed, strength):
    return f"{scope}-seed-{seed}-lambda-{strength:g}"


def export(directory, codes, items, graph, metadata):
    reference = json.loads((RUNS["base"] / "training.json").read_text())
    report = {k: reference[k] for k in ("dataset", "split", "encoder", "embedding_shape")}
    report.update(metadata)
    method = "cross_fitted_predictive_structural_entropy" if metadata["lambda"] else "hard_structural_entropy"
    report.update({"method": method, "init": "base", "user_split_seed": 2026,
                   "max_lag": 5 if metadata["scope"] == "history" else 1, "leaf_order": "catalog_index"})
    active = np.flatnonzero(graph.getnnz(axis=1))
    stats = export_sids(directory, items, list(codes.T), active, report)
    saved = json.loads((directory / "Beauty.sem_ids").read_text())
    full = np.array([saved[item] for item in items])
    np.testing.assert_array_equal(full[:, :4], codes)
    if len(np.unique(full, axis=0)) != len(items) or stats["after_leaf"]["collision_rate"]:
        raise ValueError("The five-token codebook must be bijective")


def train_scores(codes, graph, folds, alpha, strength):
    se = entropy(codes, graph)
    nll, flat = cross_fit(codes, folds, alpha)
    return {"entropy": se, "cross_fit_nll": nll, "cross_fit_flat": flat,
            "loss": se + strength * (nll - flat)}


def validation_scores(codes, counts, validation, alpha):
    x, y = validation[:, :2].T
    steps, _ = path_bits(codes, counts, x, y, alpha)
    independent = evaluate(codes, counts, x, y, PROBE_ALPHA)
    return {"nll": float(steps.sum(axis=1).mean()), "step_bits": steps.mean(axis=0).tolist(),
            "backoff_nll": float(independent["item_nll_bits"].mean()),
            "prefix_gain": independent["prefix_gain_bits"].mean(axis=0).tolist()}


def fit(codes, graph, folds, seed, alpha, strength, depths):
    rng = np.random.default_rng(seed)
    codes = codes.copy()
    history = [train_scores(codes, graph, folds, alpha, strength)]
    initial_buckets = np.bincount(codes[:, -1])
    for epoch in range(1, ROUNDS + 1):
        moves = {}
        expected = history[-1]["loss"]
        for depth in depths:
            swaps, gain = refine_layer(codes, depth, graph, folds, alpha, strength, rng, TRIALS)
            moves[str(depth + 1)] = {"swaps": swaps, "gain": gain}
            expected -= gain
        scores = train_scores(codes, graph, folds, alpha, strength)
        np.testing.assert_allclose(scores["loss"], expected, rtol=0, atol=1e-9)
        np.testing.assert_array_equal(np.bincount(codes[:, -1]), initial_buckets)
        history.append({"epoch": epoch, "moves": moves, **scores})
    return codes, history


def run_candidate(job):
    directory, scope, seed, alpha, strength = job
    _, folds, validation, _ = load()
    initial = load_codes("base", seed)
    depths = (3,) if scope == "fine" else (3, 2, 1, 0)
    graph = behavior_graph(sum(folds))
    objective_folds = folds
    if scope == "history" or scope in GRAPH_CONTROLS:
        sequences = json.loads((CACHE / "Beauty.inter.json").read_text())
        objective_folds = history_folds(sequences, len(initial))
        for original, expanded in zip(folds, objective_folds, strict=True):
            np.testing.assert_allclose(original.sum(axis=0), expanded.sum(axis=0), rtol=1e-12)
        if scope in GRAPH_CONTROLS:
            weight = GRAPH_CONTROLS[scope]
            graph = behavior_graph((1 - weight) * sum(folds) + weight * sum(objective_folds))
    codes, history = fit(initial, graph, objective_folds, seed, alpha, strength, depths)
    valid = validation_scores(codes, sum(folds), validation, alpha)
    name = candidate_name(scope, seed, strength)
    result = {"name": name, "seed": seed, "lambda": strength, "scope": scope,
              "alpha": alpha, "trials": TRIALS, "rounds": ROUNDS,
              "history": history, "validation": valid}
    temp = directory / f"{name}.part.npz"
    np.savez_compressed(temp, codes=codes)
    temp.replace(directory / f"{name}.npz")
    save_json(directory / f"{name}.json", result)
    print(f"{name}: SE {history[-1]['entropy']:.5f}, cross-fit {history[-1]['cross_fit_nll']:.5f}, "
          f"validation {valid['nll']:.5f}, backoff {valid['backoff_nll']:.5f}", flush=True)
    return result


def calibration(folds):
    grid = []
    for alpha in SMOOTHING:
        bits = [cross_fit(load_codes("base", seed), folds, alpha)[0] for seed in SEEDS]
        grid.append({"alpha": alpha, "seed_nll": bits, "mean_nll": float(np.mean(bits))})
    return grid, float(min(grid, key=lambda row: row["mean_nll"])["alpha"])


def generate(directory, seed):
    """Fit the published configuration from training histories without evaluating holdouts."""
    items = json.loads((CACHE / "items.json").read_text())
    sequences = json.loads((CACHE / "Beauty.inter.json").read_text())
    graph = behavior_graph(sum(history_folds(sequences, len(items), max_lag=1)))
    folds = history_folds(sequences, len(items))
    alpha, strength = 4.0, 1.0
    codes, history = fit(load_codes("base", seed), graph, folds, seed, alpha, strength, (3, 2, 1, 0))
    metadata = {"name": candidate_name("history", seed, strength), "seed": seed, "lambda": strength,
                "scope": "history", "alpha": alpha, "trials": TRIALS, "rounds": ROUNDS, "history": history}
    export(directory, codes, items, graph, metadata)
    print(f"Exported {len(items)} unique item SIDs to {directory}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--single-seed", type=int, choices=SEEDS,
                        help="Generate one five-step predictive codebook with the published weights")
    options = parser.parse_args()
    if options.single_seed is not None:
        generate(options.output / "history" / f"seed-{options.single_seed}", options.single_seed)
        return
    directory = options.output / "search"
    directory.mkdir(parents=True, exist_ok=True)
    items, folds, validation, _ = load()
    grid, alpha = calibration(folds)
    print(f"Training-fold calibration chose alpha={alpha:g}", flush=True)
    flat_grid = []
    anchor = load_codes("base", SEEDS[0])
    for smoothing in (1, 4, 16, 30, 50, 100, 200, 400, 800, 1600):
        _, flat = path_bits(anchor, sum(folds), *validation[:, :2].T, smoothing)
        flat_grid.append({"alpha": smoothing, "nll": float(flat.mean())})
    flat_alpha = min(flat_grid, key=lambda row: row["nll"])["alpha"]
    jobs = [(directory, scope, seed, alpha, strength) for scope in ("all", "fine", "history")
            for strength in WEIGHTS for seed in SEEDS]
    # Pure SE on the longer-history graph isolates the effect of additional edges.
    jobs.extend((directory, scope, seed, alpha, 0.0) for scope in GRAPH_CONTROLS for seed in SEEDS)
    with ProcessPoolExecutor(max_workers=options.workers) as pool:
        results = list(pool.map(run_candidate, jobs))

    # The finest-only ablation uses the full-tree weight without retuning.
    by_weight = []
    for scope in ("all", "history"):
        for strength in WEIGHTS:
            selected = [row for row in results if row["lambda"] == strength and row["scope"] == scope]
            scores = [row["validation"]["nll"] for row in selected]
            by_weight.append({"scope": scope, "lambda": strength, "seed_nll": scores,
                              "mean_nll": float(np.mean(scores))})
    winner = min(by_weight, key=lambda row: row["mean_nll"])
    positive = {scope: min((row for row in by_weight if row["scope"] == scope and row["lambda"] > 0),
                           key=lambda row: row["mean_nll"])["lambda"] for scope in ("all", "history")}
    controls = graph_controls(results)
    graph = behavior_graph(sum(folds))
    for row in results:
        scope, weight = row["scope"], row["lambda"]
        if scope == "all" and weight == 0:
            name = "se"
        elif scope in positive and weight == positive[scope]:
            name = "adjacent" if scope == "all" else "history"
        else:
            continue
        with np.load(directory / f"{row['name']}.npz") as archive:
            export(options.output / name / f"seed-{row['seed']}", archive["codes"], items, graph, row)
    manifest = {"seeds": SEEDS, "user_split_seed": 2026, "train_events": [int(f.sum()) for f in folds],
                "validation_queries": len(validation), "calibration": grid, "alpha": alpha,
                "flat_validation": flat_grid, "flat_alpha": flat_alpha, "backoff_alpha": PROBE_ALPHA,
                "validation": by_weight, "best_scope": winner["scope"], "best_lambda": winner["lambda"],
                "positive_lambda": positive, "graph_controls": controls,
                "candidates": [row["name"] for row in results]}
    save_json(options.output / "selection.json", manifest)
    print(json.dumps(by_weight, indent=2), flush=True)


def graph_controls(results):
    rows = []
    for scope, weight in {"all": 0.0, **GRAPH_CONTROLS}.items():
        scores = [row["validation"]["nll"] for row in results if row["scope"] == scope and row["lambda"] == 0]
        if len(scores) != len(SEEDS):
            raise ValueError(f"Missing graph controls for {scope}")
        rows.append({"scope": scope, "weight": weight, "seed_nll": scores, "mean_nll": float(np.mean(scores))})
    return {"grid": rows, "best_scope": min(rows, key=lambda row: row["mean_nll"])["scope"]}


if __name__ == "__main__":
    main()
