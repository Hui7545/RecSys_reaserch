"""Audit held-out item code lengths and ranks of frozen SID trees."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from beauty_data import CACHE, history_folds, load, load_codes
from objective import behavior_graph, entropy, path_bits
from path_ranking import rank
from probe import evaluate, ranking
from train import OUT, candidate_name, save_json, validation_scores


def read(path):
    return json.loads(path.read_text())


def variants(selection):
    weights = selection["positive_lambda"]
    return {"se": ("all", 0), "window_se": ("window", 0),
            "fine_se": ("fine", 0), "fine_predictive": ("fine", weights["all"]),
            "adjacent": ("all", weights["all"]), "history": ("history", weights["history"])}


def read_tree(directory, name, seed, selection, items):
    if name in ("base", "mi"):
        return load_codes(name, seed), None
    scope, weight = variants(selection)[name]
    key = candidate_name(scope, seed, weight)
    if key not in selection["candidates"]:
        raise ValueError(f"Unregistered candidate {key}")
    metadata = read(directory / "search" / f"{key}.json")
    with np.load(directory / "search" / f"{key}.npz") as result:
        codes = result["codes"]
    if metadata["name"] != key or metadata["alpha"] != selection["alpha"] or len(codes) != len(items):
        raise ValueError(f"Mismatched training results for {key}")
    return codes, metadata


def score_tree(job):
    directory, name, seed, selection = job
    items, folds, validation, test = load()
    counts = sum(folds)
    graph = behavior_graph(counts)
    alpha, backoff = selection["alpha"], selection["backoff_alpha"]
    codes, training = read_tree(directory, name, seed, selection, items)
    valid = validation_scores(codes, counts, validation, alpha)
    if training is not None:
        np.testing.assert_allclose(valid["nll"], training["validation"]["nll"], rtol=0, atol=1e-10)
        original = load_codes("base", seed)
        np.testing.assert_array_equal(np.bincount(codes[:, -1]), np.bincount(original[:, -1]))
        if name in ("se", "history", "adjacent"):
            saved = read(directory / name / f"seed-{seed}" / "Beauty.sem_ids")
            np.testing.assert_array_equal(codes, [saved[item][:4] for item in items])
    x, y = test[:, :2].T
    steps, _ = path_bits(codes, counts, x, y, alpha)
    scores = evaluate(codes, counts, x, y, backoff)
    history = sum(history_folds(read(CACHE / "Beauty.inter.json"), len(codes)))
    expanded, _ = path_bits(codes, history, x, y, alpha)
    path_rank = rank(codes, counts, x, y, alpha)
    other_rank = ranking(codes, counts, x, y, backoff)["rank"]
    values = {"steps": steps, "nll": steps.sum(axis=1), "history_counts_nll": expanded.sum(axis=1),
              "backoff_nll": scores["item_nll_bits"], "prefix_gain": scores["prefix_gain_bits"],
              "support": scores["prefix_supported"], "same_prefix": np.logical_and.accumulate(codes[x] == codes[y], axis=1),
              "rank": path_rank, "backoff_rank": other_rank}
    np.savez_compressed(directory / "users" / f"{name}-{seed}.npz", **values)
    buckets = np.bincount(codes[:, -1])
    result = {"seed": seed, "entropy": entropy(codes, graph), "validation": valid,
              "widths": [len(np.unique(level)) for level in codes.T] + [int(buckets.max())],
              "prefix_collision": float(1 - np.count_nonzero(buckets) / len(items))}
    print(f"{name} {seed} | NLL {values['nll'].mean():.6f} | hit@10 {(path_rank <= 10).sum()}", flush=True)
    return name, result


def rank_metrics(ranks):
    hit = ranks <= 10
    return hit, np.where(hit, 1.0 / np.log2(1 + ranks), 0.0)


def scores_from_file(path):
    with np.load(path) as data:
        values = {key: data[key] for key in data.files}
    for prefix in ("", "backoff_"):
        if prefix + "rank" in values:
            values[prefix + "hit10"], values[prefix + "ndcg10"] = rank_metrics(values.pop(prefix + "rank"))
    return values


def paired(diff):
    mean = diff.mean(axis=0)
    half = 1.96 * diff.std(axis=0, ddof=1) / np.sqrt(len(diff))
    return {"difference": mean.tolist(), "ci95": [(mean - half).tolist(), (mean + half).tolist()]}


def summarize(directory, selection, rows, masks):
    # Seeds share the same users. Average per user before forming paired errors.
    seeds = selection["seeds"]
    results, per_user = {}, {}
    for name in ("base", "mi", *variants(selection)):
        records = [row for tag, row in rows if tag == name]
        samples = []
        for row in records:
            data = scores_from_file(directory / "users" / f"{name}-{row['seed']}.npz")
            row["test"] = {key: value.mean(axis=0).tolist() for key, value in data.items()}
            samples.append(data)
        if [row["seed"] for row in records] != seeds:
            raise ValueError("Missing or misordered seeds")
        per_user[name] = {key: np.mean([sample[key] for sample in samples], axis=0) for key in samples[0]}
        results[name] = {"seeds": records, "entropy": float(np.mean([row["entropy"] for row in records])),
                         "validation_nll": float(np.mean([row["validation"]["nll"] for row in records]))}
    for name in ("flat", "flat_matched"):
        per_user[name] = scores_from_file(directory / "users" / f"{name}.npz")
        results[name] = {"alpha": selection["flat_alpha" if name == "flat" else "alpha"]}
    for name, values in per_user.items():
        results[name]["test"] = {key: value.mean(axis=0).tolist() for key, value in values.items()}
        results[name]["groups"] = {group: {key: float(values[key][mask].mean())
                                           for key in ("nll", "hit10", "ndcg10")}
                                    for group, mask in masks.items() if group != "all"}
    pairs = [("history", other) for other in ("se", "window_se", "base", "mi", "adjacent", "flat")]
    pairs += [("adjacent", "se"), ("fine_predictive", "fine_se"), ("se", "base")]
    comparisons = {}
    for left, right in pairs:
        a, b = per_user[left], per_user[right]
        delta = {key: a[key] - b[key] for key in a if key in b}
        comparisons[f"{left}_minus_{right}"] = {
            group: {key: paired(diff[mask]) for key, diff in delta.items()
                    if group == "all" or key in ("nll", "ndcg10", "hit10")}
            for group, mask in masks.items()}
    return {"results": results, "paired": comparisons}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    directory = args.output
    selection = read(directory / "selection.json")
    users = directory / "users"
    users.mkdir(exist_ok=True)
    items, folds, validation, test = load()
    if selection["train_events"] != [int(f.sum()) for f in folds] or len(validation) != selection["validation_queries"]:
        raise ValueError("The split differs from the validation manifest")
    counts = sum(folds)
    x, y, tie = test.T
    seen = np.asarray(counts[x, y]).ravel() > 0
    history = sum(history_folds(read(CACHE / "Beauty.inter.json"), len(items)))
    seen_in_window = np.asarray(history[x, y]).ravel() > 0
    if np.any(seen & ~seen_in_window):
        raise ValueError("The wider history must include every adjacent pair")
    masks = {"all": np.ones(len(x), dtype=bool), "seen": seen, "unseen": ~seen,
             "window_only": seen_in_window & ~seen, "window_unseen": ~seen_in_window,
             "tied": tie == 1, "strict": tie == 0}
    np.savez_compressed(users / "queries.npz", previous=x, target=y, tied=tie, seen=seen,
                        seen_in_window=seen_in_window)
    jobs = [(directory, name, seed, selection) for name in ("base", "mi", *variants(selection))
            for seed in selection["seeds"]]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(score_tree, jobs))
    codes = load_codes("base", selection["seeds"][0])
    for name, alpha in (("flat", selection["flat_alpha"]), ("flat_matched", selection["alpha"])):
        _, flat = path_bits(codes, counts, x, y, alpha)
        ranks = rank(codes, counts, x, y, alpha, flat=True)
        np.savez_compressed(users / f"{name}.npz", nll=flat, rank=ranks)
    report = summarize(directory, selection, rows, masks)
    report["items"] = len(items)
    report["users"] = {key: int(mask.sum()) for key, mask in masks.items()}
    report["selection"] = {k: selection[k] for k in ("best_scope", "best_lambda", "alpha", "backoff_alpha")}
    save_json(directory / "test.json", report)
    for name, result in report["results"].items():
        metrics = result["test"]
        print(f"{name}: NLL {metrics['nll']:.6f}, hit@10 {metrics['hit10']:.4%}, NDCG@10 {metrics['ndcg10']:.4%}")


if __name__ == "__main__":
    main()
