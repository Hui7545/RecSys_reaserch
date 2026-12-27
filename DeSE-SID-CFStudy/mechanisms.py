"""Audit the archived Beauty collaborative decoding experiment on CPU."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "DeSE-SID-Rank"))

from audit import (BOOTSTRAP_SAMPLES, BOOTSTRAP_SEED, TIGER_RUN, metrics,
                   paired_interval, verify_metrics, verify_tiger)
from beauty_data import OUTPUT, digest, load_data, processed_dir, read, source_hashes
from prior import MAX_HISTORY, _transition_graph


PRIORS = {"max_lag": 16, "decay": 0.5, "reverse_weight": 0.35, "recency": 0.6, "smoothing": 50.0}
PARTITIONS = {
    "all": "All 22,363 held-out users",
    "seen_adjacent": "Most recent history item → target is a training adjacent forward pair",
    "unseen_adjacent": "Most recent history item → target is absent from the training adjacent forward graph",
    "same_timestamp": "Most recent history item and target share the original timestamp",
    "strict_timestamp": "Target time is strictly after the most recent history time",
    "seen_adjacent_same_timestamp": "Training adjacent support and equal timestamps",
    "seen_adjacent_strict_timestamp": "Training adjacent support and increasing timestamps",
    "unseen_adjacent_same_timestamp": "No training adjacent support and equal timestamps",
    "unseen_adjacent_strict_timestamp": "No training adjacent support and increasing timestamps",
    "direct_support": "At least one of the last 20 history items has a positive edge to the target in the flat CF graph",
    "no_direct_support": "No recent history item has a positive edge to the target in the flat CF graph",
}
COMPARISONS = (("catalog", "native"), ("flat", "catalog"), ("tree", "catalog"), ("tree", "flat"),
               ("gbdt", "gbdt_without_tree_features"), ("gbdt_t5", "gbdt"))


def native_predictions(catalog):
    run = OUTPUT / TIGER_RUN
    cfg = read(run / "effective-config.json")
    offsets = np.r_[0, np.cumsum(cfg["rq_codebook_size"][:-1])] + 1
    sid = read(OUTPUT / "Beauty.sem_ids")
    to_item = {tuple(np.asarray(sid[item]) + offsets): idx for idx, item in enumerate(catalog)}
    with np.load(run / "test-predictions.npz", allow_pickle=False) as archive:
        tokens = archive["preds"]
    indices = [to_item.get(tuple(code), -1) for code in tokens.reshape(-1, len(offsets))]
    return np.asarray(indices, dtype=np.int64).reshape(tokens.shape[:2])


def read_predictions(path, users, catalog, target):
    with np.load(path, allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive["user"], users)
        np.testing.assert_array_equal(archive["target_item"], target)
        np.testing.assert_array_equal(archive["target_asin"], np.asarray(catalog)[target])
        predictions = archive["preds"]
    if (predictions.shape != (len(users), 10) or predictions.dtype.kind not in "iu"
            or (predictions < 0).any() or (predictions >= len(catalog)).any()):
        raise ValueError(f"Unexpected candidate IDs in {path}")
    if np.any(np.diff(np.sort(predictions, axis=1), axis=1) == 0):
        raise ValueError(f"Duplicate candidates in {path}")
    return predictions


def direct_support(graph, history, lengths, candidate):
    """Positive graph mass from any visible history item, before backoff."""
    starts = np.r_[0, lengths.cumsum()[:-1]]
    count = np.asarray(graph[history, np.repeat(candidate, lengths)]).ravel()
    return np.logical_or.reduceat(count > 0, starts)


def compare(test, baseline, group, total):
    a = test["ndcg@10"][group]
    b = baseline["ndcg@10"][group]
    delta = a - b
    new, old = a > 0, b > 0
    gained, lost, shared = new & ~old, old & ~new, new & old
    return {
        **paired_interval(a, b, np.random.default_rng(BOOTSTRAP_SEED)),
        "contribution_to_all_user_delta_ndcg@10": float(delta.sum() / total),
        "gained_hits": int(gained.sum()),
        "lost_hits": int(lost.sum()),
        "shared_hits": int(shared.sum()),
        "shared_higher_rank": int((shared & (delta > 0)).sum()),
        "shared_lower_rank": int((shared & (delta < 0)).sum()),
        "shared_same_rank": int((shared & (delta == 0)).sum()),
        "delta_ndcg@10_from_gains": float(delta[gained].sum() / len(a)),
        "delta_ndcg@10_from_losses": float(delta[lost].sum() / len(a)),
        "delta_ndcg@10_from_shared_hits": float(delta[shared].sum() / len(a)),
    }


def discard_native_candidates(native, histories, target):
    invalid = native < 0
    past = np.stack([np.isin(row, history) for row, history in zip(native, histories, strict=True)])
    match = native == target[:, None]
    result = {
        "invalid_count": int(invalid.sum()), "users_with_invalid": int(invalid.any(axis=1).sum()),
        "recent_history_count": int(past.sum()), "users_with_recent_history": int(past.any(axis=1).sum()),
        "rank1_recent_history_count": int(past[:, 0].sum()),
        "target_in_recent_history": sum(int(y in h) for y, h in zip(target, histories, strict=True)),
    }
    for name, removed in (("invalid", invalid), ("history", past), ("both", invalid | past)):
        ranks = np.maximum(1, np.cumsum(~removed, axis=1))
        discounted = np.sum(np.where(match & ~removed, 1 / np.log2(ranks + 1), 0.0), axis=1)
        result[f"drop_{name}"] = {"ndcg@10": float(discounted.mean()), "hits@10": int((discounted > 0).sum())}
    return result


def oracle_bounds(scores, methods):
    value = np.maximum.reduce([scores[method]["ndcg@10"] for method in methods])
    return {"ndcg@10": float(value.mean()), "hits@10": int((value > 0).sum())}


def summarize(group, scores, supports, predictions, target):
    n = len(target)
    out = {"users": int(group.sum()), "metrics": {}, "comparisons": {}}
    for method, values in scores.items():
        selected = {key: float(value[group].mean()) for key, value in values.items()}
        selected["hits@10"] = int(values["recall@10"][group].sum())
        if method in predictions:
            correct = predictions[method][group] == target[group, None]
            selected["hit_counts_by_rank"] = correct.sum(axis=0).tolist()
        if method in supports:
            support = supports[method][group]
            selected["rank1_direct_support"] = float(support[:, 0].mean())
            selected["top10_direct_support"] = float(support.mean())
        out["metrics"][method] = selected
    for method, reference in COMPARISONS:
        if method in scores and reference in scores:
            out["comparisons"][f"{method}_minus_{reference}"] = compare(scores[method], scores[reference], group, n)
    return out


def audit_split(split, end, items, users, sequences, timestamps, adjacent, cf_graph, common):
    target = np.asarray([seq[end] for seq in sequences])
    histories = [seq[:end][-MAX_HISTORY:] for seq in sequences]
    last = np.asarray([seq[-1] for seq in histories])
    lengths = np.asarray([len(seq) for seq in histories])
    histories_flat = np.concatenate(histories)
    ties = timestamps[:, end] == timestamps[:, end - 1]
    seen = np.asarray(adjacent[last, target]).ravel() > 0
    supported = direct_support(cf_graph, histories_flat, lengths, target)
    groups = {
        "all": np.ones(len(users), dtype=bool),
        "seen_adjacent": seen, "unseen_adjacent": ~seen,
        "same_timestamp": ties, "strict_timestamp": ~ties,
        "seen_adjacent_same_timestamp": seen & ties, "seen_adjacent_strict_timestamp": seen & ~ties,
        "unseen_adjacent_same_timestamp": ~seen & ties, "unseen_adjacent_strict_timestamp": ~seen & ~ties,
        "direct_support": supported, "no_direct_support": ~supported,
    }
    archive_dir = OUTPUT / "ranking"
    predictions, scores, supports = {}, {}, {}
    for tag, method, depth in (("none", "catalog", None), ("flat", "flat", 0), ("tree", "tree", 4)):
        stem = archive_dir / f"beam-{tag}-{split}"
        report = read(stem.with_suffix(".json"))
        expected = {**common, "prior_depth": depth, "t5_weight": 1.0 if depth is None else 0.3,
                    "prior_parameters": {} if depth is None else PRIORS}
        if report["config"] != expected or report["users"] != len(users) or report["split"] != split:
            raise ValueError(f"Configuration mismatch in {stem}")
        pred = read_predictions(stem.with_suffix(".npz"), users, items, target)
        if any(np.intersect1d(row, history).size for row, history in zip(pred, histories, strict=True)):
            raise ValueError(f"Recent-history candidate in {stem}")
        predictions[method] = pred
        scores[method] = metrics(pred == target[:, None])
        verify_metrics(scores[method], report["metrics"], method)
        supports[method] = np.column_stack([
            direct_support(cf_graph, histories_flat, lengths, column) for column in pred.T
        ])

    if split == "test":
        predictions["native"] = native_predictions(items)
        scores["native"], _ = verify_tiger(OUTPUT, items, users, target)
        checked = metrics(predictions["native"] == target[:, None])
        np.testing.assert_array_equal(scores["native"]["ndcg@10"], checked["ndcg@10"])
        report = read(archive_dir / "test.json")
        methods = {"gbdt_without_tree_features": "no_tree_features", "gbdt": "graph", "gbdt_t5": "hybrid"}
        with np.load(archive_dir / "test-predictions.npz", allow_pickle=False) as archive:
            np.testing.assert_array_equal(archive["user"], users)
            np.testing.assert_array_equal(archive["target_item"], target)
            np.testing.assert_array_equal(archive["target_asin"], np.asarray(items)[target])
            for method, name in methods.items():
                predictions[method] = archive[name][:, :10]
                scores[method] = metrics(predictions[method] == target[:, None])
                verify_metrics(scores[method], report[name], method)

    result = {"groups": {name: summarize(group, scores, supports, predictions, target)
                         for name, group in groups.items()},
              "oracle_bounds": {"catalog_or_flat": oracle_bounds(scores, ["catalog", "flat"]),
                                "catalog_or_flat_or_tree": oracle_bounds(scores, ["catalog", "flat", "tree"])}}
    if split == "test":
        result["native_top10_postfilter"] = discard_native_candidates(predictions["native"], histories, target)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "outputs/mechanisms.json")
    path = parser.parse_args().output
    items, users, sequences, _ = load_data()
    if len(users) != 22_363 or len(set(users)) != len(users) or len(items) != 12_101:
        raise ValueError("Expected the same full Beauty user and item catalogs as the original run")
    train = [seq[:-2] for seq in sequences]
    order = read(processed_dir() / "all_seqs.json")
    timestamps = np.asarray([order[user]["time"][-3:] for user in users])
    if (np.diff(timestamps, axis=1) < 0).any():
        raise ValueError("Invalid timestamp order")
    common = {"inputs": source_hashes(), "checkpoint": digest(OUTPUT / TIGER_RUN / "checkpoints/best.pth"),
              "beam_size": 20, "exclude_recent": MAX_HISTORY, "catalog_size": len(items)}
    adjacent = _transition_graph(train, len(items), 1, 0.5, 0.0)
    cf_graph = _transition_graph(train, len(items), PRIORS["max_lag"], PRIORS["decay"], PRIORS["reverse_weight"])
    result = {
        "source_dir": str(OUTPUT), "common_decoding_metadata": common,
        "prior_parameters": PRIORS, "group_definitions": PARTITIONS,
        "unit": "fraction, with counts given as integers",
        "interval": {"method": "paired user percentile bootstrap", "seed_per_comparison": BOOTSTRAP_SEED,
                     "resamples": BOOTSTRAP_SAMPLES, "level": 0.95},
        "splits": {split: audit_split(split, end, items, users, sequences, timestamps, adjacent, cf_graph, common)
                   for split, end in (("val", -2), ("test", -1))},
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".part.json")
    temporary.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)
    print(path)


if __name__ == "__main__":
    main()
