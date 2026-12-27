"""Reverse training interactions and test the direction and recency of the flat CF prior."""

import argparse
import sys
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "DeSE-SID-Rank"))

from audit import BOOTSTRAP_SAMPLES, BOOTSTRAP_SEED, metrics, paired_interval, verify_metrics
from beauty_data import digest, load_data, processed_dir, read
from cf_only import BATCH_SIZE, SPLITS
from prior import MAX_HISTORY, TreePrior, _transition_graph, build_prior
from provenance import write_json
from ranking import profile, top_items


MODES = ("standard", "reversed_training", "symmetric_matched_mass", "symmetric_equal_weights",
         "reversed_fixed_backoff", "reversed_history_weights", "uniform_history_weights")
COMPARISONS = [("standard", name) for name in MODES[1:]] + [("reversed_fixed_backoff", "reversed_training")]
GRAPH_ATOL = 2e-6
GRAPH_RTOL = 1e-6


def assert_graph_equal(left, right, *, exact=False):
    """Check sparse support and compare values on those same edges."""
    left, right = left.copy().tocsr(), right.copy().tocsr()
    left.sort_indices()
    right.sort_indices()
    np.testing.assert_array_equal(left.indptr, right.indptr)
    np.testing.assert_array_equal(left.indices, right.indices)
    if exact:
        np.testing.assert_array_equal(left.data, right.data)
    else:
        np.testing.assert_allclose(left.data, right.data, rtol=GRAPH_RTOL, atol=GRAPH_ATOL)
    return float(np.max(np.abs(left.data - right.data), initial=0))


def symmetric_counts(counts, scale=1.0):
    return ((counts + counts.T) * np.float32(scale)).tocsr()


def with_counts(reference, counts, params):
    smoothing = params["smoothing"]
    denominator = np.asarray(counts.sum(axis=1)).ravel() + smoothing
    direct = counts.multiply(1.0 / denominator[:, None]).tocsr()
    return TreePrior(reference.catalog_mass, params["recency"], reference.groups,
                     (smoothing / denominator)[:, None], direct)


def assert_prior_equal(original, reversed_prior):
    """Exact parameters ensure identical scores for every fixed evaluation history."""
    np.testing.assert_array_equal(original.catalog_mass, reversed_prior.catalog_mass)
    np.testing.assert_array_equal(original.weights, reversed_prior.weights)
    np.testing.assert_array_equal(original.groups, reversed_prior.groups)
    np.testing.assert_array_equal(original.backoff, reversed_prior.backoff)
    assert_graph_equal(original.direct, reversed_prior.direct, exact=True)


def fixed_backoff(reference, counts, recency):
    """Reverse the conditional neighbor distribution, keeping the original per-source mixture."""
    row_sum = np.asarray(counts.sum(axis=1)).ravel()
    original_direct_mass = np.asarray(reference.direct.sum(axis=1)).ravel()
    np.testing.assert_array_equal(row_sum > 0, original_direct_mass > 0)
    scale = np.divide(original_direct_mass, row_sum, out=np.zeros_like(row_sum), where=row_sum > 0)
    direct = counts.multiply(scale[:, None]).tocsr()
    np.testing.assert_allclose(np.asarray(direct.sum(axis=1)).ravel(), original_direct_mass, rtol=1e-6, atol=1e-7)
    return TreePrior(reference.catalog_mass, recency, reference.groups, reference.backoff, direct)


def build_controls(train, n_items, params):
    reversed_train = [row[::-1] for row in train]
    frequency = np.bincount(np.concatenate(train), minlength=n_items)
    np.testing.assert_array_equal(frequency, np.bincount(np.concatenate(reversed_train), minlength=n_items))
    one_step = _transition_graph(train, n_items, 1, 1.0, 1.0)
    reverse_one_step = _transition_graph(reversed_train, n_items, 1, 1.0, 1.0)
    one_step_error = assert_graph_equal(one_step, reverse_one_step, exact=True)

    lag, decay, reverse_weight = (params[k] for k in ("max_lag", "decay", "reverse_weight"))
    raw = _transition_graph(train, n_items, lag, decay, 0.0)
    raw_reversed = _transition_graph(reversed_train, n_items, lag, decay, 0.0)
    raw_error = assert_graph_equal(raw_reversed, raw.T)
    counts = _transition_graph(train, n_items, lag, decay, reverse_weight)
    reversed_counts = _transition_graph(reversed_train, n_items, lag, decay, reverse_weight)
    error = assert_graph_equal(reversed_counts, counts.T)
    matched = symmetric_counts(counts, 0.5)
    reversed_matched = symmetric_counts(reversed_counts, 0.5)
    equal_weights = symmetric_counts(raw)
    reversed_equal_weights = symmetric_counts(raw_reversed)
    matched_error = assert_graph_equal(matched, reversed_matched)
    equal_weights_error = assert_graph_equal(equal_weights, reversed_equal_weights)
    forward_total = float(counts.data.sum(dtype=np.float64))
    matched_total = float(matched.data.sum(dtype=np.float64))
    np.testing.assert_allclose(matched_total, forward_total, rtol=GRAPH_RTOL)

    codes = np.zeros((n_items, 5), dtype=np.int32)
    forward = build_prior(train, codes, depth=0, **params)
    reversed_prior = build_prior(reversed_train, codes, depth=0, **params)
    np.testing.assert_array_equal(forward.catalog_mass, reversed_prior.catalog_mass)
    assert_prior_equal(forward, with_counts(forward, counts, params))
    fixed = fixed_backoff(forward, reversed_counts, params["recency"])
    uniform = TreePrior(forward.catalog_mass, 1.0, forward.groups, forward.backoff, forward.direct)
    priors = {"standard": forward, "reversed_training": reversed_prior,
              "symmetric_matched_mass": with_counts(forward, matched, params),
              "symmetric_equal_weights": with_counts(forward, equal_weights, params),
              "reversed_fixed_backoff": fixed, "reversed_history_weights": forward,
              "uniform_history_weights": uniform}
    reversed_symmetric = {"symmetric_matched_mass": with_counts(forward, reversed_matched, params),
                          "symmetric_equal_weights": with_counts(forward, reversed_equal_weights, params)}
    for name, mirror in reversed_symmetric.items():
        assert_prior_equal(priors[name], mirror)
    backoff_change = np.abs(reversed_prior.backoff - forward.backoff)
    changed_edges = (counts - reversed_counts).data
    checks = {"training_frequency_exact_equal": True, "training_popularity_exact_equal": True,
              "training_users": len(train), "training_interactions": int(frequency.sum()),
              "training_catalog_size": int(np.count_nonzero(frequency)),
              "adjacent_undirected_edges": one_step.nnz // 2,
              "adjacent_undirected_total_weight": int(one_step.data.sum(dtype=np.float64) / 2),
              "adjacent_undirected_exact_equal": True, "adjacent_undirected_max_abs_error": one_step_error,
              "raw_lag_graph_reverse_transpose_max_abs_error": raw_error,
              "weighted_lag_graph_reverse_transpose_max_abs_error": error,
              "weighted_directional_entries_changed": int(np.count_nonzero(np.abs(changed_edges) > GRAPH_ATOL)),
              "weighted_lag_graph_stored_entries": counts.nnz,
              "matched_mass_symmetric_graph_reverse_max_abs_error": matched_error,
              "equal_weight_symmetric_graph_reverse_max_abs_error": equal_weights_error,
              "symmetric_prior_parameters_exact_equal_after_reverse": True,
              "original_weighted_edge_mass": forward_total,
              "matched_symmetric_edge_mass": matched_total,
              "equal_weight_symmetric_edge_mass": float(equal_weights.data.sum(dtype=np.float64)),
              "ordinary_reverse_backoff_mean_abs_change": float(backoff_change.mean()),
              "ordinary_reverse_backoff_max_abs_change": float(backoff_change.max()),
              "fixed_reverse_backoff_exact_equal": np.array_equal(forward.backoff, fixed.backoff),
              "graph_tolerance": {"rtol": GRAPH_RTOL, "atol": GRAPH_ATOL}}
    return priors, checks


def read_cf_predictions(inputs, report, split, users, items, target):
    archive = inputs / f"history-support-{split}.npz"
    if digest(archive) != report["splits"][split]["history_support"]["sha256"]:
        raise ValueError(f"CF-only cache checksum differs for {split}")
    with np.load(archive, allow_pickle=False) as data:
        np.testing.assert_array_equal(data["user"], users)
        np.testing.assert_array_equal(data["target_item"], target)
        np.testing.assert_array_equal(data["target_asin"], np.asarray(items)[target])
        return data["cf_only_preds"], data["cf_only_scores"]


def paired(test, baseline):
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    out = paired_interval(test["ndcg@10"], baseline["ndcg@10"], rng)
    hit_a, hit_b = test["recall@10"], baseline["recall@10"]
    recall = paired_interval(hit_a.astype(float), hit_b.astype(float), np.random.default_rng(BOOTSTRAP_SEED))
    return {"delta_ndcg@10": out["delta_ndcg@10"], "ndcg@10_ci95": out["ci95"],
            "delta_recall@10": recall["delta_ndcg@10"], "recall@10_ci95": recall["ci95"],
            "gained_hits": int((hit_a & ~hit_b).sum()), "lost_hits": int((hit_b & ~hit_a).sum())}


def split_summary(predictions, target, time_difference):
    groups = {"all": np.ones(len(target), dtype=bool), "same_timestamp": time_difference == 0,
              "strict_timestamp": time_difference > 0}
    results = {}
    for group, keep in groups.items():
        selected_predictions = {name: pred[keep] for name, pred in predictions.items()}
        values = {name: metrics(pred == target[keep, None]) for name, pred in selected_predictions.items()}
        results[group] = {
            "users": int(keep.sum()),
            "methods": {name: {**{key: float(row.mean()) for key, row in value.items()},
                               "hits@10": int(value["recall@10"].sum())} for name, value in values.items()},
            "paired": {f"{a}_minus_{b}": {**paired(values[a], values[b]),
                       "users_with_changed_top10_order_or_items": int(np.count_nonzero(
                           (selected_predictions[a] != selected_predictions[b]).any(axis=1)))}
                       for a, b in COMPARISONS},
        }
    return results


def masked_scores(prior, histories, seen):
    probabilities = prior.score(histories)
    probabilities[seen] = 0
    return probabilities


def evaluate(split, end, inputs, cf_report, priors, items, users, sequences, timestamps):
    histories = [seq[:end][-MAX_HISTORY:] for seq in sequences]
    target = np.asarray([seq[end] for seq in sequences], dtype=np.int32)
    gaps = np.asarray([row[end] - row[end - 1] for row in timestamps])
    if (gaps < 0).any() or not (gaps == 0).any() or not (gaps > 0).any():
        raise ValueError(f"Unexpected timestamp groups for {split}")
    reference, reference_scores = read_cf_predictions(inputs, cf_report, split, users, items, target)
    output = {name: np.empty_like(reference) for name in MODES}
    for start in range(0, len(users), BATCH_SIZE):
        batch = slice(start, start + BATCH_SIZE)
        history = histories[batch]
        seen = profile(history, len(items)).nonzero()
        reversed_history_view = [row[::-1] for row in history]
        for mode, prior in priors.items():
            weight_order = reversed_history_view if mode == "reversed_history_weights" else history
            scores = masked_scores(prior, weight_order, seen)
            ranked = top_items(scores, 10)
            selected = np.take_along_axis(scores, ranked, axis=1)
            if (selected <= 0).any() or (np.diff(selected, axis=1) > 0).any():
                raise ValueError(f"Invalid Top-10 scores for {mode}")
            if mode == "standard":
                np.testing.assert_array_equal(ranked, reference[batch])
                np.testing.assert_array_equal(selected, reference_scores[batch])
            output[mode][batch] = ranked
    verify_metrics(metrics(output["standard"] == target[:, None]),
                   cf_report["splits"][split]["strata"]["all"]["methods"]["cf_only"], split)
    return {"standard_top10_and_scores_exact_match": True,
            "minimum_positive_target_predecessor_gap_seconds": int(gaps[gaps > 0].min()),
            "strata": split_summary(output, target, gaps)}


def timestamp_summary(timestamps):
    train = [row[:-2] for row in timestamps]
    gaps = np.concatenate([np.diff(row) for row in train])
    raw = np.concatenate(timestamps)
    if (gaps < 0).any():
        raise ValueError("Training timestamps are out of order")
    return {"train_adjacent_occurrences": len(gaps), "train_adjacent_same_timestamp": int((gaps == 0).sum()),
            "all_timestamps": len(raw), "all_timestamps_at_utc_midnight": int(((raw % 86_400) == 0).sum())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=HERE / "outputs")
    parser.add_argument("--output", type=Path, default=HERE / "outputs" / "direction.json")
    args = parser.parse_args()
    items, users, sequences, _ = load_data()
    timestamps_path = processed_dir() / "all_seqs.json"
    order = read(timestamps_path)
    timestamps = [np.asarray(order[user]["time"], dtype=np.int64) for user in users]
    cf_report = read(args.inputs / "cf_only.json")
    params = cf_report["prior_parameters"]
    if params["max_lag"] != 16 or not 0 < params["reverse_weight"] < 1 or not 0 < params["recency"] < 1:
        raise ValueError("Expected the 16-step asymmetric flat prior with recency decay")
    priors, checks = build_controls([seq[:-2] for seq in sequences], len(items), params)
    report = {"prior_parameters": params, "exclude_recent": MAX_HISTORY, "catalog_size": len(items),
              "train_reversal": "Reverse each user's sequence after removing the last two interactions",
              "eval": "Exact full-catalog Top-10 with the original evaluation histories, visible items filtered, ties by item ID",
              "same_timestamp_definition": "The target and its immediately preceding observed item share the original Unix timestamp",
              "strict_timestamp_definition": "The target Unix timestamp is strictly higher than its predecessor's",
              "timestamps_sha256": digest(timestamps_path), "timestamp_diagnostics": timestamp_summary(timestamps),
              "graph_checks": checks,
              "intervals": {"type": "paired user percentile bootstrap", "samples": BOOTSTRAP_SAMPLES,
                            "seed": BOOTSTRAP_SEED},
              "splits": {}}
    for split, end in SPLITS.items():
        row = evaluate(split, end, args.inputs, cf_report, priors, items, users, sequences, timestamps)
        report["splits"][split] = row
        print(split, {name: round(stats["ndcg@10"] * 100, 4)
                      for name, stats in row["strata"]["all"]["methods"].items()}, flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, report)


if __name__ == "__main__":
    main()
