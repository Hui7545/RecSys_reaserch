"""Evaluate exported Beauty SID prefixes with the full, filtered flat CF teacher."""

import argparse
import sys
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits


HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
ROOT = STUDY.parent
OUTPUT = HERE / "outputs/Beauty"
sys.path.insert(0, str(ROOT / "DeSE-SID-Rank"))
sys.path.insert(1, str(STUDY))

from beauty_data import CACHE, REFERENCE, digest, load_data, processed_dir, read
from cf_only import SPLITS, minimum_lag
from mechanisms import PRIORS, direct_support
from prior import MAX_HISTORY, _transition_graph, build_prior
from provenance import write_json
from ranking import profile


BOOKS = ("original", "se", "teacher", "shuffled", "window", "query", "query_shuffled")
PAIRS = (("query", "se"), ("query", "query_shuffled"), ("window", "se"))
DEPTHS = (3, 4)
BATCH_SIZE = 128
THREADS = 4
RANK_CUTOFF = 20
GROUPS = {
    "all": "All held-out users",
    "direct_support": "Direct transition from any of the last 20 items to the target in the full flat graph",
    "no_direct_support": "No such edge in the full flat graph",
    "lag_1": "Minimum training lag in either direction is 1",
    "lag_2_to_5": "Minimum training lag in either direction is 2 through 5",
    "lag_6_to_16": "Minimum training lag in either direction is 6 through 16",
    "seen_last_forward_adjacent": "Most recent item to target appears as a forward adjacent training pair",
}
METRICS = ("prefix_3_cumulative_lift_bits", "prefix_4_cumulative_lift_bits", "prefix_3_cf_top20",
           "prefix_4_cf_top20", "true_bucket_cf_top1")


class Level:
    def __init__(self, codes, depth):
        _, group, size = np.unique(codes[:, :depth], axis=0, return_inverse=True, return_counts=True)
        order = np.argsort(group, kind="stable")
        self.group = group
        self.members = np.split(order, size.cumsum()[:-1])
        self.size = len(size)


def load_books(items):
    manifest = read(OUTPUT / "summary.json")
    query = read(OUTPUT / "query_results.json")
    if query["initial_sha256"] != manifest["initial_sha256"] or query["prior"] != PRIORS:
        raise ValueError("The query objective and its controls use different archived inputs")
    checksums = {name: manifest["metrics"][name]["sid_sha256"] for name in ("teacher", "shuffled", "window")}
    checksums["original"] = manifest["initial_sha256"]
    checksums["se"] = digest(ROOT / "DeSE-SID-Predictive/outputs/Beauty/se/seed-42/Beauty.sem_ids")
    if "sid_sha256" in query:
        for name in ("query", "query_shuffled"):
            checksums[name] = query["sid_sha256"][name]
    levels, books = {}, {}
    for name in BOOKS:
        path = (REFERENCE if name == "original" else OUTPUT / name) / "Beauty.sem_ids"
        table = read(path)
        codes = np.asarray([table[item] for item in items])
        if (set(table) != set(items) or codes.shape != (len(items), 5) or codes.dtype.kind not in "iu"
                or len(np.unique(codes, axis=0)) != len(items)):
            raise ValueError(f"Invalid unique five-token codebook at {path}")
        checksum = digest(path)
        if name in checksums and checksum != checksums[name]:
            raise ValueError(f"Archived SID hash differs for {name}")
        if name in ("query", "query_shuffled"):
            record = read(path.parent / "training.json")
            for key in ("lambda", "prior", "depths", "initial_sha256", "rounds", "trials", "max_history", "seed"):
                if record[key] != query[key]:
                    raise ValueError(f"Unexpected {key} in {path.parent} training metadata")
        levels[name] = tuple(Level(codes, depth) for depth in DEPTHS)
        books[name] = {"path": str(path), "sha256": checksum, "full_sid_items": len(codes),
                       "prefix_counts": [len(level.members) for level in levels[name]]}
    if any(book["prefix_counts"] != [216, 1222] for book in books.values()):
        raise ValueError("Expected the same depth-3 and depth-4 catalog sizes for all codebooks")
    return levels, books


def support_masks(split, train, items, users, histories, target, prior, adjacent):
    path = STUDY / "outputs" / f"history-support-{split}.npz"
    with np.load(path, allow_pickle=False) as data:
        np.testing.assert_array_equal(data["user"], users)
        np.testing.assert_array_equal(data["target_item"], target)
        np.testing.assert_array_equal(data["target_asin"], np.asarray(items)[target])
        lag = data["minimum_training_lag"]
    np.testing.assert_array_equal(lag, minimum_lag(train, histories, target, len(items), PRIORS["max_lag"]))
    lengths = np.array([len(row) for row in histories])
    supported = direct_support(prior.direct, np.concatenate(histories), lengths, target)
    np.testing.assert_array_equal(supported, lag > 0)
    last = np.array([history[-1] for history in histories])
    forward = np.asarray(adjacent[last, target]).ravel() > 0
    if (forward & (lag != 1)).any():
        raise ValueError("A last-item forward adjacent edge is missing from the direct graph")
    return {"all": np.ones(len(users), dtype=bool), "direct_support": supported, "no_direct_support": ~supported,
            "lag_1": lag == 1, "lag_2_to_5": (lag >= 2) & (lag <= 5), "lag_6_to_16": lag >= 6,
            "seen_last_forward_adjacent": forward}, digest(path)


def prefix_scores(q, p, p_total, seen, target, level):
    # Each catalog item contributes to exactly one bin in its user's row.
    offsets = level.size * np.arange(len(q), dtype=np.intp)[:, None]
    indices = (level.group[None, :] + offsets).ravel()
    mass = np.bincount(indices, weights=q.ravel(), minlength=len(q) * level.size).reshape(len(q), level.size)
    # For the baseline, start from fixed bucket mass and remove that user's seen items.
    prior_mass = np.bincount(level.group, weights=p)
    filtered_prior = np.broadcast_to(prior_mass, mass.shape).copy()
    np.add.at(filtered_prior, (seen[0], level.group[seen[1]]), -p[seen[1]])
    row = np.arange(len(q))
    gold = level.group[target]
    q_mass = mass[row, gold]
    p_mass = filtered_prior[row, gold] / p_total
    if np.any((q_mass <= 0) | (p_mass <= 0)):
        raise ValueError("True prefix was removed by history filtering")
    np.testing.assert_allclose(mass.sum(axis=1), 1.0, rtol=0, atol=1e-12)
    np.testing.assert_allclose(filtered_prior.sum(axis=1), p_total, rtol=0, atol=1e-12)

    # np.unique orders the complete prefix paths lexicographically.
    index = np.arange(mass.shape[1])
    rank = 1 + ((mass > q_mass[:, None]) | ((mass == q_mass[:, None]) & (index < gold[:, None]))).sum(axis=1)
    lift = np.log2(q_mass / p_mass)
    return lift, rank, q_mass, p_mass


def bucket_rank(q, target, members):
    rows = np.arange(len(target))
    counts = np.fromiter((len(items) for items in members), dtype=np.intp, count=len(rows))
    starts = np.r_[0, counts.cumsum()[:-1]]
    row = np.repeat(rows, counts)
    items = np.concatenate(members)
    value = q[row, items]
    truth = q[row, target[row]]
    better = (value > truth) | ((value == truth) & (items < target[row]))
    return 1 + np.add.reduceat(better, starts)


def summarize(groups, results, item_lift, q_true, p_true):
    table = {}
    for key, mask in groups.items():
        n = int(mask.sum())
        record = {"users": n, "fixed_item_distribution": {
            "mean_true_item_cf_probability": float(q_true[mask].mean()),
            "mean_true_item_popularity_probability": float(p_true[mask].mean()),
            "mean_true_item_lift_bits": float(item_lift[mask].mean())}, "methods": {}, "paired_differences": {}}
        selected = {name: {metric: value[mask] for metric, value in values.items()} for name, values in results.items()}
        for name, values in selected.items():
            record["methods"][name] = {metric: float(value.mean()) for metric, value in values.items()}
            record["methods"][name]["top20_counts"] = [int(values[f"prefix_{depth}_cf_top20"].sum()) for depth in DEPTHS]
            record["methods"][name]["true_bucket_cf_top1_count"] = int(values["true_bucket_cf_top1"].sum())
        for a, b in PAIRS:
            difference = {}
            for metric in METRICS:
                left, right = selected[a][metric], selected[b][metric]
                delta = left - right
                mean = float(delta.mean())
                margin = float(1.96 * delta.std(ddof=1) / np.sqrt(n))
                difference[metric] = {"delta": mean, "ci95_users": [mean - margin, mean + margin]}
                if metric.endswith(("top20", "top1")):
                    difference[metric].update(gains=int((delta > 0).sum()), losses=int((delta < 0).sum()))
            record["paired_differences"][f"{a}_minus_{b}"] = difference
        table[key] = record
    return table


def run_split(split, end, items, users, sequences, train, prior, adjacent, books, teacher_lift):
    histories = [row[:end][-MAX_HISTORY:] for row in sequences]
    target = np.array([row[end] for row in sequences])
    groups, support_hash = support_masks(split, train, items, users, histories, target, prior, adjacent)
    n = len(target)
    popular = prior.catalog_mass.astype(np.float64)
    q_true, p_true = np.empty(n), np.empty(n)
    results = {name: {metric: np.empty(n) for metric in METRICS} for name in books}
    error = {name: np.zeros(len(DEPTHS)) for name in books}
    print(f"{split}: scoring {n:,} users with {len(books)} exported SID tables", flush=True)
    for start in range(0, n, BATCH_SIZE):
        batch = slice(start, start + BATCH_SIZE)
        history = histories[batch]
        y = target[batch]
        rows = np.arange(len(y))
        q = prior.score(history).astype(np.float64)
        seen = profile(history, len(items)).nonzero()
        q[seen] = 0.0
        q /= q.sum(axis=1, keepdims=True)
        p_total = popular.sum() - np.bincount(seen[0], weights=popular[seen[1]], minlength=len(y))
        q_true[batch] = q[rows, y]
        p_true[batch] = popular[y] / p_total
        if (q_true[batch] <= 0).any():
            raise ValueError("Target is not eligible in the full-catalog teacher distribution")
        item_lift = np.log2(q_true[batch] / p_true[batch])
        for name, levels in books.items():
            values = results[name]
            for i, (depth, level) in enumerate(zip(DEPTHS, levels, strict=True)):
                lift, rank, q_mass, p_mass = prefix_scores(q, popular, p_total, seen, y, level)
                values[f"prefix_{depth}_cumulative_lift_bits"][batch] = lift
                values[f"prefix_{depth}_cf_top20"][batch] = rank <= RANK_CUTOFF
                tail = np.log2((q_true[batch] / q_mass) / (p_true[batch] / p_mass))
                error[name][i] = max(error[name][i], np.max(np.abs(lift + tail - item_lift)))
                np.testing.assert_allclose(lift + tail, item_lift, rtol=0, atol=1e-12)
            leaf = levels[-1]
            members = [leaf.members[node] for node in leaf.group[y]]
            values["true_bucket_cf_top1"][batch] = bucket_rank(q, y, members) == 1

    summary = summarize(groups, results, np.log2(q_true / p_true), q_true, p_true)
    for name in ("all", "direct_support", "no_direct_support"):
        archived = teacher_lift["splits"][split]["groups"][name]
        expected = np.asarray(archived["codebooks"]["dese"]["mean_cumulative_lift_bits"])[np.array(DEPTHS) - 1]
        values = summary[name]["methods"]["original"]
        np.testing.assert_allclose([values[metric] for metric in METRICS[:2]], expected, rtol=0, atol=1e-12)
        np.testing.assert_allclose(summary[name]["fixed_item_distribution"]["mean_true_item_lift_bits"],
                                   archived["mean_item_lift_bits"], rtol=0, atol=1e-12)
    print(split, {name: [round(values[metric], 6) for metric in METRICS]
                  for name, values in summary["all"]["methods"].items()}, flush=True)
    return {"groups": summary, "support_archive_sha256": support_hash,
            "max_abs_item_lift_identity_error_bits": {name: value.tolist() for name, value in error.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=SPLITS, nargs="+", default=list(SPLITS))
    parser.add_argument("--output", type=Path, default=OUTPUT / "transfer.json")
    args = parser.parse_args()
    with threadpool_limits(limits=THREADS):
        items, users, sequences, _ = load_data()
        train = [row[:-2] for row in sequences]
        levels, books = load_books(items)
        reference = read(STUDY / "outputs/cf_only.json")
        if reference["prior_parameters"] != PRIORS:
            raise ValueError("Flat decoder prior settings have changed")
        prior = build_prior(train, np.zeros((len(items), 5), dtype=np.int32), depth=0, **PRIORS)
        adjacent = _transition_graph(train, len(items), 1, 0.5, 0.0)
        teacher_lift = read(STUDY / "outputs/teacher_lift.json")
        report = {
            "catalog_items": len(items), "codebooks": books, "group_definitions": GROUPS,
            "inputs_sha256": {path.name: digest(path) for path in
                              (CACHE / "Beauty.inter.json", CACHE / "items.json", processed_dir() / "id_mapping.json",
                               STUDY / "outputs/teacher_lift.json")},
            "settings": {"prior_parameters": PRIORS, "prior_depth": 0, "threads": THREADS, "max_history": MAX_HISTORY,
                         "baseline_additive_training_count": 0.5, "prefix_depths": DEPTHS, "top_prefixes": RANK_CUTOFF,
                         "filter": "Zero actual recent item IDs and separately renormalize full CF and popularity",
                         "prefix_ranking": "Each depth independently over all catalog prefixes by filtered CF mass; ties by SID",
                         "bucket_ranking": "Given the true four-token bucket, per-item filtered CF; ties by catalog ID",
                         "paired_interval": "95% normal interval from paired per-user differences on fixed codebooks",
                         "ranking_units": "fractions; multiply differences by 100 for percentage points"},
            "splits": {split: run_split(split, SPLITS[split], items, users, sequences, train, prior, adjacent, levels,
                                        teacher_lift) for split in args.split},
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, report)
    print(args.output)


if __name__ == "__main__":
    main()
