"""Measure history and candidate information loss in exact flat CF on CPU."""

import argparse
import sys
from pathlib import Path

import numpy as np
from scipy import sparse


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "DeSE-SID-Rank"))

from audit import BOOTSTRAP_SAMPLES, BOOTSTRAP_SEED, metrics, paired_interval, verify_metrics
from beauty_data import CACHE, REFERENCE, digest, load_data, processed_dir, read
from cf_only import SPLITS, minimum_lag
from prior import MAX_HISTORY, build_prior
from provenance import write_json
from ranking import profile, top_items


BATCH_SIZE = 256
DEPTHS = (4, 3, 2, 1)
GROUP_DEFINITIONS = {
    "all": "All held-out users",
    "direct_support": "Positive edge from any of the last 20 true items to the target in the original flat graph",
    "no_direct_support": "No such edge in the original flat graph",
    "lag_1": "Minimum training lag in either direction is 1",
    "lag_2_to_5": "Minimum training lag in either direction is 2 through 5",
    "lag_6_to_16": "Minimum training lag in either direction is 6 through 16",
}


class PrefixPool:
    """Fixed catalog groups and the popularity-weighted CF row for each group."""

    def __init__(self, codes, depth, prior, recency):
        _, group, size = np.unique(codes[:, :depth], axis=0, return_inverse=True, return_counts=True)
        self.group = group
        self.size = size
        self.recency = recency
        self.order = np.argsort(group, kind="stable")
        self.starts = np.r_[0, size.cumsum()[:-1]]
        p0 = prior.catalog_mass.astype(np.float64)
        self.popular = p0 / np.bincount(group, weights=p0)[group]
        self.uniform = 1.0 / size[group]
        # Pool each already-smoothed transition probability row, not raw counts.
        membership = sparse.csr_matrix((self.popular, (group, np.arange(len(group)))),
                                       shape=(len(size), len(group)))
        direct = (membership @ prior.direct).toarray()
        backoff = membership @ prior.backoff
        direct += backoff * p0
        self.q = direct
        np.testing.assert_allclose(self.q.sum(axis=1), 1.0, rtol=0, atol=1e-6)
        np.testing.assert_allclose(np.bincount(group, weights=self.popular), 1.0, rtol=0, atol=1e-12)

        # Check full bucket mixtures by explicit enumeration, including extremes.
        for bucket in np.unique([0, self.size.argmin(), self.size.argmax(), len(size) - 1]):
            items = np.flatnonzero(group == bucket)
            q = prior.direct[items].toarray() + prior.backoff[items] * p0
            np.testing.assert_allclose(self.q[bucket], self.popular[items] @ q, rtol=0, atol=1e-15)
        pool_matrix = sparse.csr_matrix((np.ones(len(group)), (np.arange(len(group)), group)))
        example = self.q[:1]
        for weight in self.popular, self.uniform:
            recovered = self.pool_candidates(example, weight) @ pool_matrix
            np.testing.assert_allclose(recovered, example @ pool_matrix, rtol=1e-12, atol=1e-15)

    def history_scores(self, histories):
        bucket_history = [self.group[items] for items in histories]
        mixture = profile(bucket_history, len(self.size), decay=self.recency)
        scores = mixture @ self.q
        return scores / scores.sum(axis=1, keepdims=True)

    def pool_candidates(self, probabilities, weight):
        sorted_prob = np.ascontiguousarray(probabilities[:, self.order], dtype=np.float64)
        mass = np.add.reduceat(sorted_prob, self.starts, axis=1)
        pooled = np.take(mass, self.group, axis=1) * weight
        return pooled


def variants(depth):
    return {"history": f"history_d{depth}", "candidate": f"candidate_d{depth}_popular",
            "both": f"both_d{depth}_popular"}


def pair_report(test, baseline, selected, total):
    a, b = test["recall@10"][selected], baseline["recall@10"][selected]
    ndcg_a, ndcg_b = test["ndcg@10"][selected], baseline["ndcg@10"][selected]
    ndcg = paired_interval(ndcg_a, ndcg_b, np.random.default_rng(BOOTSTRAP_SEED))
    recall = paired_interval(a.astype(float), b.astype(float), np.random.default_rng(BOOTSTRAP_SEED))
    return {"delta_ndcg@10": ndcg["delta_ndcg@10"], "ndcg@10_ci95": ndcg["ci95"],
            "delta_recall@10": recall["delta_ndcg@10"], "recall@10_ci95": recall["ci95"],
            "gained_hits": int((a & ~b).sum()), "lost_hits": int((b & ~a).sum()),
            "shared_hits": int((a & b).sum()),
            "contribution_to_all_user_delta_ndcg@10": float((ndcg_a - ndcg_b).sum() / total)}


def summarize_groups(groups, predictions, target, edges, pairs):
    values = {name: metrics(products == target[:, None]) for name, products in predictions.items()}
    result = {}
    for key, selected in groups.items():
        methods = {}
        for name, rows in values.items():
            methods[name] = {field: float(value[selected].mean()) for field, value in rows.items()}
            methods[name]["hits@10"] = int(rows["recall@10"][selected].sum())
            methods[name]["rank1_with_original_direct_support"] = float(edges[name][selected, 0].mean())
            methods[name]["top10_slots_with_original_direct_support"] = float(edges[name][selected].mean())
        result[key] = {"users": int(selected.sum()), "methods": methods, "paired_differences": {
            f"{name}_minus_{ref}": pair_report(values[name], values[ref], selected, len(target))
            for name, ref in pairs}}
    return result


def evaluate_split(split, n_items, users, sequences, train, prior, pools, reference, prior_parameters):
    histories = [row[:SPLITS[split]][-MAX_HISTORY:] for row in sequences]
    target = np.asarray([row[SPLITS[split]] for row in sequences])
    info = reference["splits"][split]
    path = HERE / "outputs" / info["history_support"]["path"]
    if digest(path) != info["history_support"]["sha256"]:
        raise ValueError(f"Unexpected archived CF baseline at {path}")
    with np.load(path, allow_pickle=False) as records:
        np.testing.assert_array_equal(records["user"], users)
        np.testing.assert_array_equal(records["target_item"], target)
        baseline = records["cf_only_preds"]
        lag = records["minimum_training_lag"]
    np.testing.assert_array_equal(lag, minimum_lag(train, histories, target, n_items, prior_parameters["max_lag"]))
    groups = {"all": np.ones(len(users), dtype=bool), "direct_support": lag > 0,
              "no_direct_support": lag == 0, "lag_1": lag == 1, "lag_2_to_5": (lag >= 2) & (lag <= 5),
              "lag_6_to_16": lag >= 6}
    primary = ("cf_only", "history_d4", "candidate_d4_popular", "both_d4_popular",
               "candidate_d4_uniform", "both_d4_uniform")
    names = [*primary, *(name for depth in pools if depth != 4 for name in variants(depth).values())]
    predictions = {name: np.empty_like(baseline) for name in names}
    edges = {name: np.empty_like(baseline, dtype=bool) for name in names}
    print(f"{split}: scoring {len(users):,} full catalogs", flush=True)
    for start in range(0, len(users), BATCH_SIZE):
        batch = slice(start, start + BATCH_SIZE)
        history = histories[batch]
        row = np.arange(len(history))
        true_profile = profile(history, n_items, decay=prior_parameters["recency"])
        seen = true_profile.nonzero()
        original_edges = true_profile @ prior.direct
        np.testing.assert_array_equal(np.asarray(original_edges[row, target[batch]]).ravel() > 0, lag[batch] > 0)
        q_item = prior.score(history)

        def rank(name, probability):
            # Filtering uses actual item IDs, even in the pooled scoring runs.
            np.testing.assert_allclose(probability.sum(axis=1), 1.0, rtol=0, atol=1e-6)
            probability = probability.copy()
            probability[seen] = 0.0
            products = top_items(probability, 10)
            if (probability[row[:, None], products] <= 0).any():
                raise ValueError(f"Seen or zero-mass product in {name} Top-10")
            predictions[name][batch] = products
            edges[name][batch] = np.asarray(original_edges[np.repeat(row, 10), products.ravel()]).reshape(-1, 10) > 0

        rank("cf_only", q_item)
        for depth, pool in pools.items():
            q_history = pool.history_scores(history)
            method = variants(depth)
            rank(method["history"], q_history)
            rank(method["candidate"], pool.pool_candidates(q_item, pool.popular))
            rank(method["both"], pool.pool_candidates(q_history, pool.popular))
            if depth == 4:
                rank("candidate_d4_uniform", pool.pool_candidates(q_item, pool.uniform))
                rank("both_d4_uniform", pool.pool_candidates(q_history, pool.uniform))
    np.testing.assert_array_equal(predictions["cf_only"], baseline)
    print(f"{split}: original Top 10 reproduced, computing paired intervals", flush=True)
    verify_metrics(metrics(baseline == target[:, None]), info["strata"]["all"]["methods"]["cf_only"], split)

    pairs = [(name, "cf_only") for name in names if name != "cf_only"]
    for depth in pools:
        method = variants(depth)
        pairs.extend((method["both"], method[side]) for side in ("history", "candidate"))
    pairs.extend((("candidate_d4_uniform", "candidate_d4_popular"), ("both_d4_uniform", "both_d4_popular")))
    result = summarize_groups(groups, predictions, target, edges, pairs)
    methods = result["all"]["methods"]
    print(split, {key: round(100 * value["ndcg@10"], 4) for key, value in methods.items()}, flush=True)
    return {"original_baseline_archive": {"path": str(path), "sha256": digest(path), "top10_predictions_match": True},
            "groups": result}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "outputs/pooling.json")
    args = parser.parse_args()
    items, users, sequences, _ = load_data()
    path = REFERENCE / "Beauty.sem_ids"
    table = read(path)
    codes = np.asarray([table[item] for item in items])
    if set(table) != set(items) or codes.shape != (len(items), 5) or len(np.unique(codes, axis=0)) != len(items):
        raise ValueError("Expected the unambiguous original DeSE SID table")
    checksum = digest(path)
    if checksum != read(REFERENCE / "tiger/seed-42/effective-config.json")["sid_file"]["sha256"]:
        raise ValueError("Original DeSE SID table does not match its archived run")

    reference = read(HERE / "outputs/cf_only.json")
    prior_parameters = reference["prior_parameters"]
    train = [row[:-2] for row in sequences]
    prior = build_prior(train, codes, depth=0, **prior_parameters)
    pools = {depth: PrefixPool(codes, depth, prior, prior_parameters["recency"]) for depth in DEPTHS}
    result = {
        "units": "fractions unless counts are given",
        "codebook": {"path": str(path), "sha256": checksum, "unique_sids": len(codes),
                     "prefix_counts": {depth: len(pool.size) for depth, pool in pools.items()}},
        "catalog_size": len(items),
        "inputs_sha256": {path.name: digest(path) for path in
                          (CACHE / "Beauty.inter.json", CACHE / "items.json", processed_dir() / "id_mapping.json")},
        "settings": {"prior_parameters": prior_parameters, "prior_depth": 0, "max_history": MAX_HISTORY,
                     "fit": "training only, excluding each user's final two events",
                     "history_pool": "mix smoothed item transition rows by training count plus 0.5 within each prefix",
                     "candidate_pool": "sum full item probabilities by prefix, then distribute by training count plus 0.5 or uniformly",
                     "mask": "after pooling, zero each true recent item ID and keep other products eligible",
                     "ranking": "exact Top-10 by scores descending, with ties resolved by increasing item ID",
                     "ci95": {"method": "paired percentile user bootstrap", "samples": BOOTSTRAP_SAMPLES, "seed": BOOTSTRAP_SEED}},
        "group_definitions": GROUP_DEFINITIONS,
        "splits": {split: evaluate_split(split, len(items), users, sequences, train, prior, pools, reference, prior_parameters)
                   for split in SPLITS},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, result)


if __name__ == "__main__":
    main()
