"""Evaluate the frozen flat CF prior with an exact full-catalog Top-10 on CPU."""

import argparse
import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sp


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "DeSE-SID-Rank"))

from audit import BOOTSTRAP_SAMPLES, BOOTSTRAP_SEED, RANK_DIR, TIGER_RUN, metrics, paired_interval, verify_metrics
from beauty_data import OUTPUT, digest, load_data, read, source_hashes
from mechanisms import read_predictions
from prior import MAX_HISTORY, build_prior
from provenance import write_json
from rank import write_arrays
from ranking import profile, top_items


SPLITS = {"val": -2, "test": -1}
METHODS = ("cf_only", "rank_none", "rank_flat_fusion")
COMPARISONS = (("cf_only", "rank_none"), ("rank_flat_fusion", "rank_none"),
               ("rank_flat_fusion", "cf_only"))
BATCH_SIZE = 256


def minimum_lag(train, histories, targets, n_items, max_lag):
    """Find the closest training pair in either direction for any recent history item."""
    lengths = np.array([len(row) for row in histories])
    starts = np.r_[0, lengths.cumsum()[:-1]]
    history = np.concatenate(histories)
    repeated = np.repeat(targets, lengths)
    result = np.zeros(len(targets), dtype=np.uint8)
    for lag in range(1, max_lag + 1):
        eligible = [row for row in train if len(row) > lag]
        if not eligible:
            break
        left = np.concatenate([row[:-lag] for row in eligible])
        right = np.concatenate([row[lag:] for row in eligible])
        pairs = sp.csr_matrix((np.ones(len(left), dtype=bool), (left, right)), shape=(n_items, n_items))
        pairs = pairs.maximum(pairs.T)
        pairs.setdiag(False)
        supported = np.asarray(pairs[history, repeated]).ravel()
        result[(result == 0) & np.logical_or.reduceat(supported, starts)] = lag
    return result


def rank_archive(variant, split, users, catalog, targets, common, flat_config):
    path = RANK_DIR / f"beam-{variant}-{split}.npz"
    report = read(path.with_suffix(".json"))
    settings = {"prior_depth": None, "prior_parameters": {}, "t5_weight": 1.0}
    if variant == "flat":
        settings = {field: flat_config[field] for field in settings}
    if report["split"] != split or report["users"] != len(users) or report["config"] != {**common, **settings}:
        raise ValueError(f"Archived configuration differs for {path}")
    ranked = read_predictions(path, users, catalog, targets)
    verify_metrics(metrics(ranked == targets[:, None]), report["metrics"], str(path))
    with np.load(path, allow_pickle=False) as archive:
        log_p, scores = archive["t5_log_p"], archive["scores"]
    if log_p.shape != ranked.shape or scores.shape != ranked.shape:
        raise ValueError(f"Unexpected score dimensions in {path}")
    return ranked, log_p, scores, digest(path)


def summarize(groups, predictions, targets, direct):
    results = {}
    values = {name: metrics(predictions[name] == targets[:, None]) for name in METHODS}
    for name, keep in groups.items():
        report = {"users": int(keep.sum()), "methods": {}, "paired_differences": {}}
        results[name] = report
        if not keep.any():
            continue
        for method in METHODS:
            report["methods"][method] = {
                **{key: float(row[keep].mean()) for key, row in values[method].items()},
                "hits@10": int(values[method]["recall@10"][keep].sum()),
                "rank1_with_direct_support": float(direct[method][keep, 0].mean()),
                "top10_slots_with_direct_support": float(direct[method][keep].mean()),
            }
        for method, baseline in COMPARISONS:
            a, b = values[method], values[baseline]
            ndcg_a, ndcg_b = a["ndcg@10"][keep], b["ndcg@10"][keep]
            recall_a, recall_b = a["recall@10"][keep], b["recall@10"][keep]
            ndcg_ci = paired_interval(ndcg_a, ndcg_b, np.random.default_rng(BOOTSTRAP_SEED))
            recall_ci = paired_interval(recall_a.astype(float), recall_b.astype(float),
                                        np.random.default_rng(BOOTSTRAP_SEED))
            report["paired_differences"][f"{method}_minus_{baseline}"] = {
                "delta_ndcg@10": ndcg_ci["delta_ndcg@10"],
                "ndcg@10_ci95": ndcg_ci["ci95"],
                "delta_recall@10": float(recall_a.mean() - recall_b.mean()),
                "recall@10_ci95": recall_ci["ci95"],
                "gained_hits": int((recall_a & ~recall_b).sum()),
                "lost_hits": int((recall_b & ~recall_a).sum()),
                "shared_hits": int((recall_a & recall_b).sum()),
                "contribution_to_all_user_delta_ndcg@10": float((ndcg_a - ndcg_b).sum() / len(targets)),
            }
    return results


def evaluate_split(split, end, prior, prior_config, catalog, users, sequences, train, frequency, common, output):
    targets = np.asarray([row[end] for row in sequences], dtype=np.int32)
    histories = [row[:end][-MAX_HISTORY:] for row in sequences]
    min_lag = minimum_lag(train, histories, targets, len(catalog), prior_config["prior_parameters"]["max_lag"])
    groups = {"all": np.ones(len(users), dtype=bool), "lag_1": min_lag == 1,
              "lag_2_to_5": (min_lag >= 2) & (min_lag <= 5), "lag_6_to_16": min_lag >= 6,
              "no_direct_edge": min_lag == 0}
    plain, none_log_p, none_score, none_digest = rank_archive("none", split, users, catalog, targets, common, prior_config)
    fusion, flat_log_p, flat_score, flat_digest = rank_archive("flat", split, users, catalog, targets, common, prior_config)
    np.testing.assert_allclose(none_score, none_log_p, rtol=0, atol=4e-6)
    predictions = {"rank_none": plain, "rank_flat_fusion": fusion,
                   "cf_only": np.empty_like(plain, dtype=np.int32)}
    direct = {method: np.empty(plain.shape, dtype=bool) for method in METHODS}
    cf_scores = np.empty(plain.shape, dtype=np.float32)
    cf_target_score = np.empty(len(users), dtype=np.float32)
    weight = prior_config["t5_weight"]
    for start in range(0, len(users), BATCH_SIZE):
        batch = slice(start, start + BATCH_SIZE)
        history = histories[batch]
        row = np.arange(len(history))
        p = prior.score(history)
        np.testing.assert_allclose(flat_score[batch], weight * flat_log_p[batch] +
                                   np.log(np.take_along_axis(p, fusion[batch], axis=1)), rtol=0, atol=4e-6)
        seen = profile(history, len(catalog)).nonzero()
        p[seen] = 0.0
        cf_target_score[batch] = p[row, targets[batch]]
        predictions["cf_only"][batch] = top_items(p, 10)
        cf_scores[batch] = np.take_along_axis(p, predictions["cf_only"][batch], axis=1)
        graph = (profile(history, len(catalog), decay=prior_config["prior_parameters"]["recency"]) @ prior.direct).tocsr()
        np.testing.assert_array_equal(np.asarray(graph[row, targets[batch]]).ravel() > 0, min_lag[batch] > 0)
        for method, products in predictions.items():
            if (p[row[:, None], products[batch]] <= 0).any():
                raise ValueError(f"Previously seen or zero-mass item in {method} Top-10")
            candidates = products[batch]
            candidate_rows = np.repeat(row, candidates.shape[1])
            direct[method][batch] = np.asarray(graph[candidate_rows, candidates.ravel()]).reshape(candidates.shape) > 0
    cache = output / f"history-support-{split}.npz"
    write_arrays(cache, user=np.asarray(users), target_item=targets, target_asin=np.asarray(catalog)[targets],
                 minimum_training_lag=min_lag, target_train_frequency=frequency[targets],
                 cf_only_preds=predictions["cf_only"], cf_only_scores=cf_scores, cf_target_score=cf_target_score)
    return {"history_support": {"path": cache.name, "sha256": digest(cache)},
            "rank_prediction_sha256": {"rank_none": none_digest, "rank_flat_fusion": flat_digest},
            "strata": summarize(groups, predictions, targets, direct)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "outputs")
    args = parser.parse_args()
    items, users, sequences, _ = load_data()
    common = {"inputs": source_hashes(), "checkpoint": digest(OUTPUT / TIGER_RUN / "checkpoints/best.pth"),
              "beam_size": 20, "exclude_recent": MAX_HISTORY, "catalog_size": len(items)}
    flat_config = read(RANK_DIR / "beam-flat-val.json")["config"]
    parameters = flat_config["prior_parameters"]
    if flat_config["prior_depth"] != 0 or parameters["max_lag"] != 16 or parameters["reverse_weight"] <= 0:
        raise ValueError("Expected the frozen bidirectional flat Rank prior with lag limit 16")
    table = read(OUTPUT / "Beauty.sem_ids")
    codes = np.asarray([table[item] for item in items], dtype=np.int32)
    train = [row[:-2] for row in sequences]
    frequency = np.bincount(np.concatenate(train), minlength=len(items))
    prior = build_prior(train, codes, depth=0, **parameters)
    args.output.mkdir(parents=True, exist_ok=True)
    report = {"rank_cache_config": common, "prior_parameters": parameters, "rank_fusion_t5_weight": flat_config["t5_weight"],
              "prior_fit": "all histories excluding the last two interactions per user",
              "flat_cf_only": "exact item-level Top-10 by the prior, with recent items zeroed and ties by catalog ID",
              "pairing": {"unit": "user", "interval": "percentile bootstrap", "samples": BOOTSTRAP_SAMPLES,
                          "seed": BOOTSTRAP_SEED},
              "minimum_training_lag": "minimum training lag in either direction between any of the last 20 items and target, 0 if absent",
              "splits": {}}
    for split, end in SPLITS.items():
        report["splits"][split] = evaluate_split(split, end, prior, flat_config, items, users, sequences, train, frequency,
                                                  common, args.output)
        totals = report["splits"][split]["strata"]["all"]["methods"]
        print(split, {name: round(record["ndcg@10"] * 100, 4) for name, record in totals.items()}, flush=True)
    write_json(args.output / "cf_only.json", report)


if __name__ == "__main__":
    main()
