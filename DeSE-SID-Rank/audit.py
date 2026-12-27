"""Independently verify Beauty test predictions and pair NDCG differences by user."""

import json

import numpy as np

from beauty_data import BASE, OUTPUT, digest, load_data, read, source_hashes
from prior import MAX_HISTORY, build_prior


RANK_DIR = OUTPUT / "ranking"
TIGER_RUN = "tiger/seed-42"
HISTORICAL = BASE.parent / "DeSE-SID-swing" / "scheme4_k30_weight0.8"
METHODS = ("flat", "tree_prior", "prior_t5", "no_tree_features", "graph", "hybrid")
COMPARISONS = (
    ("tree_prior", "flat"),
    ("graph", "no_tree_features"),
    ("prior_t5", "tree_prior"),
    ("hybrid", "graph"),
    ("tiger_beam20", "historical_tiger_beam20"),
    ("hybrid", "historical_tiger_beam20"),
    ("beam_tree", "beam_flat"),
    ("beam_tree", "beam_none"),
    ("beam_none", "tiger_beam20"),
    ("beam_tree", "historical_tiger_beam20"),
    ("beam_tree", "tree_prior"),
)
DISCOUNT = 1 / np.log2(np.arange(2, 12))
BOOTSTRAP_SEED = 42
BOOTSTRAP_SAMPLES = 10_000


def metrics(hit):
    """Return per-user metrics in the original order, with one relevant item."""
    if hit.shape[1] != 10 or np.any(hit.sum(axis=1) > 1):
        raise ValueError("Expected ten ranks and at most one hit per user")
    values = {}
    for k in (5, 10):
        values[f"recall@{k}"] = hit[:, :k].any(axis=1)
        values[f"ndcg@{k}"] = np.sum(hit[:, :k] * DISCOUNT[:k], axis=1)
    return values


def verify_metrics(values, report, name):
    summary = {k: float(v.mean()) for k, v in values.items()}
    summary["hits@10"] = int(values["recall@10"].sum())
    for key, value in summary.items():
        if key == "hits@10" and key not in report:
            continue
        np.testing.assert_allclose(value, report[key], rtol=0, atol=1e-8, err_msg=f"{name} {key}")
    return summary


def verify_tiger(folder, items, users, target):
    run = folder / TIGER_RUN
    config = read(run / "effective-config.json")
    if config["split_sizes"]["test"] != len(users) or config["num_beams"] != 20:
        raise ValueError(f"Expected full test split and beam width 20 in {run}")
    codebook = read(folder / "Beauty.sem_ids")
    codes = np.array([codebook[item] for item in items])
    sizes = np.asarray(config["rq_codebook_size"])
    if (config.get("share_n_codebooks", 1) != 1 or config.get("deduplicate_on_load")
            or config.get("deduplicate_on_creation") or codes.shape != (len(items), len(sizes))
            or len(codebook) != len(items) or (codes < 0).any() or (codes >= sizes).any()):
        raise ValueError(f"Unexpected TIGER codebook format in {folder}")
    offsets = np.r_[0, sizes[:-1].cumsum()] + 1
    tokens = codes + offsets
    eos = int(sizes.sum()) + config["n_user_tokens"] + 1
    token_to_item = {tuple(path): i for i, path in enumerate(tokens)}
    if len(token_to_item) != len(items):
        raise ValueError(f"Ambiguous TIGER SIDs in {folder}")
    path = run / "test-predictions.npz"
    with np.load(path, allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive["user"], users)
        np.testing.assert_array_equal(archive["target_asin"], np.asarray(items)[target])
        np.testing.assert_array_equal(archive["target_item_id"], target + 1)
        np.testing.assert_array_equal(archive["target_sid_tokens"], np.c_[tokens[target], np.full(len(users), eos)])
        preds = archive["preds"]
        if preds.shape != (len(users), 10, len(sizes)) or not np.issubdtype(preds.dtype, np.integer):
            raise ValueError(f"Invalid TIGER prediction shape or dtype in {path}")
        np.testing.assert_array_equal(archive["collision_cnts"], np.ones(preds.shape[:2]))
        # Preserve beam positions for paths that do not map to any catalog item.
        item_ids = np.array([token_to_item.get(tuple(p), -1) for p in preds.reshape(-1, len(sizes))])
        item_ids = item_ids.reshape(len(users), 10)
        ordered = np.sort(item_ids, axis=1)
        if np.any((ordered[:, 1:] >= 0) & (np.diff(ordered, axis=1) == 0)):
            raise ValueError(f"Duplicate product in TIGER predictions in {path}")
        values = metrics(item_ids == target[:, None])
        for key, value in values.items():
            np.testing.assert_allclose(value, archive[key], rtol=0, atol=1e-7, err_msg=f"{path} {key}")
    report = read(run / "command-result.json")["test_results"]
    summary = verify_metrics(values, report, str(run))
    summary["invalid_beam_paths@10"] = int((item_ids == -1).sum())
    return values, summary


def verify_ranking(items, users, target, report):
    values, summaries, ranks = {}, {}, {}
    with np.load(RANK_DIR / "test-predictions.npz", allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive["user"], users)
        np.testing.assert_array_equal(archive["target_item"], target)
        np.testing.assert_array_equal(archive["target_asin"], np.asarray(items)[target])
        for method in METHODS:
            preds = archive[method]
            if (preds.ndim != 2 or preds.shape[0] != len(users) or preds.shape[1] < 10
                    or not np.issubdtype(preds.dtype, np.integer)
                    or (preds < 0).any() or (preds >= len(items)).any()):
                raise ValueError(f"Invalid product rankings in {method}")
            if np.any(np.diff(np.sort(preds, axis=1), axis=1) == 0):
                raise ValueError(f"Duplicate product in {method}")
            ranks[method] = preds
            hit = preds == target[:, None]
            values[method] = metrics(hit[:, :10])
            summaries[method] = verify_metrics(values[method], report[method], method)
            summaries[method][f"coverage@{preds.shape[1]}"] = float(hit.any(axis=1).mean())
        fusion = read(RANK_DIR / "fusion.json")
        for method, source, field in (("prior_t5", "tree_prior", "tree_log_p"), ("hybrid", "graph", "score")):
            candidate = ranks[source]
            weight = fusion[method]["weight"]
            ranking_score, log_p = archive[field], archive[f"{method}_t5_log_p"]
            if (ranking_score.shape != candidate.shape or log_p.shape != candidate.shape
                    or not np.isfinite(ranking_score).all() or not np.isfinite(log_p).all()
                    or not np.isfinite(weight)):
                raise ValueError(f"Invalid fusion scores for {method}")
            combined = ranking_score + weight * log_p
            expected = np.lexsort((candidate, -combined), axis=1)[:, :10]
            np.testing.assert_array_equal(ranks[method], np.take_along_axis(candidate, expected, axis=1))
    return values, summaries


def paired_interval(test, baseline, rng):
    difference = test - baseline
    # Drawing counts for identical values is equivalent to resampling paired users.
    values, counts = np.unique(difference, return_counts=True)
    weights = rng.multinomial(len(difference), counts / len(difference), size=BOOTSTRAP_SAMPLES)
    means = weights @ values / len(difference)
    return {"delta_ndcg@10": float(difference.mean()), "ci95": np.quantile(means, [0.025, 0.975]).tolist()}


def verify_beam(items, users, sequences):
    """Check the complete-catalog trie outputs and their prior/T5 scores."""
    checkpoint = digest(OUTPUT / TIGER_RUN / "checkpoints/best.pth")
    expected_common = {"inputs": source_hashes(), "checkpoint": checkpoint, "beam_size": 20,
                       "exclude_recent": MAX_HISTORY, "catalog_size": len(items)}
    train = [seq[:-2] for seq in sequences]
    table = read(OUTPUT / "Beauty.sem_ids")
    codes = np.asarray([table[item] for item in items], dtype=np.int32)
    params = dict(smoothing=50.0, recency=0.6, max_lag=16, decay=0.5, reverse_weight=0.35)
    values, summaries, validation = {}, {}, {}
    for variant, depth in (("tree", 4), ("flat", 0), ("none", None)):
        name = f"beam_{variant}"
        weight = 1.0 if depth is None else 0.3
        expected = {**expected_common, "prior_depth": depth, "t5_weight": weight,
                    "prior_parameters": {} if depth is None else params}
        prior = None if depth is None else build_prior(train, codes, depth=depth, **params)
        for split, end in (("val", -2), ("test", -1)):
            path = RANK_DIR / f"beam-{variant}-{split}.npz"
            report = read(path.with_suffix(".json"))
            if report["split"] != split or report["users"] != len(users) or report["config"] != expected:
                raise ValueError(f"Invalid configuration for {name} {split}")
            histories = [seq[:end][-MAX_HISTORY:] for seq in sequences]
            gold = np.asarray([seq[end] for seq in sequences])
            with np.load(path, allow_pickle=False) as archive:
                np.testing.assert_array_equal(archive["user"], users)
                np.testing.assert_array_equal(archive["target_item"], gold)
                np.testing.assert_array_equal(archive["target_asin"], np.asarray(items)[gold])
                pred, log_p, score = archive["preds"], archive["t5_log_p"], archive["scores"]
            if (pred.shape != (len(users), 10) or not np.issubdtype(pred.dtype, np.integer)
                    or (pred < 0).any() or (pred >= len(items)).any()
                    or np.any(np.diff(np.sort(pred, axis=1), axis=1) == 0)
                    or log_p.shape != pred.shape or score.shape != pred.shape
                    or not np.isfinite(log_p).all() or not np.isfinite(score).all()
                    or (log_p > 0).any() or (np.diff(score, axis=1) > 0).any()):
                raise ValueError(f"Invalid catalog predictions for {name} {split}")
            for start in range(0, len(users), 256):
                batch = slice(start, start + 256)
                history = histories[batch]
                candidates = pred[batch]
                for products, seen in zip(candidates, history, strict=True):
                    if (products[:, None] == seen).any():
                        raise ValueError(f"Observed item appears in {name} {split}")
                expected_score = weight * log_p[batch]
                if prior is not None:
                    mass = np.take_along_axis(prior.score(history), candidates, axis=1)
                    expected_score += np.log(mass)
                np.testing.assert_allclose(score[batch], expected_score, rtol=0, atol=4e-6)
            metrics_by_user = metrics(pred == gold[:, None])
            summary = verify_metrics(metrics_by_user, report["metrics"], f"{name} {split}")
            if split == "val":
                validation[name] = summary
            else:
                values[name], summaries[name] = metrics_by_user, summary
    return values, summaries, validation


def main():
    items, users, sequences, _ = load_data()
    if len(users) != 22_363 or len(set(users)) != len(users) or len(sequences) != len(users):
        raise ValueError("Expected all 22,363 distinct Beauty test users")
    target = np.array([seq[-1] for seq in sequences])
    report = read(RANK_DIR / "test.json")
    values, summaries = verify_ranking(items, users, target, report)
    for name, folder in (("tiger_beam20", OUTPUT), ("historical_tiger_beam20", HISTORICAL)):
        values[name], summaries[name] = verify_tiger(folder, items, users, target)
    verify_metrics(values["tiger_beam20"], report["tiger_beam20"], "tiger_beam20")
    beam_values, beam_summaries, beam_validation = verify_beam(items, users, sequences)
    values.update(beam_values)
    summaries.update(beam_summaries)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    comparisons = {
        f"{test}_vs_{baseline}": paired_interval(values[test]["ndcg@10"], values[baseline]["ndcg@10"], rng)
        for test, baseline in COMPARISONS
    }
    result = {
        "users": len(users), "unit": "fraction", "historical_baseline": str(HISTORICAL / TIGER_RUN),
        "metrics": summaries, "paired_ndcg@10": comparisons,
        "beam_validation": beam_validation,
        "interval": {"method": "paired user percentile bootstrap", "seed": BOOTSTRAP_SEED,
                     "resamples": BOOTSTRAP_SAMPLES, "level": 0.95},
    }
    path = RANK_DIR / "audit.json"
    temporary = path.with_suffix(".part.json")
    temporary.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)
    print(path)


if __name__ == "__main__":
    main()
