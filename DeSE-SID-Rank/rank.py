"""Fit on cross-fitted training events and rank the candidates of each user."""

import argparse
from pathlib import Path

import numpy as np

from beauty_data import OUTPUT, digest, load_data, read
from provenance import feature_provenance, verify_cache, write_cache, write_json


RANK_DIR = OUTPUT / "ranking"
SHORTLIST = 48
PARAMS = dict(objective="binary", num_leaves=7, min_data_in_leaf=100, learning_rate=0.08,
              feature_fraction=0.9, lambda_l2=6, scale_pos_weight=4.0, seed=42,
              num_threads=6, force_col_wise=True, verbosity=-1)
ROUNDS = 380
VARIANTS = ("graph", "no_tree_features")


def write_arrays(path, **data):
    temp = path.with_suffix(".part.npz")
    np.savez_compressed(temp, **data)
    temp.replace(path)


def summarize(pred, gold):
    if len(pred) != len(gold) or pred.shape[1] < 10:
        raise ValueError("Expected at least ten predictions for every target")
    hit = pred[:, :10] == gold[:, None]
    if np.any(np.diff(np.sort(pred[:, :10], axis=1), axis=1) == 0):
        raise ValueError("Duplicate product in Top 10")
    metrics = {}
    for k in (5, 10):
        metrics[f"recall@{k}"] = float(hit[:, :k].any(axis=1).mean())
        metrics[f"ndcg@{k}"] = float((hit[:, :k] @ (1 / np.log2(np.arange(2, k + 2)))).mean())
    metrics["hits@10"] = int(hit.sum())
    return metrics


def shortlist(row, item, score, count):
    sizes = np.bincount(row, minlength=count)
    if len(sizes) != count or sizes.min() < SHORTLIST or not np.isfinite(score).all():
        raise ValueError("Insufficient candidate coverage or invalid scores")
    starts = sizes.cumsum() - sizes
    ordered = np.lexsort((item, -score, row))
    keep = ordered[starts[:, None] + np.arange(SHORTLIST)]
    return item[keep], score[keep]


def ranker_hashes():
    return {f"{variant}.txt": digest(RANK_DIR / f"{variant}.txt") for variant in VARIANTS}


def verify_ranked_cache(cache, split):
    """Check a shortlist against this run's input and ranker files and return its checksum."""
    path = cache / f"{split}-ranked.npz"
    provenance = feature_provenance()
    feature_cache = verify_cache(cache / f"{split}.npz", {**provenance, "split": split})
    training = read(RANK_DIR / "training.json")
    models = ranker_hashes()
    if training.get("provenance") != provenance or training.get("ranker_models") != models:
        raise ValueError("Ranker provenance mismatch. Fit the ranker again using a fresh training cache.")
    expected = {**provenance, "split": split, "ranker_models": models,
                "training_cache_sha256": training["training_cache_sha256"],
                "feature_cache_sha256": feature_cache["sha256"],
                "ranking_code_sha256": digest(Path(__file__)), "shortlist": SHORTLIST}
    return verify_cache(path, expected)["sha256"]


def train_models(cache):
    import lightgbm as lgb

    provenance = feature_provenance()
    path = cache / "train.npz"
    training = verify_cache(path, {**provenance, "split": "train"})
    with np.load(path, allow_pickle=False) as data:
        names, values, target = data["names"].tolist(), data["x"], data["y"]
    metadata = {"params": PARAMS, "rounds": ROUNDS, "lightgbm": lgb.__version__,
                "rows": len(target), "positives": int(target.sum()), "folds": 3, "features": names,
                "provenance": provenance, "training_cache_sha256": training["sha256"]}
    for variant in VARIANTS:
        columns = [j for j, key in enumerate(names) if variant == "graph" or not key.startswith("tree_")]
        dataset = lgb.Dataset(values[:, columns], target, feature_name=[names[j] for j in columns])
        model = lgb.train(PARAMS, dataset, num_boost_round=ROUNDS)
        tmp = RANK_DIR / f"{variant}.part.txt"
        model.save_model(str(tmp))
        tmp.replace(RANK_DIR / f"{variant}.txt")
        print("Saved", variant, flush=True)
    metadata["ranker_models"] = ranker_hashes()
    write_json(RANK_DIR / "training.json", metadata)


def score_candidates(cache, split):
    import lightgbm as lgb

    provenance = feature_provenance()
    path = cache / f"{split}.npz"
    candidate_data = verify_cache(path, {**provenance, "split": split})
    training = read(RANK_DIR / "training.json")
    models = ranker_hashes()
    if training.get("provenance") != provenance or training.get("ranker_models") != models:
        raise ValueError("Ranker provenance mismatch. Fit the ranker again using a fresh training cache.")
    with np.load(path, allow_pickle=False) as data:
        row, item, values, names = data["row"], data["item"], data["x"], data["names"].tolist()
    _, users, sequences, _ = load_data()
    if names != training["features"]:
        raise ValueError("Candidate schema differs from the training schema")
    # Retain the same candidate union for the feature ablation. Direct and smoothed
    # prior top tens are contained because retrieval takes at least 32 from each.
    pred = {}
    for key in ("flat", "tree_prior"):
        ranked, prior_value = shortlist(row, item, values[:, names.index(key)], len(users))
        pred[key] = ranked if key == "tree_prior" else ranked[:, :10]
        if key == "tree_prior":
            tree_log_p = np.log(prior_value)
    for key in ("no_tree_features", "graph"):
        model = lgb.Booster(model_file=str(RANK_DIR / f"{key}.txt"))
        columns = [names.index(name) for name in model.feature_name()]
        raw = model.predict(values[:, columns], raw_score=True, num_threads=6)
        ranked, logits = shortlist(row, item, raw, len(users))
        pred[key] = ranked
        if key == "graph":
            graph_score = logits
    end = -2 if split == "val" else -1
    for row_index, seq in enumerate(sequences):
        if np.isin(pred["graph"][row_index], seq[:end][-20:]).any():
            raise ValueError("An already observed item entered the shortlist")
    metadata = {**provenance, "split": split, "ranker_models": models,
                "training_cache_sha256": training["training_cache_sha256"],
                "feature_cache_sha256": candidate_data["sha256"], "ranking_code_sha256": digest(Path(__file__)),
                "shortlist": SHORTLIST}
    write_cache(cache / f"{split}-ranked.npz",
                {"user": np.asarray(users), "score": graph_score, "tree_log_p": tree_log_p, **pred},
                metadata, compressed=True)
    if split == "val":
        gold = np.array([s[-2] for s in sequences])
        report = {key: summarize(result, gold) for key, result in pred.items()}
        report["shortlist_coverage"] = float((pred["graph"] == gold[:, None]).any(axis=1).mean())
        write_json(RANK_DIR / "validation.json", report)
        print(report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["train", "val", "test"])
    parser.add_argument("--cache", type=Path, required=True)
    args = parser.parse_args()
    RANK_DIR.mkdir(parents=True, exist_ok=True)
    if args.stage == "train":
        train_models(args.cache)
    else:
        score_candidates(args.cache, args.stage)


if __name__ == "__main__":
    main()
