"""Audit cached Beauty probe metrics by the closest supported training lag."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
REFERENCES = ("original", "se")
BOOKS = (*REFERENCES, "window", "prefix_teacher", "prefix_shuffled", "cf_4", "shuffled_cf_4",
         "popularity", "truth", "query", "query_shuffled")
PREFIX_PAIRS = (("prefix_teacher", "se"), ("prefix_shuffled", "se"), ("window", "se"),
                ("prefix_teacher", "prefix_shuffled"), ("prefix_teacher", "window"),
                ("query", "se"), ("query_shuffled", "se"), ("query", "query_shuffled"), ("query", "window"))
SUPPORT = {"validation": "history-support-val.npz", "test": "history-support-test.npz"}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, values):
    path.write_text(json.dumps(values, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def read_support(path, count):
    with np.load(path, allow_pickle=False) as data:
        user, target, lag = (data[key] for key in ("user", "target_item", "minimum_training_lag"))
    if (user.shape != (count,) or target.shape != user.shape or lag.shape != user.shape
            or len(np.unique(user)) != count or lag.dtype.kind not in "iu" or ((lag < 0) | (lag > 16)).any()):
        raise ValueError(f"Invalid Beauty support cache: {path}")
    return user, target, lag


def load_predictions(directory, manifest, seeds, metrics, split, user, target):
    rows = {}
    for name in BOOKS:
        predictions = []
        files = manifest["codebooks"][name]["user_results"]
        for seed in seeds:
            path = directory / files[str(seed)][split]
            with np.load(path, allow_pickle=False) as data:
                if not np.array_equal(data["user"], user) or not np.array_equal(data["target_item"], target):
                    raise ValueError(f"Support and probe users or target items are not aligned: {path}")
                values = np.stack([data[key] for key in metrics])
                if values.shape != (len(metrics), len(user)) or not np.isfinite(values).all():
                    raise ValueError(f"Invalid probe metrics: {path}")
                ranks = data["rank"]
                np.testing.assert_array_equal(data["ndcg10"], np.where(ranks <= 10, 1 / np.log2(ranks + 1.), 0))
            expected = [manifest[split][name]["by_seed"][str(seed)][key] for key in metrics]
            np.testing.assert_allclose(values.mean(axis=-1), expected, rtol=0, atol=1e-12,
                                       err_msg=f"Metrics differ from the probe manifest: {path}")
            predictions.append(values)
        rows[name] = np.stack(predictions)
    return rows


def pair_summary(rows, seeds, metrics):
    """Rebuild the full paired report using the metrics saved for each seed and user."""
    comparisons = {}
    for a, b in PREFIX_PAIRS:
        delta = rows[a] - rows[b]
        user_mean = delta.mean(axis=0)
        mean = user_mean.mean(axis=1)
        margin = 1.96 * user_mean.std(axis=1, ddof=1) / np.sqrt(user_mean.shape[1])
        comparisons[f"{a}_minus_{b}"] = {
            key: {"delta": float(mean[i]), "ci95_users": [float(mean[i] - margin[i]), float(mean[i] + margin[i])],
                  "delta_by_seed": dict(zip(map(str, seeds), delta[:, i, :].mean(axis=1).tolist()))}
            for i, key in enumerate(metrics)
        }
    return comparisons


def matches_saved_pairs(saved, rebuilt):
    """Compare every archived estimate, allowing the current report to add pairs."""
    if set(saved) != set(rebuilt):
        return False
    for key, value in saved.items():
        if key in SUPPORT:
            if any(rebuilt[key].get(pair) != stats for pair, stats in value.items()):
                return False
        elif rebuilt[key] != value:
            return False
    return True


def strata_summary(rows, lag, seeds, ndcg_index):
    masks = {"all": np.ones(len(lag), dtype=bool), "lag_1": lag == 1,
             "lag_2_to_5": (lag >= 2) & (lag <= 5), "lag_6_to_16": lag >= 6,
             "no_direct_edge": lag == 0}
    np.testing.assert_array_equal(np.sum(list(masks.values())[1:], axis=0), np.ones(len(lag)))
    ndcg = {name: predictions[:, ndcg_index, :] for name, predictions in rows.items()}
    summary = {}
    for group, mask in masks.items():
        share = float(mask.mean())
        scores = {name: values[:, mask].mean(axis=1) for name, values in ndcg.items()}
        comparisons = {}
        for reference in REFERENCES:
            comparisons[reference] = {}
            for name, values in ndcg.items():
                if name == reference:
                    continue
                differences = values[:, mask] - ndcg[reference][:, mask]
                delta = float(differences.mean())
                comparisons[reference][name] = {
                    "delta_ndcg10": delta, "contribution_to_overall_delta_ndcg10": share * delta,
                    "delta_by_seed": dict(zip(map(str, seeds), differences.mean(axis=1).tolist())),
                }
        summary[group] = {
            "users": int(mask.sum()), "share": share,
            "ndcg10": {name: {"mean": float(values.mean()), "by_seed": dict(zip(map(str, seeds), values.tolist()))}
                       for name, values in scores.items()},
            "paired_differences": comparisons,
        }
    for reference in REFERENCES:
        for name in ndcg:
            if name == reference:
                continue
            value = [group["paired_differences"][reference][name]["contribution_to_overall_delta_ndcg10"]
                     for group in summary.values()]
            np.testing.assert_allclose(sum(value[1:]), value[0], rtol=0, atol=1e-12)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe-dir", type=Path, default=ROOT / "outputs/probe")
    parser.add_argument("--support-dir", type=Path, default=ROOT.parent / "outputs")
    parser.add_argument("--write-pairs", action="store_true", help="Also write the reconstructed prefix-pairs.json")
    args = parser.parse_args()

    manifest_path = args.probe_dir / "metrics.json"
    manifest = read_json(manifest_path)
    missing = set(BOOKS) - set(manifest["codebooks"])
    if missing:
        raise ValueError(f"Await the probe metrics for these codebooks: {', '.join(sorted(missing))}")
    seeds = manifest["protocol"]["seeds"]
    if len(seeds) != 3 or len(set(seeds)) != 3:
        raise ValueError("Expected the three fixed student seeds in the probe manifest")
    metrics = tuple(manifest["validation"]["original"]["mean"])
    pairs = {"seeds": seeds, "users": manifest["protocol"]["test_queries"], "ci95_users": manifest["ci95_users"]}
    report = {
        "seeds": seeds, "references": list(REFERENCES), "codebooks": list(BOOKS),
        "units": "NDCG fractions; multiply differences and contributions by 100 for percentage points",
        "minimum_training_lag": "Minimum lag in either direction between any of the last 20 history items "
                                "and the target in the training sequences; 0 when absent up to lag 16",
        "contribution": "Group share times its paired mean NDCG@10 difference over the fixed student seeds",
        "source_sha256": {"metrics.json": hashlib.sha256(manifest_path.read_bytes()).hexdigest()},
    }
    for split, filename in SUPPORT.items():
        path = args.support_dir / filename
        user, target, lag = read_support(path, manifest["protocol"][f"{split}_queries"])
        if len(user) != pairs["users"]:
            raise ValueError("The prefix pairs report assumes equal validation and test cohort sizes")
        rows = load_predictions(args.probe_dir, manifest, seeds, metrics, split, user, target)
        pairs[split] = pair_summary(rows, seeds, metrics)
        report[split] = strata_summary(rows, lag, seeds, metrics.index("ndcg10"))
        report["source_sha256"][filename] = hashlib.sha256(path.read_bytes()).hexdigest()

    pairs_path = args.probe_dir / "prefix-pairs.json"
    verified = pairs_path.is_file() and matches_saved_pairs(read_json(pairs_path), pairs)
    if pairs_path.is_file() and not verified:
        raise ValueError(f"Reconstructed prefix pairs differ from {pairs_path}")
    if args.write_pairs:
        write_json(pairs_path, pairs)
    report["preexisting_prefix_pairs_verified"] = verified
    output = args.probe_dir / "strata.json"
    write_json(output, report)
    if verified:
        print(f"Verified {pairs_path} from the aligned user caches")
    print(output)


if __name__ == "__main__":
    main()
