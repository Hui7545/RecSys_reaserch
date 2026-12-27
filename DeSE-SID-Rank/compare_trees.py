"""Compare Beauty transition priors on the same graph with three fixed tree choices."""

import argparse
import json

import numpy as np

from beauty_data import OUTPUT, REFERENCE, load_data, read
from hierarchy import build_training_graph
from main import tree_stats
from prior import MAX_HISTORY, build_prior
from ranking import profile, top_items


PRIOR_ARGS = dict(smoothing=50, recency=0.6, max_lag=16, decay=0.5, reverse_weight=0.35)
RANK_DIR = OUTPUT / "ranking"


def load_codes(directory, items):
    table = read(directory / "Beauty.sem_ids")
    return np.asarray([table[item] for item in items], dtype=np.int32)


def predict(prior, histories, size):
    predictions = []
    for start in range(0, len(histories), 256):
        batch = histories[start:start + 256]
        scores = prior.score(batch)
        scores[profile(batch, size).nonzero()] = 0
        predictions.append(top_items(scores, 10))
    return np.concatenate(predictions)


def user_metrics(prediction, gold):
    hit = prediction == gold[:, None]
    discount = 1 / np.log2(np.arange(2, 12))
    results = {}
    for k in (5, 10):
        results[f"recall@{k}"] = hit[:, :k].any(axis=1)
        results[f"ndcg@{k}"] = hit[:, :k] @ discount[:k]
    return results


def paired_difference(left, right):
    result = {}
    for key in ("recall@5", "recall@10", "ndcg@5", "ndcg@10"):
        delta = left[key].astype(np.float64) - right[key]
        mean = float(delta.mean())
        half = float(1.96 * delta.std(ddof=1) / np.sqrt(len(delta)))
        result[key] = {"difference": mean, "paired_95_ci": [mean - half, mean + half]}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=["val", "test"])
    args = parser.parse_args()
    reference_file = RANK_DIR / ("validation.json" if args.split == "val" else "test.json")
    reference_metrics = read(reference_file)
    items, users, sequences, _ = load_data()
    train = [seq[:-2] for seq in sequences]
    end = -2 if args.split == "val" else -1
    histories = [seq[:end][-MAX_HISTORY:] for seq in sequences]
    previous = np.array([seq[-1] for seq in histories])
    gold = np.array([seq[end] for seq in sequences])
    old_codes = load_codes(REFERENCE, items)
    new_codes = load_codes(OUTPUT, items)
    codes = {"flat": new_codes, "reference_tree_prior": old_codes, "tree_prior": new_codes}
    full_metrics = {}
    for key, table in codes.items():
        depth = 0 if key == "flat" else 4
        prior = build_prior(train, table, depth=depth, **PRIOR_ARGS)
        full_metrics[key] = user_metrics(predict(prior, histories, len(items)), gold)
        print(f"Scored {key} for {len(users)} users", flush=True)
        del prior

    metrics = {key: {k: float(values.mean()) for k, values in rows.items()}
               for key, rows in full_metrics.items()}
    for key, rows in full_metrics.items():
        metrics[key]["hits@10"] = int(rows["recall@10"].sum())
    for key in ("flat", "tree_prior"):
        for metric, value in metrics[key].items():
            np.testing.assert_allclose(value, reference_metrics[key][metric], rtol=0, atol=1e-12,
                                       err_msg=f"{key} {metric} differs from {reference_file.name}")

    graph, split_stats = build_training_graph(dict(zip(users, sequences, strict=True)), len(items))
    flat = np.zeros(len(items), dtype=np.int32)
    entropy = {"flat_entropy_bits": tree_stats(graph, [flat])[0]["entropy_bits"]}
    same_prefix = {}
    for key in ("reference_tree_prior", "tree_prior"):
        prefixes = codes[key][:, :4]
        entropy[key] = tree_stats(graph, prefixes.T)
        equal_digits = prefixes[previous] == prefixes[gold]
        same_prefix[key] = np.logical_and.accumulate(equal_digits, axis=1).mean(axis=0).tolist()

    report = {
        "split": args.split, "data": split_stats,
        "prior_parameters": {**PRIOR_ARGS, "history_limit": MAX_HISTORY},
        "train_adjacent_graph": entropy,
        "heldout_adjacent_same_prefix_rate": same_prefix,
        "metrics": metrics,
        "paired_differences": {
            f"{left}_minus_{right}": paired_difference(full_metrics[left], full_metrics[right])
            for left, right in (("reference_tree_prior", "flat"), ("tree_prior", "flat"),
                                ("tree_prior", "reference_tree_prior"))
        },
        "verified_metrics": reference_file.name,
    }
    path = RANK_DIR / f"tree-control-{args.split}.json"
    temp = path.with_suffix(".part.json")
    temp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    temp.replace(path)
    print(json.dumps({"metrics": metrics, "paired_differences": report["paired_differences"]}, indent=2))


if __name__ == "__main__":
    main()
