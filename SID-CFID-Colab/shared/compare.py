"""Compare the residual CFID and SID baseline scores with paired confidence intervals."""

import argparse
import os
from pathlib import Path

import numpy as np

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")

from .calendar_cfid import load_cfid
from .data import DATASETS, ROOT, archive_for, dataset_name, digest, load_tiger_data, read_json, save
from .tiger_data import load_tokenizer
from .tiger_eval import METRICS, TEST_FIELDS, native_items, score_predictions


def compare(a, b):
    delta = (a - b).ravel()
    center = float(delta.mean())
    radius = float(1.96 * delta.std(ddof=1) / np.sqrt(len(delta)))
    return dict(delta=center, user_paired_ci95=[center - radius, center + radius])


def validation_probe(data, sid, labels):
    """Measure how far teacher-forced SID prefixes alone can predict each auxiliary label."""
    validation = data.validation
    source, target = validation.pair
    same_first = np.zeros(len(validation.targets), dtype=bool)
    np.logical_or.at(same_first, validation.pair_owner, labels[source, 0] == labels[target, 0])
    train = data.split.train.target
    query = validation.targets
    correct, unique = [], []
    for depth in range(3):
        prefix = np.zeros(len(sid), dtype=np.int64)
        if depth:
            prefix = np.unique(sid[:, :depth], axis=0, return_inverse=True)[1].ravel()
        sizes = np.bincount(prefix)
        unique.append(int((sizes[prefix[query]] == 1).sum()))
        _, digit = np.unique(labels[:, depth], return_inverse=True)
        counts = np.zeros((len(sizes), digit.max() + 1), dtype=np.int64)
        np.add.at(counts, (prefix[train], digit[train]), 1)
        majority = counts.argmax(axis=1)
        majority[counts.sum(axis=1) == 0] = counts.sum(axis=0).argmax()
        correct.append(int((majority[prefix[query]] == digit[query]).sum()))
    return dict(targets=len(query), last_day_matching_first_digit=int(same_first.sum()),
                uniquely_identified_by_sid_prefix=unique, correct_from_sid_prefix=correct)


def paired_scores(predictions, left, right):
    result = {}
    for decoder in ("catalog", "native"):
        metrics = {}
        for key in ("ndcg10", "recall10"):
            a = predictions[left][f"{decoder}_{key}"]
            b = predictions[right][f"{decoder}_{key}"]
            metrics[key] = dict(**compare(a[None], b[None]), wins=int((a > b).sum()),
                                losses=int((a < b).sum()), ties=int((a == b).sum()))
        result[decoder] = metrics
    return result


def verify_predictions(path, expected_hash, stored, cohort, token_to_item):
    if digest(path) != expected_hash:
        raise ValueError(f"Prediction checksum differs: {path}")
    with np.load(path, allow_pickle=False) as stream:
        predictions = dict(stream)
    for field, attr in TEST_FIELDS.items():
        np.testing.assert_array_equal(predictions[field], getattr(cohort, attr))
    for field in ("seen", "seen_ptr"):
        np.testing.assert_array_equal(predictions[field], getattr(cohort, field))
    resolved = native_items(predictions["native_sid_tokens"], token_to_item)
    np.testing.assert_array_equal(resolved, predictions["native_top10_item"])
    for name in ("native", "catalog"):
        top = predictions[f"{name}_top10_item"]
        if top.shape != (len(cohort.users), 10) or top.min() < -1 or top.max() >= len(token_to_item):
            raise ValueError(f"Invalid ranking shape or item index: {path}")
        scores, values = score_predictions(top, cohort)
        if scores != stored[name] or (name == "catalog" and any(scores[key] for key in
                                                 ("invalid_positions", "seen_positions", "repeated_positions"))):
            raise ValueError(f"Stored metrics differ from recomputed metrics: {path}")
        for key, value in values.items():
            np.testing.assert_array_equal(predictions[f"{name}_{key}"], value)
    return {f"{name}_{key}": predictions[f"{name}_{key}"]
            for name in ("native", "catalog") for key in METRICS}


def summarize(archive, runs, *, data=None):
    if data is None:
        data = load_tiger_data(archive)
    base = read_json(runs / "sid/test-result.json")["protocol"]
    if base["smoke"] or "cfid" in base:
        raise ValueError("Use the full text SID baseline for paired evaluation")
    tokenizer, config, _ = load_tokenizer(data, base["config"], archive)
    token_to_item = {path: i for i, path in enumerate(tokenizer.item2tokens.values())}
    sid_path = Path(config["sem_ids_path"])
    sid = np.array(list(read_json(sid_path).values()))
    sid_hash = digest(sid_path)
    cohorts = {"validation": data.validation, "test": data.split.test}
    predictions = {name: {} for name in cohorts}
    metrics = {name: {} for name in cohorts}
    selection, probes = {}, {}
    cf_weight = None
    for variant in ("sid", "residual"):
        path = runs / variant
        record = read_json(path / "test-result.json")
        protocol = record["protocol"].copy()
        auxiliary = protocol.pop("cfid", None)
        if variant == "residual":
            if auxiliary is None:
                raise ValueError("The residual run is missing its CFID protocol")
            cf_weight = auxiliary["weight"]
            labels, settings = load_cfid(archive, data, cf_weight)
            if auxiliary != settings:
                raise ValueError(f"CFID labels differ for {variant}")
            probes[variant] = validation_probe(data, sid, labels.numpy())
        shared_keys = set(protocol) - {"training_objective", "device_name"}
        if (record["variant"] != variant or record["seed"] != base["data"]["seed"]
                or protocol["data"] != data.metadata or set(protocol) != set(base)
                or any(protocol[key] != base[key] for key in shared_keys)
                or record["codebook_sha256"] != sid_hash
                or record["checkpoint_sha256"] != digest(path / "checkpoints/best.pth")):
            raise ValueError(f"Training protocol or checkpoint differs for {variant}")
        curve = read_json(path / "validation-curve.json")
        best = max(curve, key=lambda row: row["ndcg10"])
        if (best != record["validation"] or best["epoch"] != record["selected_epoch"]
                or curve[-1]["epoch"] != record["stopped_epoch"]):
            raise ValueError(f"The validation checkpoint differs for {variant}")
        selection[variant] = dict(selected_epoch=record["selected_epoch"], stopped_epoch=record["stopped_epoch"])
        for name, cohort in cohorts.items():
            field = "validation_metrics" if name == "validation" else "metrics"
            checksum = "validation_predictions_sha256" if name == "validation" else "predictions_sha256"
            metrics[name][variant] = record[field]
            predictions[name][variant] = verify_predictions(path / f"{name}-predictions.npz", record[checksum],
                                                              record[field], cohort, token_to_item)
    result = dict(seed=base["data"]["seed"], weight=cf_weight, selection=selection, validation_probe=probes,
                  primary="catalog NDCG@10, residual minus sid",
                  ci95_method="paired user normal approximation at fixed seed")
    for name, cohort in cohorts.items():
        paired = {"residual_minus_sid": paired_scores(predictions[name], "residual", "sid")}
        result[name] = dict(users=len(cohort.users), targets=len(cohort.targets), metrics=metrics[name], paired=paired)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS, help="packaged dataset (default Beauty)")
    parser.add_argument("--data", type=Path, help="override the frozen data and codebook directory")
    parser.add_argument("--runs", type=Path, help="directory containing both full training runs")
    args = parser.parse_args()
    archive = args.data or archive_for(args.dataset or "Beauty")
    data = load_tiger_data(archive)
    dataset = dataset_name(data.metadata)
    if args.dataset is not None and args.dataset != dataset:
        parser.error(f"{archive} contains {dataset} data, expected {args.dataset}")
    runs = args.runs or ROOT / "runs" / dataset / "seed-42"
    result = summarize(archive, runs, data=data)
    save(runs / "paired-cfid.json", result)
    for name in ("validation", "test"):
        for variant, values in result[name]["metrics"].items():
            scores = values["catalog"]
            print(name, variant, f"NDCG@10 {100 * scores['ndcg10']:.4f}%",
                  f"Recall@10 {100 * scores['recall10']:.4f}%")
    main_delta = result["test"]["paired"]["residual_minus_sid"]["catalog"]["ndcg10"]
    interval = [100 * edge for edge in main_delta["user_paired_ci95"]]
    print(f"Test residual minus SID NDCG@10 {100 * main_delta['delta']:+.4f} pp "
          f"[{interval[0]:+.4f}, {interval[1]:+.4f}]")


if __name__ == "__main__":
    main()


