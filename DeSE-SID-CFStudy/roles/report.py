"""Audit final-digit edge coverage and compare paired CPU probe predictions."""

import argparse
import hashlib
import json
from pathlib import Path
from typing import NamedTuple

import numpy as np
from scipy import sparse

from build import (BASE, BOOKS, CACHE, OUTPUT, build_training_graph, catalog, digest, entropy, load_data,
                   processed_dir, read, validate, write_json)


SPLITS = {"validation": -2, "test": -1}
MEASURES = ("ndcg10", "bucket_hit20", "leaf_hit1")
DIRECTIONS = ("forward", "reverse", "mixed")
CONTROLS = ("se", "rewired", "random")
PAIRS = (tuple((a, b) for a in DIRECTIONS for b in CONTROLS)
         + (("forward", "reverse"), ("forward", "mixed"), ("rewired", "random"),
            ("rewired", "se"), ("random", "se")))
TRANSFER = "same_bucket_later_day_unseen_either_direction"


class Observations(NamedTuple):
    left: np.ndarray
    right: np.ndarray
    tied_day: np.ndarray
    histories: list[np.ndarray] | None


def train_obs(sequences, days):
    return Observations(np.concatenate([row[:-3] for row in sequences]),
                        np.concatenate([row[1:-2] for row in sequences]),
                        np.concatenate([day[:-3] == day[1:-2] for day in days]), None)


def holdout_obs(sequences, days, end):
    return Observations(np.array([row[end - 1] for row in sequences]), np.array([row[end] for row in sequences]),
                        np.array([day[end - 1] == day[end] for day in days]),
                        [row[:end][-20:] for row in sequences])


def all_recent_unseen(histories, target, graph):
    sizes = np.array([len(row) for row in histories])
    offset = np.r_[0, sizes.cumsum()[:-1]]
    connected = np.asarray(graph[np.concatenate(histories), np.repeat(target, sizes)]).ravel() > 0
    return ~np.logical_or.reduceat(connected, offset)


def groups(observed, codes, directed, undirected):
    left, right, same_day, histories = observed
    bucket = codes[:, 3]
    same = (left != right) & (bucket[left] == bucket[right])
    sizes = np.bincount(bucket)[bucket[right]]
    result = {"all": np.ones(len(left), dtype=bool), "other_than_same_bucket": ~same, "same_bucket": same,
              "same_bucket_same_day": same & same_day, "same_bucket_later_day": same & ~same_day,
              "same_bucket_size_ge3": same & (sizes >= 3)}
    if histories is None:
        return result
    forward = np.asarray(directed[left, right]).ravel() > 0
    backward = np.asarray(directed[right, left]).ravel() > 0
    seen = {"seen_forward": forward, "seen_reverse_only": ~forward & backward,
            "unseen_either_direction": ~(forward | backward)}
    result.update({f"same_bucket_{name}": same & mask for name, mask in seen.items()})
    for date in ("same_day", "later_day"):
        dated = result[f"same_bucket_{date}"]
        result.update({f"same_bucket_{date}_{name}": dated & mask for name, mask in seen.items()})
    unseen = all_recent_unseen(histories, right, undirected)
    result["same_bucket_later_day_no_recent_adjacent_edge"] = same & ~same_day & unseen
    result[f"{TRANSFER}_size_ge3"] = result[TRANSFER] & (sizes >= 3)
    np.testing.assert_array_equal(np.sum(list(seen.values()), axis=0), np.ones(len(left)))
    return result


def load_books(directory, design, items, graph):
    se = catalog(BASE / "Beauty.sem_ids", items)
    books = {}
    for name in BOOKS:
        path = (BASE if name == "se" else directory / name) / "Beauty.sem_ids"
        codes = catalog(path, items)
        validate(codes, se)
        np.testing.assert_allclose(entropy(codes[:, :4], graph), design["entropy_bits"], rtol=0, atol=1e-12)
        archived = design["books"][name]
        if digest(path) != archived["sha256"] or int((codes[:, 4] != se[:, 4]).sum()) != archived["changed_items"]:
            raise ValueError(f"Codebook differs from the design record: {path}")
        books[name] = codes
    bucket = se[:, 3]
    widths = np.bincount(bucket)[bucket]
    np.testing.assert_array_equal(books["reverse"][:, 4], widths - 1 - books["forward"][:, 4])
    flipped = np.isin(bucket, design["rewire"]["reversed_buckets"])
    mixed = np.where(flipped, books["reverse"][:, 4], books["forward"][:, 4])
    np.testing.assert_array_equal(books["mixed"][:, 4], mixed)
    return books


def valid_source(design):
    processed = processed_dir()
    paths = (CACHE / "items.json", CACHE / "Beauty.inter.json", processed / "all_seqs.json", processed / "id_mapping.json")
    return all(digest(path) == design["data_sha256"][path.name] for path in paths)


def coverage(observed, masks, books):
    left, right, same_day, _ = observed
    bucket = books["se"][:, 3]
    same = masks["same_bucket"]
    item_size = np.bincount(bucket)[bucket[right]]
    eligible = {name: mask for name, mask in masks.items() if name.startswith("same_bucket")}
    deltas = {name: codes[right, 4] - codes[left, 4] for name, codes in books.items()}
    np.testing.assert_array_equal(deltas["forward"][same], -deltas["reverse"][same])
    np.testing.assert_array_equal(np.abs(deltas["forward"][same]), np.abs(deltas["mixed"][same]))
    result = {"queries": len(left), "same_day_queries": int(same_day.sum()), "groups": {}}
    for name, subset in eligible.items():
        n = int(subset.sum())
        if n == 0:
            continue
        row = {"pairs": n, "random_expected_plus1": float((1 / item_size[subset]).mean()), "codebooks": {}}
        for book, delta in deltas.items():
            counts = {"plus1": int((delta[subset] == 1).sum()), "minus1": int((delta[subset] == -1).sum())}
            counts["abs1"] = counts["plus1"] + counts["minus1"]
            row["codebooks"][book] = {key: {"count": value, "rate": value / n} for key, value in counts.items()}
        result["groups"][name] = row
    return result


def predictions(directory, report, split, users, observed):
    protocol = report["protocol"]
    scores = {}
    for name in BOOKS:
        record = report["codebooks"][name]
        cache = {"codebook_sha256": record["sha256"], "protocol": protocol}
        seed_scores = []
        for seed in protocol["seeds"]:
            path = directory / record["user_results"][str(seed)][split]
            run = read(path.with_name("run.json"))
            if run["seed"] != seed or run["cache_key"] != cache or run["training_steps"] != 1300:
                raise ValueError(f"Probe run differs from the common CPU protocol: {path}")
            with np.load(path, allow_pickle=False) as data:
                np.testing.assert_array_equal(data["user"], users)
                np.testing.assert_array_equal(data["target_item"], observed.right)
                item_rank = data["rank"].astype(np.float64)
                ndcg10 = np.where(item_rank <= 10, 1 / np.log2(item_rank + 1), 0)
                np.testing.assert_array_equal(data["ndcg10"], ndcg10)
                leaf_hit1 = data["leaf_rank"] == 1
                np.testing.assert_array_equal(data["leaf_hit1"], leaf_hit1)
                seed_scores.append(np.stack((ndcg10, data["bucket_rank"] <= 20, leaf_hit1)))
            aggregate = report[split][name]["by_seed"][str(seed)]
            np.testing.assert_allclose([ndcg10.mean(), leaf_hit1.mean()], [aggregate["ndcg10"], aggregate["leaf_hit1"]],
                                       rtol=0, atol=1e-12)
        scores[name] = np.stack(seed_scores)
    return scores


def paired(delta, total_users):
    user = delta.mean(axis=0)
    mean = float(user.mean())
    margin = float(1.96 * user.std(ddof=1) / np.sqrt(len(user))) if len(user) > 1 else None
    return {"difference": mean, "ci95_users": [mean - margin, mean + margin] if margin is not None else None,
            "weighted_contribution_to_all": mean * len(user) / total_users,
            "difference_by_seed": delta.mean(axis=1).tolist()}


def summary(scores, masks):
    output = {}
    for group, mask in masks.items():
        if not mask.any():
            continue
        rows = {name: values[:, :, mask] for name, values in scores.items()}
        output[group] = {"users": int(mask.sum()),
                         "codebooks": {name: {key: {"mean": float(values[:, i].mean()),
                                                    "by_seed": values[:, i].mean(axis=1).tolist()}
                                              for i, key in enumerate(MEASURES)} for name, values in rows.items()},
                         "pairs": {f"{a}_minus_{b}": {key: paired(rows[a][:, i] - rows[b][:, i], len(mask))
                                                       for i, key in enumerate(MEASURES)} for a, b in PAIRS}}
    for name, pair in output["all"]["pairs"].items():
        for key, value in pair.items():
            contrib = sum(output[group]["pairs"][name][key]["weighted_contribution_to_all"]
                          for group in ("same_bucket", "other_than_same_bucket"))
            np.testing.assert_allclose(contrib, value["difference"], atol=1e-12, rtol=0)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--coverage-only", action="store_true", help="Audit the design without requiring finished probes")
    args = parser.parse_args()
    output = args.output
    design = read(output / "design.json")
    if not valid_source(design):
        raise ValueError("Beauty split caches have changed since the design was exported")
    items, users, sequences, days = load_data()
    graph, split, directed = build_training_graph(dict(zip(users, sequences, strict=True)), len(items), return_directed=True)
    if split != design["split"]:
        raise ValueError("Unexpected Beauty training split")
    books = load_books(output, design, items, graph)
    observations = {"train": train_obs(sequences, days),
                    **{split: holdout_obs(sequences, days, end) for split, end in SPLITS.items()}}
    masks = {split: groups(rows, books["se"], directed, graph) for split, rows in observations.items()}
    if len(observations["train"].left) != split["train_adjacent_pairs"]:
        raise ValueError("Adjacent training event count changed")
    training = observations["train"]
    distinct = sparse.csr_matrix((np.ones(len(training.left), dtype=bool), (training.left, training.right)), shape=graph.shape)
    np.testing.assert_array_equal(distinct.nonzero(), directed.nonzero())
    counts = {split: coverage(observations[split], mask, books) for split, mask in masks.items()}
    rec = {"coverage": counts, "design_sha256": digest(output / "design.json")}
    coverage_path = output / "coverage.json"
    write_json(coverage_path, rec)
    print(coverage_path)
    if args.coverage_only:
        return
    probe_path = output / "probe/metrics.json"
    archive = read(probe_path)
    protocol = archive["protocol"]
    if (protocol["device"] != "cpu" or protocol["seeds"] != [42, 43, 44] or protocol["epochs"] != 5
            or set(archive["codebooks"]) != set(books) or archive["reference"] != "se"
            or protocol["user_order_sha256"] != hashlib.sha256(json.dumps(users).encode()).hexdigest()):
        raise ValueError("Unexpected CPU SID-GRU probe protocol")
    for name in books:
        if archive["codebooks"][name]["sha256"] != design["books"][name]["sha256"]:
            raise ValueError(f"Probe used a different SID table for {name}")
    measures = {}
    for split in SPLITS:
        probe = predictions(output / "probe", archive, split, users, observations[split])
        measures[split] = summary(probe, masks[split])
        for name in BOOKS[1:]:
            ref = archive[split][name]["paired_vs_reference"]["ndcg10"]
            delta = paired(probe[name][:, 0] - probe["se"][:, 0], len(users))
            np.testing.assert_allclose([delta["difference"], *delta["ci95_users"]], [ref["delta"], *ref["ci95_users"]],
                                       rtol=0, atol=1e-12)
    result = {"protocol": protocol, "units": "Fractions. Multiply differences by 100 for percentage points.",
              "ci95_users": "Normal per-user approximation on differences averaged over fixed CPU seeds",
              "transfer_group": TRANSFER, "probe_sha256": digest(probe_path), "coverage_sha256": digest(coverage_path),
              **measures}
    paired_path = output / "paired.json"
    write_json(paired_path, result)
    print(paired_path)


if __name__ == "__main__":
    main()
