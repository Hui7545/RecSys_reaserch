"""Audit chain-probe prediction archives and pair scores on the same users."""

import argparse
from pathlib import Path

import numpy as np

from build import BASE, CACHE, OUTPUT, ROLES, catalog, digest, load_data, processed_dir, read, verify, write_json


BOOKS = ("se", "reverse", "pack", "joint")
SPLITS = {"validation": -2, "test": -1}
METRICS = ("ndcg10", "bucket_top20", "true_bucket_leaf_top1")
PAIRS = (("reverse", "se"), ("pack", "se"), ("joint", "se"), ("pack", "reverse"),
         ("joint", "reverse"), ("joint", "pack"))


def scores(directory, probe, split, users, targets):
    result = {}
    for name in BOOKS:
        book = probe["codebooks"][name]
        key = {"codebook_sha256": book["sha256"], "protocol": probe["protocol"]}
        rows = []
        for seed in probe["protocol"]["seeds"]:
            path = directory / book["user_results"][str(seed)][split]
            run = read(path.with_name("run.json"))
            if run["cache_key"] != key or run["seed"] != seed or run["training_steps"] != 1300:
                raise ValueError(f"Different probe protocol at {path}")
            with np.load(path, allow_pickle=False) as data:
                np.testing.assert_array_equal(data["user"], users)
                np.testing.assert_array_equal(data["target_item"], targets)
                rank = data["rank"].astype(np.float64)
                ndcg = np.where(rank <= 10, 1 / np.log2(rank + 1), 0.0)
                np.testing.assert_array_equal(ndcg, data["ndcg10"])
                rows.append(np.stack((ndcg, data["bucket_rank"] <= 20, data["leaf_rank"] == 1)))
            aggregates = probe[split][name]["by_seed"][str(seed)]
            np.testing.assert_allclose(rows[-1].mean(axis=1)[[0, 2]],
                                       [aggregates["ndcg10"], aggregates["leaf_hit1"]], rtol=0, atol=1e-12)
        result[name] = np.stack(rows)
    return result


def pair(left, right, count):
    delta = left - right
    per_user = delta.mean(axis=0)
    mean = float(per_user.mean())
    margin = 1.96 * per_user.std(ddof=1) / np.sqrt(len(per_user))
    return {"delta": mean, "ci95_users": [mean - margin, mean + margin],
            "delta_by_seed": delta.mean(axis=1).tolist(), "contribution_to_all": mean * len(per_user) / count}


def summarize(values, groups):
    out = {}
    for group, mask in groups.items():
        rows = {name: predictions[:, :, mask] for name, predictions in values.items()}
        out[group] = {"users": int(mask.sum()),
                      "metrics": {name: dict(zip(METRICS, result.mean(axis=(0, 2)).tolist(), strict=True))
                                  for name, result in rows.items()},
                      "pairs": {f"{a}_minus_{b}": {metric: pair(rows[a][:, i], rows[b][:, i], len(mask))
                                                  for i, metric in enumerate(METRICS)} for a, b in PAIRS}}
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=OUTPUT)
    out = parser.parse_args().input
    probe_dir = out / "probe"
    design_path, probe_path = out / "design.json", probe_dir / "metrics.json"
    design, probe = read(design_path), read(probe_path)
    protocol = probe["protocol"]
    if (set(probe["codebooks"]) != set(BOOKS) or probe["reference"] != "se" or protocol["device"] != "cpu"
            or protocol["seeds"] != [42, 43, 44] or protocol["epochs"] != 5):
        raise ValueError("Expected the four codebooks evaluated with the fixed CPU SID-GRU")
    processed = processed_dir()
    for path in (CACHE / "items.json", CACHE / "Beauty.inter.json", processed / "all_seqs.json",
                 processed / "id_mapping.json"):
        if digest(path) != design["data_sha256"][path.name]:
            raise ValueError(f"Input changed since codebook training: {path}")

    items, users, sequences, days = load_data()
    paths = {"se": BASE, "reverse": ROLES / "reverse", "pack": out / "pack", "joint": out / "joint"}
    for name, folder in paths.items():
        path = folder / "Beauty.sem_ids"
        sha = digest(path)
        if sha != probe["codebooks"][name]["sha256"] or sha != design["results"][name]["codebook_sha256"]:
            raise ValueError(f"Unexpected codebook hash: {path}")
    train = np.concatenate([row[:-2] for row in sequences])
    active = np.bincount(train, minlength=len(items)) > 0
    se = catalog(paths["se"] / "Beauty.sem_ids", items)
    for name in ("pack", "joint"):
        verify(catalog(paths[name] / "Beauty.sem_ids", items), se, active)

    summary = {"protocol": protocol, "confidence_interval": "paired users after averaging the three fixed seeds",
               "design_sha256": digest(design_path), "probe_sha256": digest(probe_path), "splits": {}}
    for split, end in SPLITS.items():
        values = scores(probe_dir, probe, split, users, [row[end] for row in sequences])
        tied = np.asarray([row[end - 1] == row[end] for row in days])
        groups = {"all": np.ones(len(users), dtype=bool), "same_day": tied, "later_day": ~tied}
        summary["splits"][split] = summarize(values, groups)
    valid = summary["splits"]["validation"]["all"]["metrics"]
    best_new = max(("pack", "joint"), key=lambda name: valid[name]["ndcg10"])
    best_all = max(BOOKS, key=lambda name: valid[name]["ndcg10"])
    summary["validation_selection"] = {"best_new": best_new, "best_in_comparison": best_all, "metric": "ndcg10"}
    path = out / "paired.json"
    write_json(path, summary)
    print(path)
    print("Mean validation NDCG@10", {name: row["ndcg10"] for name, row in valid.items()})
    print(summary["validation_selection"])


if __name__ == "__main__":
    main()
