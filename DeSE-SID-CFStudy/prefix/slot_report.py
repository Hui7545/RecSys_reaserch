"""Verify Beauty slot codebooks and pair the six archived CPU probes."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
CACHE = ROOT.parents[1] / "DeSE-SID/cache/Beauty"
BASE = ROOT / "outputs/Beauty/se/Beauty.sem_ids"
BOOKS = ("se", "entropy", "labels", "distill", "shuffled", "no_margin")
CONTROLS = ("shuffled", "labels", "entropy", "se", "no_margin")
METRICS = ("ndcg10", "bucket_hit20", "leaf_hit1")
SPLITS = {"validation": -2, "test": -1}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_catalog(path, items):
    raw = read(path)
    if set(raw) != set(items):
        raise ValueError(f"Catalog mismatch: {path}")
    table = np.asarray([raw[item] for item in items])
    if table.shape != (len(items), 5) or table.dtype.kind not in "iu" or (table < 0).any():
        raise ValueError(f"Invalid SID table: {path}")
    return table


def training_graph(sequences, n_items):
    left = np.concatenate([seq[:-3] for seq in sequences])
    right = np.concatenate([seq[1:-2] for seq in sequences])
    nonloop = left != right
    rows = np.r_[left[nonloop], right[nonloop]]
    cols = np.r_[right[nonloop], left[nonloop]]
    return rows, cols, np.bincount(rows, minlength=n_items), len(left)


def hard_entropy(codes, rows, cols, degree):
    """Recompute the archived objective directly from raw training transitions."""
    parent_mass = np.full(len(codes), degree.sum(), dtype=np.float64)
    entropy = 0.0
    for group in (*codes[:, :4].T, np.arange(len(codes))):
        mass = np.bincount(group, weights=degree)[group]
        crossed = group[rows] != group[cols]
        external = rows[crossed]
        entropy += np.log2(parent_mass[external] / mass[external]).sum() / degree.sum()
        parent_mass = mass
    return float(entropy)


def codebooks(directory, summary, student, metrics, items, sequences):
    base = load_catalog(BASE, items)
    inventory = set(map(tuple, base))
    widths = (base.max(axis=0) + 1).tolist()
    rows, cols, degree, events = training_graph(sequences, len(items))
    cold = degree == 0
    if len(inventory) != len(items) or widths != metrics["protocol"]["widths"]:
        raise ValueError("Unusable SE seed catalog")
    if events != metrics["protocol"]["train_examples"] or events != student["protocol"]["rows"]:
        raise ValueError("Training histories differ across the graph, the student, and the probe")
    if summary["initial_sha256"] != digest(BASE) or summary["initial_sha256"] != student["codebook_sha256"]:
        raise ValueError("Slot experiments use different hard SE seed codebooks")
    if summary["student_sha256"] != student["predictions_sha256"]:
        raise ValueError("Slot experiments refer to a different student cache")
    for name, checksum in metrics["protocol"]["data_sha256"].items():
        if digest(CACHE / name) != checksum or summary["inputs_sha256"][name] != checksum:
            raise ValueError(f"Slot graph and CPU probe use different data: {name}")

    verified = {}
    for name in BOOKS:
        path = BASE if name == "se" else directory / name / "Beauty.sem_ids"
        table = load_catalog(path, items)
        checksum = digest(path)
        if checksum != metrics["codebooks"][name]["sha256"] or set(map(tuple, table)) != inventory:
            raise ValueError(f"The trained codebook hash or slot inventory differs: {path}")
        np.testing.assert_array_equal(table[:, :3], base[:, :3], err_msg=f"Changed first three digits: {path}")
        np.testing.assert_array_equal(table[cold], base[cold], err_msg=f"Changed cold item SIDs: {path}")
        record = {"sha256": checksum, "entropy_bits": hard_entropy(table, rows, cols, degree),
                  "moved_items": int(np.any(table != base, axis=1).sum()),
                  "different_bucket": int((table[:, 3] != base[:, 3]).sum()),
                  "different_leaf": int((table[:, 4] != base[:, 4]).sum())}
        if name != "se":
            stored = summary["results"][name]
            training = read(path.with_name("training.json"))
            trace = training["history"]
            if len(trace) != summary["rounds"] + 1 or training["student_sha256"] != summary["student_sha256"]:
                raise ValueError(f"Unexpected slot optimization manifest: {path}")
            for key in ("moved_items", "different_bucket", "different_leaf"):
                if record[key] != stored[key]:
                    raise ValueError(f"Movement count {key} does not match the archived codebook: {path}")
            if checksum != stored["sid_sha256"] or any(new["loss"] > old["loss"] for old, new in zip(trace, trace[1:])):
                raise ValueError(f"Unexpected training hash or loss trajectory: {path}")
            np.testing.assert_allclose(record["entropy_bits"], [stored["entropy_bits"], trace[-1]["entropy_bits"]],
                                       rtol=0, atol=1e-9, err_msg=f"Recomputed entropy differs: {path}")
            record.update(strength=stored["strength"], surrogate_bits_per_query=stored["surrogate_bits_per_query"],
                          initial_loss=trace[0]["loss"], final_loss=trace[-1]["loss"])
        verified[name] = record
    return verified, {"items": len(items), "cold_items": int(cold.sum()), "train_events": events, "widths": widths}


def load_scores(directory, metrics, split, end, sequences):
    expected_target = np.array([seq[end] for seq in sequences])
    settings = metrics["protocol"]
    seeds = settings["seeds"]
    scores = {}
    for name in BOOKS:
        same_book = metrics["codebooks"][name]
        runs = []
        for seed in seeds:
            path = directory / same_book["user_results"][str(seed)][split]
            run = read(path.parent / "run.json")
            key = {"protocol": settings, "codebook_sha256": same_book["sha256"]}
            steps = [row["steps"] for row in run["trace"]]
            if run["seed"] != seed or run["cache_key"] != key or steps != [260] * settings["epochs"]:
                raise ValueError(f"The seed, protocol, or training run differs: {path}")
            with np.load(path, allow_pickle=False) as data:
                user = data["user"].tolist()
                np.testing.assert_array_equal(data["target_item"], expected_target, err_msg=f"Target order: {path}")
                if hashlib.sha256(json.dumps(user).encode()).hexdigest() != settings["user_order_sha256"]:
                    raise ValueError(f"User order differs: {path}")
                rank, bucket, leaf = (data[key] for key in ("rank", "bucket_rank", "leaf_rank"))
                if any(a.shape != expected_target.shape or (a < 1).any() for a in (rank, bucket, leaf)):
                    raise ValueError(f"Invalid rank arrays: {path}")
                ndcg = np.where(rank <= 10, 1 / np.log2(rank.astype(np.float64) + 1), 0)
                np.testing.assert_array_equal(data["ndcg10"], ndcg)
                np.testing.assert_array_equal(data["leaf_hit1"], leaf == 1)
                values = np.stack((ndcg, bucket <= 20, leaf == 1))
            archived = metrics[split][name]["by_seed"][str(seed)]
            np.testing.assert_allclose(values[[0, 2]].mean(axis=1), [archived["ndcg10"], archived["leaf_hit1"]],
                                       rtol=0, atol=1e-12)
            runs.append(values)
        scores[name] = np.stack(runs)
    return scores


def paired(a, b, seeds):
    difference = a - b
    user = difference.mean(axis=0)
    mean = user.mean(axis=1)
    margin = 1.96 * user.std(axis=1, ddof=1) / np.sqrt(user.shape[1])
    return {metric: {"delta": float(mean[i]), "ci95_users": [float(mean[i] - margin[i]), float(mean[i] + margin[i])],
                     "delta_by_seed": dict(zip(map(str, seeds), difference[:, i].mean(axis=1).tolist()))}
            for i, metric in enumerate(METRICS)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--slots-dir", type=Path, default=ROOT / "outputs/slots")
    directory = parser.parse_args().slots_dir
    probe = directory / "probe"
    source = probe / "metrics.json"
    if not source.is_file():
        parser.error(f"Await the completed six-codebook CPU metrics at {source}")
    metrics = read(source)
    settings = metrics["protocol"]
    seeds = settings["seeds"]
    if (set(metrics["codebooks"]) != set(BOOKS) or metrics["reference"] != "distill"
            or settings["device"] != "cpu" or seeds != [42, 43, 44] or settings["epochs"] != 5):
        raise ValueError("Expected the completed six-codebook CPU probe under the preset protocol")
    items = read(CACHE / "items.json")
    raw = read(CACHE / "Beauty.inter.json")
    sequences = [np.asarray(raw[str(i)], dtype=np.int32) for i in range(len(raw))]
    summary, student = (read(directory / name) for name in ("summary.json", "student.json"))
    checked, design = codebooks(directory, summary, student, metrics, items, sequences)
    result = {
        "units": "Fractions; multiply differences by 100 for percentage points",
        "ci95_users": "Normal approximation on per-user differences averaged over the three fixed student seeds",
        "protocol": settings, "catalog_audit": design, "codebooks": checked,
        "slot_design": {key: summary[key] for key in ("seed", "rounds", "trials", "mass_scale", "bucket_cutoff", "top_k")},
        "source_sha256": {str(path.relative_to(directory)): digest(path)
                          for path in (source, directory / "summary.json", directory / "student.json")},
    }
    for split, end in SPLITS.items():
        values = load_scores(probe, metrics, split, end, sequences)
        comparisons = {name: paired(values["distill"], values[name], seeds) for name in CONTROLS}
        for name in CONTROLS:
            for metric in ("ndcg10", "leaf_hit1"):
                archived = metrics[split][name]["paired_vs_reference"][metric]
                current = comparisons[name][metric]
                np.testing.assert_allclose([current["delta"], *current["ci95_users"]],
                                           [-archived["delta"], *[-value for value in archived["ci95_users"][::-1]]],
                                           rtol=0, atol=1e-12)
        result[split] = {
            "users": len(sequences),
            "metrics": {name: {key: {"mean": float(mean.mean()), "by_seed": dict(zip(map(str, seeds), mean.tolist()))}
                               for key, mean in zip(METRICS, book.mean(axis=2).T, strict=True)}
                        for name, book in values.items()},
            "distill_minus": comparisons,
        }
    output = directory / "paired.json"
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
