"""Measure how original DeSE's prefixes represent directed adjacent training pairs."""

import argparse
import sys
from pathlib import Path

import numpy as np
from scipy import sparse


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "DeSE-SID-Rank"))

from audit import BOOTSTRAP_SAMPLES, BOOTSTRAP_SEED, paired_interval
from beauty_data import REFERENCE, load_data, read
from compare import SPLITS, codebook, read_decoders
from prior import MAX_HISTORY, _transition_graph
from provenance import write_json


def lcp(codes, left, right):
    """Number of initial shared SID positions, stopping at the first mismatch."""
    return np.logical_and.accumulate(codes[left, :4] == codes[right, :4], axis=1).sum(axis=1)


def training_counts(sequences, size, expected):
    train = [seq[:-2] for seq in sequences]
    sources = np.concatenate([seq[:-1] for seq in train])
    targets = np.concatenate([seq[1:] for seq in train])
    counts = sparse.csr_matrix((np.ones(len(sources), dtype=np.int64), (sources, targets)), shape=(size, size))
    adjacency = _transition_graph(train, size, max_lag=1, decay=1.0, reverse_weight=0.0)
    if len(sources) != expected["train_adjacent_pairs"] or (counts != adjacency).nnz or counts.diagonal().any():
        raise ValueError("Directed pairs differ from the original DeSE training split")
    undirected = counts + counts.T
    if undirected.nnz // 2 != expected["undirected_edges"] or undirected.sum() != 2 * expected["undirected_weight"]:
        raise ValueError("Undirected reconstruction differs from the original DeSE graph")
    return counts


def train_capture(codes, counts):
    edges = counts.tocoo()
    length = lcp(codes, edges.row, edges.col)
    occurrences = np.bincount(length, weights=edges.data, minlength=5).astype(int)
    unique = np.bincount(length, minlength=5)
    return {
        "occurrences": int(occurrences.sum()), "unique_directed_pairs": counts.nnz,
        "weighted_exact_lcp": occurrences.tolist(),
        "weighted_exact_lcp_share": (occurrences / occurrences.sum()).tolist(),
        "weighted_at_least_lcp_share": (occurrences[::-1].cumsum()[::-1] / occurrences.sum()).tolist(),
        "unique_exact_lcp": unique.tolist(),
        "unique_exact_lcp_share": (unique / unique.sum()).tolist(),
    }


def group_metrics(groups, plain, flat):
    result = {}
    for label, selected in groups.items():
        old, new = plain[selected], flat[selected]
        row = {"users": len(old)}
        if len(old):
            row.update(none_ndcg_at_10=float(old.mean()), flat_ndcg_at_10=float(new.mean()),
                       **paired_interval(new, old, np.random.default_rng(BOOTSTRAP_SEED)),
                       contribution_ndcg_at_10=float((new - old).sum() / len(plain)))
        else:
            row.update(none_ndcg_at_10=None, flat_ndcg_at_10=None, ci95=None, contribution_ndcg_at_10=0.0,
                       **{"delta_ndcg@10": None})
        result[label] = row
    return result


def evaluate_split(split, end, inputs, users, sequences, days, codes, counts, catalog, config):
    targets = np.asarray([seq[end] for seq in sequences])
    predecessors = np.asarray([seq[end - 1] for seq in sequences])
    histories = np.full((len(users), MAX_HISTORY), -1, dtype=np.int32)
    for row, seq in zip(histories, sequences, strict=True):
        latest = seq[:end][-MAX_HISTORY:]
        row[:len(latest)] = latest
    runs, archive_sha = read_decoders(inputs, "dese", split, users, targets, histories, catalog, config)
    plain = runs["none"].rows["ndcg@10"]
    flat = runs["flat"].rows["ndcg@10"]
    occurrence = np.asarray(counts[predecessors, targets]).ravel()
    length = lcp(codes, predecessors, targets)
    seen = occurrence > 0
    same_bucket = length == 4
    date_ties = np.asarray([row[end] == row[end - 1] for row in days])
    edge_groups = {"seen_same_bucket": seen & same_bucket, "seen_cross_bucket": seen & ~same_bucket,
                   "unseen_same_bucket": ~seen & same_bucket, "unseen_cross_bucket": ~seen & ~same_bucket}
    frequency_groups = {f"{group}_{bucket}": mask & same for group, mask in
                        (("count_0", ~seen), ("count_1", occurrence == 1), ("count_2plus", occurrence >= 2))
                        for bucket, same in (("same_bucket", same_bucket), ("cross_bucket", ~same_bucket))}
    lcp_groups = {f"{group}_lcp_{depth}": mask & (length == depth)
                  for group, mask in (("seen", seen), ("unseen", ~seen)) for depth in range(5)}
    time_groups = {f"{group}_{time}": mask & time_mask for group, mask in edge_groups.items()
                   for time, time_mask in (("same_day", date_ties), ("later_day", ~date_ties))}
    partitions = {"by_seen_and_bucket": edge_groups, "by_count_and_bucket": frequency_groups,
                  "by_seen_and_lcp": lcp_groups, "by_seen_bucket_and_recorded_day": time_groups}
    summaries = {}
    all_rows = group_metrics({"all": np.ones(len(users), dtype=bool)}, plain, flat)["all"]
    for name, groups in partitions.items():
        np.testing.assert_array_equal(np.sum(list(groups.values()), axis=0), 1)
        summaries[name] = group_metrics(groups, plain, flat)
        contribution = sum(row["contribution_ndcg_at_10"] for row in summaries[name].values())
        np.testing.assert_allclose(contribution, all_rows["delta_ndcg@10"], rtol=0, atol=1e-12)
    return {"predictions_sha256": archive_sha, "all": all_rows, "recorded_same_day_users": int(date_ties.sum()),
            **summaries}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=HERE / "outputs")
    parser.add_argument("--output", type=Path, default=HERE / "outputs" / "edge_capture.json")
    args = parser.parse_args()
    items, users, sequences, days = load_data()
    model, codes, _ = codebook("dese", REFERENCE, items)
    train = read(REFERENCE / "training.json")["split"]
    counts = training_counts(sequences, len(items), train)
    cfg = read(args.inputs / "dese-val.json")
    config = {"params": cfg["prior"], "weight": cfg["weight"]}
    report = {"codebook_sha256": model["codebook_sha256"], "checkpoint_sha256": model["checkpoint_sha256"],
              "training_split": train, "training_lcp": train_capture(codes, counts),
              "definitions": {"lcp": "Length of the longest shared prefix among the first four SID positions",
                              "seen": "The immediately preceding item → target occurred in that direction in a training prefix",
                              "contribution": "Within-group mean paired difference multiplied by the group share of all users",
                              "time": "Recorded UTC dates of the target and its immediately preceding item",
                              "scope": "Held-out targets are used for diagnostic stratification only"},
              "bootstrap": {"samples": BOOTSTRAP_SAMPLES, "seed": BOOTSTRAP_SEED, "unit": "user"}, "splits": {}}
    for split, end in SPLITS.items():
        report["splits"][split] = evaluate_split(split, end, args.inputs, users, sequences, days, codes, counts, model, config)
        row = report["splits"][split]["all"]
        print(split, row["users"], row["none_ndcg_at_10"], row["flat_ndcg_at_10"], flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, report)


if __name__ == "__main__":
    main()
