"""Build a fixed Beauty SID ablation by assigning directed paths to the final token."""

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
WORKSPACE = STUDY.parent
BASE = STUDY / "prefix/outputs/Beauty/se"
OUTPUT = HERE / "outputs/Beauty"
SE_ARCHIVE = STUDY / "prefix/outputs/slots/probe"
WIDTHS = [6, 36, 216, 1222, 46]
BOOKS = ("se", "forward", "reverse", "mixed", "rewired", "random")
SEED = 42
SWAP_TRIALS_PER_EVENT = 20

sys.path.insert(0, str(WORKSPACE / "DeSE-SID-Rank"))
from beauty_data import CACHE, digest, load_data, processed_dir, read
from export_sid import export_sids
from hierarchy import build_training_graph
from provenance import write_json

sys.path.insert(0, str(WORKSPACE / "DeSE-SID-Predictive"))
from objective import entropy


def catalog(path, items):
    table = read(path)
    if set(table) != set(items):
        raise ValueError(f"Codebook and Beauty ASIN keys differ: {path}")
    codes = np.asarray([table[item] for item in items])
    if (codes.shape != (len(items), 5) or codes.dtype.kind not in "iu" or (codes < 0).any()
            or (codes.max(axis=0) + 1).tolist() != WIDTHS or len(np.unique(codes, axis=0)) != len(items)):
        raise ValueError(f"Invalid five-digit Beauty SID table: {path}")
    return codes


def validate(codes, initial):
    if not np.array_equal(codes[:, :4], initial[:, :4]):
        raise ValueError("A codebook moved an item outside its original four-token prefix")
    bucket, leaf = codes[:, 3:].T
    sizes = np.bincount(bucket, minlength=WIDTHS[3])
    starts = np.repeat(np.r_[0, sizes.cumsum()[:-1]], sizes)
    order = np.lexsort((leaf, bucket))
    np.testing.assert_array_equal(leaf[order], np.arange(len(codes)) - starts)


def path_order(counts, tie):
    """Join directed chains in descending edge weight, then concatenate the chains."""
    n = len(counts)
    start, stop = np.nonzero(counts)
    priority = np.lexsort((tie[stop], tie[start], -counts[start, stop]))
    successor = np.full(n, -1, dtype=np.int64)
    predecessor = successor.copy()
    component = np.arange(n)
    for entry in priority:
        source, target = start[entry], stop[entry]
        left, right = component[source], component[target]
        if left != right and successor[source] < 0 and predecessor[target] < 0:
            successor[source], predecessor[target] = target, source
            component[component == right] = left

    paths = []
    for head in np.flatnonzero(predecessor < 0):
        nodes = [head]
        weight = 0
        while successor[nodes[-1]] >= 0:
            source, target = nodes[-1], successor[nodes[-1]]
            weight += counts[source, target]
            nodes.append(target)
        paths.append((-weight, tie[head], nodes))
    rank_order = np.concatenate([nodes for _, _, nodes in sorted(paths)])
    np.testing.assert_array_equal(np.sort(rank_order), np.arange(n))
    return rank_order


def rewire(counts, rng):
    """Switch edge occurrences, preserving every item's weighted out- and in-degree."""
    head, tail = np.nonzero(counts)
    weight = counts[head, tail]
    source, target = np.repeat(head, weight), np.repeat(tail, weight)
    proposals = SWAP_TRIALS_PER_EVENT * len(target) if len(target) >= 2 else 0
    accepted = 0
    if proposals:
        for i, j in rng.integers(len(target), size=(proposals, 2)):
            a, b, c, d = source[i], target[i], source[j], target[j]
            if a != c and b != d and a != d and c != b:
                target[i], target[j] = d, b
                accepted += 1
    result = np.bincount(source * len(counts) + target, minlength=counts.size).reshape(counts.shape)
    np.testing.assert_array_equal(result.sum(axis=0), counts.sum(axis=0))
    np.testing.assert_array_equal(result.sum(axis=1), counts.sum(axis=1))
    np.testing.assert_array_equal(result.diagonal(), 0)
    return result, proposals, accepted


def make_orders(bucket, directed):
    order_seed, switch_seed, mixed_seed, random_seed = np.random.SeedSequence(SEED).spawn(4)
    tie = np.random.default_rng(order_seed).permutation(len(bucket))
    switch_rng, mixed_rng, random_rng = map(np.random.default_rng, (switch_seed, mixed_seed, random_seed))
    labels = np.unique(bucket)
    members = [np.flatnonzero(bucket == b) for b in labels]
    eligible = np.array([b for b, rows in zip(labels, members, strict=True) if len(rows) > 1])
    reversed_buckets = set(mixed_rng.permutation(eligible)[:len(eligible) // 2].tolist())
    output = {name: np.empty(len(bucket), dtype=np.int64) for name in BOOKS[1:]}
    switch = dict(attempted=0, accepted=0, original_occurrences=0, shared_occurrences=0,
                  buckets_with_edges=0, buckets_changed=0, non_singleton_buckets=len(eligible),
                  reversed_buckets=sorted(reversed_buckets))
    for label, ids in zip(labels, members, strict=True):
        counts = directed[ids][:, ids].toarray().astype(np.int64)
        np.fill_diagonal(counts, 0)
        rewired, proposals, accepted = rewire(counts, switch_rng)
        switch["attempted"] += proposals
        switch["accepted"] += accepted
        switch["original_occurrences"] += int(counts.sum())
        switch["shared_occurrences"] += int(np.minimum(counts, rewired).sum())
        switch["buckets_with_edges"] += int(counts.any())
        switch["buckets_changed"] += int(np.any(counts != rewired))
        forward = path_order(counts, tie[ids])
        backward = forward[::-1]
        assignments = (forward, backward, backward if label in reversed_buckets else forward,
                       path_order(rewired, tie[ids]), random_rng.permutation(len(ids)))
        for name, order in zip(BOOKS[1:], assignments, strict=True):
            output[name][ids[order]] = np.arange(len(ids))
    switch["weighted_overlap"] = switch["shared_occurrences"] / switch["original_occurrences"]
    return output, switch


def stage_se_cache(output, sid_hash):
    """Reuse the verified CPU SE baseline without writing to its archived directory."""
    archived = read(SE_ARCHIVE / "metrics.json")
    if (archived["protocol"]["device"] != "cpu" or archived["codebooks"]["se"]["sha256"] != sid_hash):
        raise ValueError("Expected the archived hard-SE CPU probe")
    for seed in archived["protocol"]["seeds"]:
        paths = archived["codebooks"]["se"]["user_results"][str(seed)]
        inputs = [SE_ARCHIVE / relative for relative in paths.values()]
        old_run = inputs[0].with_name("run.json")
        record = read(old_run)
        if record["cache_key"] != {"codebook_sha256": sid_hash, "protocol": archived["protocol"]}:
            raise ValueError(f"The seed archive has a different protocol: {old_run}")
        dest = output / "probe/se" / f"seed-{seed}"
        dest.mkdir(parents=True, exist_ok=True)
        for source in (*inputs, old_run):
            shutil.copyfile(source, dest / source.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    items, users, sequences, _ = load_data()
    initial = catalog(BASE / "Beauty.sem_ids", items)
    validate(initial, initial)
    graph, split, directed = build_training_graph(dict(zip(users, sequences, strict=True)), len(items),
                                                  return_directed=True)
    source = read(BASE / "training.json")
    if split != source["split"]:
        raise ValueError("Training graph and original hard-SE codebook use different data splits")
    width_four_entropy = entropy(initial[:, :4], graph)
    books, switch = make_orders(initial[:, 3], directed)
    processed = processed_dir()
    provenance = {"initial_sha256": digest(BASE / "Beauty.sem_ids"), "graph_seed": SEED,
                  "switch_trials_per_event": SWAP_TRIALS_PER_EVENT, "split": split,
                  "entropy_bits": width_four_entropy, "dataset": source["dataset"], "encoder": source["encoder"],
                  "data_sha256": {path.name: digest(path) for path in (CACHE / "items.json", CACHE / "Beauty.inter.json",
                                         processed / "all_seqs.json", processed / "id_mapping.json")}}
    stats = {"se": {"sha256": provenance["initial_sha256"], "changed_items": 0}}
    for name, ranks in books.items():
        destination = args.output / name
        changed = int(np.count_nonzero(ranks != initial[:, 4]))
        training = {**provenance, "method": f"within_bucket_directed_path_{name}", "changed_items": changed}
        exported = export_sids(destination, items, list(initial[:, :4].T), np.flatnonzero(graph.getnnz(axis=1)),
                               training, leaf_ranks=ranks)
        codes = catalog(destination / "Beauty.sem_ids", items)
        validate(codes, initial)
        np.testing.assert_array_equal(codes[:, 4], ranks)
        np.testing.assert_allclose(entropy(codes[:, :4], graph), width_four_entropy, rtol=0, atol=1e-12)
        if exported["after_leaf"]["collision_rate"]:
            raise RuntimeError("Archived full SIDs contain collisions")
        stats[name] = {"sha256": digest(destination / "Beauty.sem_ids"), "changed_items": changed}
    stage_se_cache(args.output, provenance["initial_sha256"])
    output = args.output / "design.json"
    write_json(output, {**provenance, "source_sha256": digest(Path(__file__)), "books": stats, "rewire": switch})
    print(json.dumps({"codebooks": stats, "weighted_overlap": switch["weighted_overlap"]}, indent=2), flush=True)
    print(output, flush=True)


if __name__ == "__main__":
    main()
