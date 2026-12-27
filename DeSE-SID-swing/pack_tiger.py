"""Fit the original Swing tree into the baseline TIGER vocabulary without changing any prefix partition."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


REFERENCE = Path(__file__).resolve().parents[1] / "DeSE-SID/outputs/Beauty/bottom_up/balanced_k3/tiger/seed-42"


def pack_prefixes(codes, budget):
    widths = codes.max(axis=0) + 1
    excess = int(widths.sum() - budget)
    if excess <= 0:
        return codes.copy(), np.arange(widths[3])
    children, first, counts = np.unique(codes[:, 3], return_index=True, return_counts=True)
    if len(children) != widths[3] or 2 * excess > len(children):
        raise ValueError("Expected contiguous fine-cluster IDs with enough clusters for pairwise sharing")
    # Share only the smallest buckets. Global prefix IDs are ordered by parent,
    # so pairing sorted IDs half a list apart separates branches of the tree.
    smallest = np.sort(np.argsort(counts, kind="stable")[:2 * excess])
    keep, share = np.split(smallest, 2)
    if np.any(codes[first[keep], 2] == codes[first[share], 2]):
        raise ValueError("The paired clusters must belong to different parents")
    mapping = children.copy()
    mapping[share] = keep
    # Fill holes with high IDs, leaving the other token numbers in place.
    capacity = len(children) - excess
    available = np.setdiff1d(np.arange(capacity), mapping)
    high = np.unique(mapping[mapping >= capacity])
    reindex = children.copy()
    reindex[high] = available
    mapping = reindex[mapping]
    packed = codes.copy()
    packed[:, 3] = mapping[codes[:, 3]]
    # Check a bijection between old and new prefixes at every depth.
    for depth in range(1, 6):
        old, inverse = np.unique(codes[:, :depth], axis=0, return_inverse=True)
        new, updated = np.unique(packed[:, :depth], axis=0, return_inverse=True)
        pairs = np.unique(np.column_stack((inverse, updated)), axis=0)
        if len(old) != len(new) or len(old) != len(pairs):
            raise ValueError(f"Prefix membership changed at depth {depth}")
    if len(new) != len(codes) or int((packed.max(axis=0) + 1).sum()) != budget:
        raise ValueError("The packed SIDs must be unique and match the TIGER token budget")
    return packed, mapping


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trial", type=Path)
    args = parser.parse_args()
    trial = args.trial.resolve()
    original = json.loads((trial / "Beauty.sem_ids").read_text())
    training = json.loads((trial / "training.json").read_text())
    reference = json.loads((REFERENCE / "effective-config.json").read_text())
    budget = sum(reference["rq_codebook_size"])
    codes = np.asarray(list(original.values()), dtype=np.int64)
    widths = codes.max(axis=0) + 1
    if widths.sum() <= budget:
        print("Original codebook fits directly.")
        return
    packed, mapping = pack_prefixes(codes, budget)
    sizes = (packed.max(axis=0) + 1).tolist()
    shared = np.bincount(mapping)[packed[:, 3]] > 1
    report = {
        "encoder": training["encoder"], "source": "../Beauty.sem_ids", "scheme": training["scheme"],
        "method": "share_fourth_token_between_small_fine_clusters_with_distinct_parents",
        "original_widths": widths.tolist(), "codebook_sizes": sizes, "token_budget": budget,
        "shared_token_count": int((np.bincount(mapping) > 1).sum()),
        "items_using_shared_tokens": int(shared.sum()), "all_prefix_partitions_verified": True,
        "original_to_packed_fourth_token": mapping.tolist(),
    }
    destination = trial / "tiger_input"
    if destination.exists() or (trial / "tiger").exists():
        raise FileExistsError(f"TIGER input or training already exists for {trial}")
    stats = {"n_items": len(codes), "sid_length": 5, "codebook_sizes": sizes}
    with TemporaryDirectory(dir=trial) as tmp:
        staged = Path(tmp) / "tiger_input"
        staged.mkdir()
        (staged / "Beauty.sem_ids").write_text(json.dumps(dict(zip(original, packed.tolist()))) + "\n")
        (staged / "sid_stats.json").write_text(json.dumps(stats, indent=2) + "\n")
        (staged / "training.json").write_text(json.dumps(report, indent=2) + "\n")
        staged.rename(destination)
    print(f"{len(original)} unique IDs, {widths.tolist()} -> {sizes}, {shared.sum()} items using shared tokens")


if __name__ == "__main__":
    main()
