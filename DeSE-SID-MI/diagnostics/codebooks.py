"""Paired codebook-only interventions on Beauty. Keep the original training runs intact."""

import argparse
import json
import os
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from main import BASE, ROOT, TrainConfig, build_training_graph, directed_counts, fit, load_beauty
from transitions import processed_folder, symmetrize_ties, timed_pairs


BASE_RUN = BASE / "outputs/Beauty/bottom_up/balanced_k3"
MI_RUN = ROOT / "outputs/Beauty/seed-42"
WEIGHTS = {"base": 0.0, "weak": 0.01, "mi": 0.05, "shuffled": 0.05, "tied": 0.05}


def shuffle_transitions(counts, seed):
    """Randomize the MI branch only. Both empirical item marginals remain exact."""
    edges = counts.tocoo()
    repeats = edges.data.astype(np.int64)
    source = np.repeat(edges.row, repeats)
    target = np.repeat(edges.col, repeats)
    np.random.default_rng(seed).shuffle(target)
    randomized = sp.csr_matrix((np.ones(len(source), dtype=np.float32), (source, target)), shape=counts.shape)
    for axis in (0, 1):
        np.testing.assert_array_equal(randomized.sum(axis), counts.sum(axis))
    return randomized


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=WEIGHTS)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--device", default="cuda:0")
    options = parser.parse_args()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    device = torch.device(options.device)
    items, sequences, features = load_beauty(BASE / "cache/Beauty", device=str(device))
    graph, split = build_training_graph(sequences, len(items))
    directed = directed_counts(sequences, len(items))
    reference = json.loads((BASE_RUN / "training.json").read_text())
    assert split == reference["split"]
    config = TrainConfig(**reference["train_config"])
    out = HERE / "results"
    out.mkdir(exist_ok=True)
    variant = options.variant
    weight = WEIGHTS[variant]
    counts = directed
    if variant == "shuffled":
        # Use the same placebo graph across all initialization seeds.
        counts = shuffle_transitions(directed, 20261226)
    elif variant == "tied":
        _, (train, _, _) = timed_pairs(processed_folder(MI_RUN), items, sequences)
        counts = symmetrize_ties(directed, train)
    for seed in options.seeds:
        target = out / f"{variant}-{seed}.npz"
        levels, _, _, stats = fit(features, graph, counts, replace(config, seed=seed), device, weight)
        labels = np.stack(levels, axis=1)
        history = stats["history"]
        if seed == 42 and variant in ("base", "mi"):
            original = BASE_RUN if variant == "base" else MI_RUN
            table = json.loads((original / "Beauty.sem_ids").read_text())
            np.testing.assert_array_equal(labels, [table[item][:4] for item in items])
            training = json.loads((original / "training.json").read_text())
            np.testing.assert_array_equal([row["loss"] for row in history], [row["loss"] for row in training["history"]])
        temp = target.with_suffix(".part.npz")
        np.savez_compressed(
            temp, labels=labels, seed=seed, weight=weight, variant=variant,
            mi_trace=[row["mi_bits"] for row in history], se_trace=[row["se_bits"] for row in history],
            soft_mi=[level["soft_mi_bits"] for level in stats["levels"]],
            soft_row_entropy=[level["mean_item_entropy_bits"] for level in stats["levels"]],
            base_loss=[row["loss"] - row["mi_loss"] for row in history],
            tree_bits=stats["levels"][-1]["tree_entropy_bits"],
            retention=[level["transition_retention"] for level in stats["levels"]],
        )
        temp.replace(target)
        print(f"{variant} seed {seed}, wrote {target.name}", flush=True)


if __name__ == "__main__":
    main()
