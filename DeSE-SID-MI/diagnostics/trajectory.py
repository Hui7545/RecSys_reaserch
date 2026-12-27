"""Measure information before/after taking hard prefixes at the same training steps."""

import argparse
import json
import os
from unittest.mock import patch

import numpy as np
import torch

from codebooks import BASE, BASE_RUN, HERE, TrainConfig, WEIGHTS, build_training_graph, fit, load_beauty, shuffle_transitions
from dese import direct_assignments
from export_sid import encode_prefixes
from main import entropy_bits, prefix_information, transition_probabilities


def hard_information(counts, levels):
    """Mutual information of the actual re-numbered paths, over training events."""
    edges = counts.tocoo()
    previous = np.asarray(counts.sum(axis=1)).ravel().astype(float)
    total = previous.sum()
    information = []
    for codes in levels:
        width = int(codes.max()) + 1
        keys, reverse = np.unique(edges.row.astype(np.int64) * width + codes[edges.col], return_inverse=True)
        joint = np.bincount(reverse, weights=edges.data)
        marginal = np.bincount(keys % width, weights=joint)
        expected = previous[keys // width] * marginal[keys % width] / total
        information.append(float(joint @ np.log2(joint / expected) / total))
    return information


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=["base", "mi", "shuffled"])
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    config = TrainConfig(**json.loads((BASE_RUN / "training.json").read_text())["train_config"])
    device = torch.device(args.device)
    items, sequences, text = load_beauty(BASE / "cache/Beauty", device=str(device))
    graph, _, directed = build_training_graph(sequences, len(items), return_directed=True)
    active = np.flatnonzero(graph.getnnz(axis=1))
    counts = directed[active][:, active]
    objective_counts = shuffle_transitions(directed, 20261226) if args.variant == "shuffled" else directed
    real_transition, real_source = transition_probabilities(counts, device)
    target = torch.as_tensor(np.asarray(counts.sum(axis=0)).ravel() / counts.sum(), device=device)
    weight = WEIGHTS[args.variant]
    records = []
    step = 0

    def observe(assignments, transition, source):
        nonlocal step
        step += 1
        marginal, conditional = prefix_information(assignments, transition, source)
        if step in (1, 10, 25, 50, 100, 200, 300, 400, 500, 550, 600, 601):
            with torch.no_grad():
                direct = direct_assignments(assignments)
                raw = [matrix.argmax(1).cpu().numpy() for matrix in direct]
                levels, _ = encode_prefixes(raw)
                h, hc = prefix_information(assignments, real_transition, real_source)
                records.append({
                    "step": step if step <= 600 else "eval",
                    "train_objective_mi": (marginal - conditional).tolist(), "real_mi": (h - hc).tolist(),
                    "marginal": h.tolist(), "conditional": hc.tolist(),
                    "assignment_entropy": [float(target @ entropy_bits(c)) for c in reversed(direct)],
                    "hard_mi": hard_information(counts, levels),
                })
        return marginal, conditional

    # Observe the original forward pass so the order of all gradient reductions stays identical.
    with patch("main.prefix_information", observe):
        labels, _, _, _ = fit(text, graph, objective_counts, config, device, weight)
    folder = HERE / "results"
    with np.load(folder / f"{args.variant}-42.npz") as archive:
        np.testing.assert_array_equal(np.stack(labels, axis=1), archive["labels"])
        for row in records[:-1]:
            np.testing.assert_allclose(row["train_objective_mi"], archive["mi_trace"][row["step"] - 1], atol=1e-6)
    result = folder / f"trajectory-{args.variant}.json"
    result.write_text(json.dumps(records, indent=2, allow_nan=False) + "\n")
    print("wrote", result.name)


if __name__ == "__main__":
    main()
