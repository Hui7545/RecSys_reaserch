"""Check codebook semantics, training support and per-depth compression on Beauty."""

import argparse
from pathlib import Path

import numpy as np
from scipy import sparse

from beauty_data import CACHE, history_folds, load, load_codes
from evaluate import read, read_tree, variants
from train import OUT, candidate_name, save_json


def cluster_cosine(labels, features):
    """Mean cosine to other members of the same prefix, then mean over items."""
    membership = sparse.csr_matrix((np.ones(len(labels)), (labels, np.arange(len(labels)))))
    other_count = np.bincount(labels)[labels] - 1
    valid = other_count > 0
    group_sum = membership @ features
    dot = np.einsum("ij,ij->i", group_sum[labels], features)
    return float(((dot[valid] - 1) / other_count[valid]).mean())


def support(folds):
    combined = sum(folds)
    both = folds[0].multiply(folds[1] > 0) + folds[1].multiply(folds[0] > 0)
    return {"directed_pairs": combined.nnz, "in_both_folds": both.nnz,
            "event_mass": float(combined.sum()), "supported_fraction": float(both.sum() / combined.sum())}


def tree_metrics(codes, original, edges, text):
    within = [codes[edges.row, d] == codes[edges.col, d] for d in range(4)]
    return {"text_cosine": [cluster_cosine(level, text) for level in codes.T],
            "train_retention": [float(edges.data[same].sum() / edges.data.sum()) for same in within],
            "token_changed": (codes != original).mean(axis=0).tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    directory = parser.parse_args().output
    selection = read(directory / "selection.json")
    items, folds, _, _ = load()
    sequences = read(CACHE / "Beauty.inter.json")
    history = history_folds(sequences, len(items))
    report = {"adjacent": support(folds), "history": support(history), "trees": {}}
    edges = sum(folds).tocoo()
    text = np.load(CACHE / "Beauty.emb-sentence-t5-base-td.npy").astype(np.float64)
    text /= np.linalg.norm(text, axis=1, keepdims=True)
    for name in ("base", "mi", *variants(selection)):
        records = []
        for seed in selection["seeds"]:
            codes, _ = read_tree(directory, name, seed, selection, items)
            original = load_codes("base", seed)
            if name == "se":
                # The longer-history training counts have no effect when lambda=0.
                key = candidate_name("history", seed, 0.0)
                with np.load(directory / "search" / f"{key}.npz") as other:
                    np.testing.assert_array_equal(codes, other["codes"])
            metrics = tree_metrics(codes, original, edges, text)
            if name == "mi":
                # MI and base fit their own cluster IDs, which are not aligned.
                del metrics["token_changed"]
            records.append({"seed": seed, **metrics})
        means = {key: np.mean([row[key] for row in records], axis=0).tolist() for key in metrics}
        report["trees"][name] = {"seeds": records, **means}
        print(name, "cosine", np.round(means["text_cosine"], 5), "retention", np.round(means["train_retention"], 5))
    save_json(directory / "structure.json", report)


if __name__ == "__main__":
    main()
