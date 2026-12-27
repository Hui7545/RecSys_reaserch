"""Recompute Beauty information, held-out count probes and paired TIGER comparisons."""

import json

import numpy as np
import scipy.sparse as sp
from scipy.stats import binomtest

from codebooks import BASE, BASE_RUN, HERE, MI_RUN, WEIGHTS
from main import directed_counts
from trajectory import hard_information
from transitions import processed_folder, symmetrize_ties, timed_pairs


RESULTS = HERE / "results"
ALPHAS = np.array([0.3, 1, 3, 10, 30, 100, 300, 1000, 3000, 1e12])


def read_npz(path):
    with np.load(path) as values:
        return dict(values)


def paired_difference(base, mi):
    delta = mi.astype(float) - base
    center = float(delta.mean())
    margin = float(1.96 * delta.std(ddof=1) / np.sqrt(len(delta)))
    return {"difference": center, "ci95": [center - margin, center + margin]}


def time_stats(pairs, items):
    x, y, flag = pairs.T
    tied = flag.astype(bool)
    ascending = items[x] < items[y]
    return {
        "n": len(x), "ties": int(tied.sum()), "ascending_ties": int(ascending[tied].sum()),
        "ascending_strict": int(ascending[~tied].sum()),
    }


def permutation_check(codes, train):
    """For fixed hard buckets, randomize event partners, preserving both marginals."""
    x, y, _ = train.T
    z = codes[y]
    width = int(codes.max()) + 1
    nx = np.bincount(x)
    nz = np.bincount(z)
    marginal = float(np.log2(len(x)) - np.log2(nz[z]).mean())
    ceiling = float(np.log2(nx[x]).mean())
    lower_bound = marginal - ceiling

    def information(targets):
        # H(Z) - H(Z|X) = H(Z) - E log n_x + E log n_xz.
        counts = np.unique(x * width + targets, return_counts=True)[1]
        return float(lower_bound + counts @ np.log2(counts) / len(x))

    rng = np.random.default_rng(42)
    null = [information(rng.permutation(z)) for _ in range(100)]
    return {
        "h_z": marginal, "h_z_given_x_upper_bound": ceiling, "mi_lower_bound": lower_bound,
        "actual": information(z), "draws": len(null), "permuted_mean": float(np.mean(null)),
        "permuted_sd": float(np.std(null, ddof=1)),
    }


def count_probe(codes, counts, train_y, val, test):
    """Validate shrinkage by log score. Keep the original forward prior for both count tables."""
    width = int(codes.max()) + 1
    prior = (np.bincount(codes[train_y], minlength=width) + 0.5) / (len(train_y) + 0.5 * width)
    edges = counts.tocoo()
    table = sp.csr_matrix((edges.data, (edges.row, codes[edges.col])), shape=(len(codes), width))
    outgoing = np.asarray(table.sum(axis=1)).ravel().astype(float)

    def scores(pairs, alpha):
        x, y, _ = pairs.T
        z = codes[y]
        observed = np.asarray(table[x, z]).ravel()
        ratio = (observed / prior[z])[:, None]
        return np.log2((ratio + alpha) / (outgoing[x, None] + alpha)), observed

    validation_gain, _ = scores(val, ALPHAS)
    best = int(validation_gain.mean(axis=0).argmax())
    gain, support = scores(test, ALPHAS[best])
    return {
        "alpha": float(ALPHAS[best]), "test_log_gain": float(gain.mean()),
        "unseen_test_context_prefix": int((support == 0).sum()),
    }


def analyze_codebooks(counts, train, val, test):
    adjusted = symmetrize_ties(counts, train)
    stats = {}
    for variant in WEIGHTS:
        for seed in (42, 43, 44):
            name = f"{variant}-{seed}"
            data = read_npz(RESULTS / f"{name}.npz")
            assert data["variant"] == variant and data["seed"] == seed
            codes = data["labels"].T
            hard = hard_information(counts, codes)
            row = {
                "hard_real_mi": hard, "hard_real_sum": sum(hard),
                "soft_objective_sum": float(data["soft_mi"].sum()),
                "tree_bits": float(data["tree_bits"]), "retention": data["retention"].tolist(),
                "forward_probe": [count_probe(z, counts, train[:, 1], val, test) for z in codes],
            }
            # Use exactly the same coefficient and the same real transitions for the comparison.
            if variant in ("base", "weak", "mi"):
                objective = data["base_loss"] - WEIGHTS["mi"] * data["mi_trace"].sum(axis=1)
                row["loss_at_weight_005"] = {
                    "epoch_100": float(objective[99]), "mean_epochs_551_600": float(objective[-50:].mean()),
                }
            if variant in ("base", "mi"):
                row["symmetrized_probe_l4"] = count_probe(codes[-1], adjusted, train[:, 1], val, test)
                if seed == 42:
                    row["permutation_l4"] = permutation_check(codes[-1], train)
                    np.testing.assert_allclose(row["permutation_l4"]["actual"], hard[-1])
            stats[name] = row
    return stats


def compare(base, mi, mask):
    first = base["hit"][mask].any(axis=1)
    second = mi["hit"][mask].any(axis=1)
    lost = int((first & ~second).sum())
    gained = int((second & ~first).sum())
    ndcg = [group["ndcg"][mask] for group in (base, mi)]
    return {
        "n": len(first), "hits": [int(first.sum()), int(second.sum())],
        "base_only": lost, "mi_only": gained,
        "recall": [float(first.mean()), float(second.mean())],
        "ndcg": [float(values.mean()) for values in ndcg],
        "recall_delta": paired_difference(first, second), "ndcg_delta": paired_difference(*ndcg),
        "mcnemar_exact_p": float(binomtest(gained, lost + gained).pvalue) if lost + gained else 1.0,
        "beam_survival": [group["survival"][mask].sum(axis=0).tolist() for group in (base, mi)],
    }


def replay_stats(users, items, val, test, seen):
    all_users = np.ones(len(users), dtype=bool)
    reports = {}
    by_beam = {}
    for split in ("test", "test-beam80", "val"):
        base, mi = [read_npz(RESULTS / f"replay-{name}-{split}.npz") for name in ("base", "mi")]
        np.testing.assert_array_equal(base["selection"], mi["selection"])
        for data in (base, mi):
            assert data["hit"].shape == (len(users), 10) and (data["hit"].sum(axis=1) <= 1).all()
            np.testing.assert_allclose(data["ndcg"], data["hit"] @ (1 / np.log2(np.arange(2, 12))))
        tied = (val if split == "val" else test)[:, 2].astype(bool)
        groups = {"all": all_users, "tied": tied, "strict": ~tied}
        if split == "val":
            selected = np.zeros(len(users), dtype=bool)
            selected[base["selection"]] = True
            groups.update(selected=selected, other=~selected)
        if split == "test":
            groups.update(seen=seen, unseen=~seen)
            for folder, data in ((BASE_RUN, base), (MI_RUN, mi)):
                path = folder / "tiger/seed-42/test-predictions.npz"
                with np.load(path) as original:
                    np.testing.assert_array_equal(original["user"], users)
                    np.testing.assert_array_equal(original["target_asin"], items[test[:, 1]])
                    truth = original["target_sid_tokens"][:, None, :5]
                    np.testing.assert_array_equal(data["hit"], (original["preds"] == truth).all(axis=2))
        reports[split] = {name: compare(base, mi, mask) for name, mask in groups.items()}
        if split != "val":
            by_beam[split] = (base, mi)
    for name, narrow, wide in zip(("base", "mi"), by_beam["test"], by_beam["test-beam80"]):
        paths = narrow["survival"][:, -1]
        new_paths = ~paths & wide["survival"][:, -1]
        hit20, hit80 = narrow["hit"].any(axis=1), wide["hit"].any(axis=1)
        full_nll = narrow["bits"].sum(axis=1, dtype=float)
        reports[name] = {
            "token_nll_bits": narrow["bits"].mean(axis=0, dtype=float).tolist(),
            "full_nll_mean": float(full_nll.mean()),
            "full_nll_p10_p50_p90": np.quantile(full_nll, [0.1, 0.5, 0.9]).tolist(),
            "new_paths": int(new_paths.sum()), "new_paths_in_top10": int((new_paths & hit80).sum()),
            "hits_gained": int((~hit20 & hit80).sum()), "hits_lost": int((hit20 & ~hit80).sum()),
        }
    return reports


def main():
    cache = BASE / "cache/Beauty"
    items = json.loads((cache / "items.json").read_text())
    sequences = json.loads((cache / "Beauty.inter.json").read_text())
    users, (train, val, test) = timed_pairs(processed_folder(MI_RUN), items, sequences)
    items = np.asarray(items)
    counts = directed_counts(sequences, len(items))
    x, y, _ = train.T
    ordered = sp.csr_matrix((np.ones(len(x)), (x, y)), shape=counts.shape)
    assert (ordered != counts).nnz == 0
    seen = np.asarray(counts[test[:, 0], test[:, 1]]).ravel() > 0
    outgoing = np.asarray(counts.sum(axis=1)).ravel()
    summary = {
        "timing": {"train": time_stats(train, items), "val": time_stats(val, items),
                   "test": time_stats(test, items)},
        "sparsity": {
            "distinct_edges": counts.nnz, "singleton_edges": int((counts.data == 1).sum()),
            "active_sources": int((outgoing > 0).sum()),
            "sources_with_1_to_5_events": int(((outgoing > 0) & (outgoing <= 5)).sum()),
            "unseen_test_edges": int((~seen).sum()),
        },
        "paired_order": ["base", "mi"], "probe_alphas": ALPHAS.tolist(),
        "replay": replay_stats(users, items, val, test, seen),
        "codebooks": analyze_codebooks(counts, train, val, test),
    }
    result = RESULTS / "summary.json"
    result.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print("wrote", result)


if __name__ == "__main__":
    main()
