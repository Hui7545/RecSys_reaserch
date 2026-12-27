"""Test collaborative supervision for the shared final token of a frozen DeSE SID tree."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn.functional as F
from scipy.linalg import eigh
from scipy.optimize import linear_sum_assignment, minimize
from scipy.special import logsumexp

ROOT = Path(__file__).resolve().parent
WORKSPACE = ROOT.parents[1]
sys.path[:0] = [str(WORKSPACE / "DeSE-SID-Rank"), str(WORKSPACE / "DeSE-SID")]

from beauty_data import CACHE, REFERENCE, digest, features, load_data, read
from export_sid import export_sids
from prior import MAX_HISTORY, _transition_graph
from ranking import normalized, profile, top_items


def history_features(text, observed, parts, dimensions):
    """Use the last item and the recency-weighted text centroid."""
    matrix = text.astype(np.float64) - text[observed].mean(axis=0, dtype=np.float64)
    matrix /= np.linalg.norm(matrix, axis=1, keepdims=True).clip(1e-9)
    fit = matrix[observed]
    _, axes = eigh(fit.T @ fit, subset_by_index=(fit.shape[1] - dimensions, fit.shape[1] - 1))
    item_vectors = matrix @ axes[:, ::-1]
    queries = []
    for histories in parts:
        users = profile(histories, len(text), 0.65)
        centroid = (users @ item_vectors) / np.asarray(users.sum(axis=1))
        queries.append(np.hstack((item_vectors[[row[-1] for row in histories]], centroid)))
    center = queries[0].mean(axis=0)
    scale = queries[0].std(axis=0).clip(1e-9)
    return [np.column_stack((np.ones(len(rows)), (rows - center) / scale)) for rows in queries]


def crossfit_teacher(train, histories, n_items, seed, n_folds, top_k):
    """Train independent directed-transition and whole-history co-occurrence graphs."""
    order = np.random.default_rng(seed).permutation(len(train))
    fold_of = np.empty(len(train), dtype=np.int32)
    fold_of[order] = np.arange(len(train)) % n_folds
    sparse_rows, sparse_items, sparse_scores = [], [], []
    for fold in range(n_folds):
        graph_rows = [train[i] for i in np.flatnonzero(fold_of != fold)]
        ui = profile(graph_rows, n_items)
        frequency = np.asarray(ui.sum(axis=0)).ravel()
        length_scale = (np.diff(ui.indptr).astype(np.float32) + 2) ** -0.5
        together = ui.T @ ui.multiply(length_scale[:, None])
        position = _transition_graph(graph_rows, n_items, 16, 0.5, 0.35)
        position = normalized(position, frequency, 15, 1, 0.15)
        together = normalized(together, frequency, 8, 0.5, 0.35)
        query = np.flatnonzero(fold_of == fold)
        for start in range(0, len(query), 128):
            batch = query[start:start + 128]
            prior = [histories[i] for i in batch]
            recent = profile(prior, n_items, 0.6)
            longer = profile(prior, n_items, 0.75)
            seen = recent.nonzero()
            transition_scores = (recent @ position).toarray()
            together_scores = (longer @ together).toarray()
            transition_scores[seen] = 0
            together_scores[seen] = 0
            transition_scores /= transition_scores.sum(axis=1, keepdims=True).clip(1e-12)
            together_scores /= together_scores.sum(axis=1, keepdims=True).clip(1e-12)
            scores = 0.75 * transition_scores + 0.25 * together_scores
            selected_items = top_items(scores, top_k)
            selected = np.take_along_axis(scores, selected_items, axis=1)
            selected /= selected.sum(axis=1, keepdims=True).clip(1e-12)
            row, cell = np.nonzero(selected)
            sparse_rows.append(batch[row])
            sparse_items.append(selected_items[row, cell])
            sparse_scores.append(selected[row, cell])
    teacher = sp.csr_matrix((np.concatenate(sparse_scores).astype(np.float64),
                            (np.concatenate(sparse_rows), np.concatenate(sparse_items))),
                           shape=(len(histories), n_items))
    return teacher, fold_of


def shuffle_teacher(teacher, fold_of, seed):
    """Preserve complete probability rows and graph-fold membership via a derangement."""
    rng = np.random.default_rng(seed)
    source = np.empty(len(fold_of), dtype=np.intp)
    for fold in np.unique(fold_of):
        order = rng.permutation(np.flatnonzero(fold_of == fold))
        if len(order) < 2:
            raise ValueError("Shuffle requires at least two query rows in each fold")
        source[order] = np.roll(order, 1)
    if np.any(source == np.arange(len(fold_of))) or np.any(fold_of != fold_of[source]):
        raise RuntimeError("Teacher shuffle changed fold membership or preserved a query alignment")
    return teacher[source]


class LeafObjective:
    def __init__(self, x, weights, bucket, width, l2, rounds):
        self.x = x
        self.weights = weights
        self.width = width
        self.l2 = l2
        self.rounds = rounds
        self.bucket_size = np.bincount(bucket)[bucket]
        self.buckets = np.split(np.argsort(bucket, kind="stable"), np.bincount(bucket).cumsum()[:-1])
        rows, items = weights.nonzero()
        self.rows, self.items = rows, items
        self.mass = np.asarray(weights[rows, items]).ravel()
        self.mass /= self.mass.sum()
        lengths = rows * width + self.bucket_size[items] - 1
        self.mask_mass = np.bincount(lengths, weights=self.mass, minlength=len(x) * width).reshape(-1, width)

    def fit(self, leaf, initial=None):
        """Optimize weighted cross-entropy for one fixed assignment of the leaf tokens."""
        labels = self.rows * self.width + leaf[self.items]
        label_mass = np.bincount(labels, weights=self.mass, minlength=len(self.x) * self.width)
        label_mass = label_mass.reshape(-1, self.width)
        initial = np.zeros((self.x.shape[1], self.width)) if initial is None else initial

        def loss(params):
            vector = params.reshape(initial.shape)
            logits = self.x @ vector
            logits -= logits.max(axis=1, keepdims=True)
            exponent = np.exp(logits)
            normalizer = np.maximum(exponent.cumsum(axis=1), np.finfo(np.float64).tiny)
            log_norm = np.log(normalizer)
            value = np.sum(self.mask_mass * log_norm - label_mass * logits)
            value += 0.5 * self.l2 * np.square(vector[1:]).sum()
            weighted = self.mask_mass / normalizer
            gradient = exponent * weighted[:, ::-1].cumsum(axis=1)[:, ::-1] - label_mass
            gradient = self.x.T @ gradient
            gradient[1:] += self.l2 * vector[1:]
            return value, gradient.ravel()

        fit = minimize(loss, initial.ravel(), method="L-BFGS-B", jac=True,
                       options={"maxiter": self.rounds, "ftol": 1e-8, "gtol": 1e-7})
        if not np.isfinite(fit.fun) or not np.isfinite(fit.x).all():
            raise RuntimeError(f"Leaf optimizer returned invalid values: {fit.message}")
        return fit.x.reshape(initial.shape), float(fit.fun), bool(fit.success)

    def assign(self, vector, leaf):
        """Maximize teacher-weighted logits with a one-to-one matching in each bucket."""
        item_score = self.weights.T @ (self.x @ vector)
        assignment = leaf.copy()
        for members in self.buckets:
            if len(members) > 1 and np.any(item_score[members]):
                row, col = linear_sum_assignment(item_score[members, :len(members)], maximize=True)
                assignment[members[row]] = col
        gain = np.sum(item_score[np.arange(len(leaf)), assignment] - item_score[np.arange(len(leaf)), leaf])
        return assignment, float(gain / self.weights.sum())

    def optimize(self, start, alternations):
        leaf = start.copy()
        vector = None
        trace = []
        for _ in range(alternations):
            vector, loss, converged = self.fit(leaf, vector)
            updated, gain = self.assign(vector, leaf)
            changed = int(np.count_nonzero(updated != leaf))
            trace.append({"regularized_nll_nats": loss, "student_converged": converged,
                          "assignment_gain_nats": gain, "changed_items": changed})
            if changed == 0 or gain <= 1e-10:
                break
            leaf = updated
        return leaf, trace


def frequency_ranks(bucket, frequency):
    """Assign more frequent items smaller ranks and break ties by catalog order."""
    order = np.lexsort((np.arange(len(bucket)), -frequency, bucket))
    sizes = np.bincount(bucket)
    first = np.repeat(np.r_[0, sizes.cumsum()[:-1]], sizes)
    rank = np.empty(len(bucket), dtype=np.int64)
    rank[order] = np.arange(len(bucket)) - first
    return rank


def fit_prefix(x, target_bucket, n_buckets, seed, epochs):
    """Fit one shared full-prefix text classifier for all final-token assignments."""
    torch.manual_seed(seed)
    batch_rng = np.random.default_rng(seed)
    matrix = torch.tensor(x, dtype=torch.float32)
    target = torch.tensor(target_bucket)
    coef = torch.zeros((x.shape[1], n_buckets), requires_grad=True)
    optimizer = torch.optim.AdamW([coef], lr=0.015, weight_decay=0.03)
    for _ in range(epochs):
        order = batch_rng.permutation(len(x))
        for start in range(0, len(x), 512):
            batch = order[start:start + 512]
            optimizer.zero_grad()
            loss = F.cross_entropy(matrix[batch] @ coef, target[batch])
            loss.backward()
            optimizer.step()
    return coef.detach().numpy()


def leaf_metrics(x, y, bucket, leaf, vector):
    width = int(leaf.max()) + 1
    size = np.bincount(bucket)[bucket[y]]
    logits = x @ vector
    rows = np.arange(len(x))
    normalization = np.logaddexp.accumulate(logits, axis=1)
    gold = logits[rows, leaf[y]]
    bits = (normalization[rows, size - 1] - gold) / np.log(2)
    outranks = (logits > gold[:, None]) & (np.arange(width) < size[:, None])
    rank = 1 + outranks.sum(axis=1)
    # Catalog order breaks exact ties within the same bucket.
    ties = (logits == gold[:, None]) & (np.arange(width) < size[:, None])
    for row in np.flatnonzero(ties.sum(axis=1) > 1):
        earlier = np.flatnonzero(bucket[:y[row]] == bucket[y[row]])
        rank[row] += np.count_nonzero(logits[row, leaf[earlier]] == gold[row])
    return {"leaf_nll_bits": bits, "leaf_top1": rank == 1, "leaf_mrr": 1 / rank}


def full_rank(x, y, histories, bucket, pref_vector, variants):
    width = np.bincount(bucket)[bucket]
    item_ids = np.arange(len(bucket))
    seen = profile(histories, len(bucket)).tocsr()
    ranks = {name: np.empty(len(x), dtype=np.int64) for name in variants}
    for start in range(0, len(x), 128):
        batch = slice(start, min(start + 128, len(x)))
        prefix = (x[batch].astype(np.float32) @ pref_vector)[:, bucket]
        repeated = seen[batch].nonzero()
        gold = y[batch]
        for name, (leaf, vector) in variants.items():
            logits = x[batch] @ vector
            normalizer = np.logaddexp.accumulate(logits, axis=1)
            scores = prefix + logits[:, leaf] - normalizer[:, width - 1]
            scores[repeated] = -np.inf
            truth = scores[np.arange(len(gold)), gold, None]
            outranks = (scores > truth) | ((scores == truth) & (item_ids < gold[:, None]))
            ranks[name][batch] = np.where(np.isfinite(truth.ravel()), 1 + outranks.sum(axis=1), len(bucket) + 1)
    return {name: {"hit10": rank <= 10, "ndcg10": np.where(rank <= 10, 1 / np.log2(rank + 1), 0)}
            for name, rank in ranks.items()}


def metric_means(metrics, subset):
    return {key: float(values[subset].mean()) for key, values in metrics.items()}


def comparison(cases, mask, reference):
    """Paired mean and normal-approximation 95% interval over identical users."""
    paired = {}
    for name, metrics in cases.items():
        if name == reference:
            continue
        paired[name] = {}
        for key, values in metrics.items():
            change = values[mask].astype(np.float64) - cases[reference][key][mask]
            mean = float(change.mean())
            margin = float(1.96 * change.std(ddof=1) / np.sqrt(len(change)))
            paired[name][key] = {"delta": mean, "ci95": [mean - margin, mean + margin]}
    return paired


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/Beauty")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dims", type=int, default=48)
    parser.add_argument("--l2", type=float, default=0.001)
    parser.add_argument("--leaf-iters", type=int, default=28)
    parser.add_argument("--alternations", type=int, default=4)
    parser.add_argument("--prefix-epochs", type=int, default=10)
    parser.add_argument("--shuffle-control", action="store_true",
                        help="Test foldwise shuffled probability rows with the selected true-teacher weight")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)

    items, users, sequences, _ = load_data()
    origin = read(REFERENCE / "training.json")
    source_path = REFERENCE / "Beauty.sem_ids"
    source = read(source_path)
    codes = np.array([source[asin] for asin in items])
    bucket = codes[:, 3]
    width = int(codes[:, 4].max()) + 1
    if codes.shape != (len(items), 5) or np.unique(codes, axis=0).shape[0] != len(items):
        raise ValueError("Invalid base catalog SID table")
    train = [row[:-2] for row in sequences]
    frequency = np.bincount(np.concatenate(train), minlength=len(items))
    observed = np.flatnonzero(frequency)
    histories = [[row[:-holdout][-MAX_HISTORY:] for row in sequences] for holdout in (3, 2, 1)]
    y_train, y_val, y_test = [np.array([row[-holdout] for row in sequences]) for holdout in (3, 2, 1)]
    x_train, x_val, x_test = history_features(features(), observed, histories, args.dims)
    real = sp.csr_matrix((np.ones(len(y_train)), (np.arange(len(y_train)), y_train)),
                         shape=(len(y_train), len(items)))
    teacher, folds = crossfit_teacher(train, histories[0], len(items), args.seed, 3, 32)
    print("Prepared three cross-fitted teachers and text history features", flush=True)

    truth_fit = LeafObjective(x_train, real, bucket, width, args.l2, args.leaf_iters)
    leaf_order = {"catalog": codes[:, 4], "popularity": frequency_ranks(bucket, frequency)}
    leaf_order["truth"], traces = truth_fit.optimize(leaf_order["popularity"], args.alternations)
    trace = {"truth": traces}
    dev_vectors, fit_summary, dev_metrics = {}, {}, {}
    competing_val = truth_fit.bucket_size[y_val] > 1

    def fit_evaluator(name, leaf):
        vector, loss, converged = truth_fit.fit(leaf)
        dev_vectors[name] = vector
        fit_summary[name] = {"regularized_nll_nats": loss, "converged": converged}
        metrics = leaf_metrics(x_val, y_val, bucket, leaf, vector)
        dev_metrics[name] = {"all": metric_means(metrics, slice(None)),
                             "competing": metric_means(metrics, competing_val)}
        print(f"{name}: {dev_metrics[name]['competing']['leaf_nll_bits']:.5f} dev bits", flush=True)

    for name, leaf in leaf_order.items():
        fit_evaluator(name, leaf)
    weights = (0.25, 1.0, 4.0)
    for weight in weights:
        name = f"cf_{weight:g}"
        mixed = LeafObjective(x_train, real + weight * teacher, bucket, width, args.l2, args.leaf_iters)
        leaf_order[name], trace[name] = mixed.optimize(leaf_order["popularity"], args.alternations)
        fit_evaluator(name, leaf_order[name])
    cf_names = [f"cf_{weight:g}" for weight in weights]
    selected = min(cf_names, key=lambda name: dev_metrics[name]["competing"]["leaf_nll_bits"])
    finalists = ("catalog", "popularity", "truth", selected)
    shuffled = None
    if args.shuffle_control:
        weight = float(selected.split("_")[1])
        name = f"shuffled_cf_{weight:g}"
        shuffled = shuffle_teacher(teacher, folds, args.seed + 1)
        mixed = LeafObjective(x_train, real + weight * shuffled, bucket, width, args.l2, args.leaf_iters)
        leaf_order[name], trace[name] = mixed.optimize(leaf_order["popularity"], args.alternations)
        fit_evaluator(name, leaf_order[name])
        finalists += (name,)

    pref_vector = fit_prefix(x_train, bucket[y_train], int(bucket.max()) + 1, args.seed, args.prefix_epochs)
    variant_params = {name: (leaf_order[name], dev_vectors[name]) for name in finalists}
    results = {}
    for split, x, target, history in zip(("validation", "test"), (x_val, x_test),
                                         (y_val, y_test), histories[1:], strict=True):
        competing = truth_fit.bucket_size[target] > 1
        full = full_rank(x, target, history, bucket, pref_vector, variant_params)
        by_user = {name: {**leaf_metrics(x, target, bucket, leaf, vector), **full[name]}
                   for name, (leaf, vector) in variant_params.items()}
        prefix_logits = x.astype(np.float32) @ pref_vector
        results[split] = {
            "competing_queries": int(competing.sum()),
            "seen_targets": int(sum(item in row for item, row in zip(target, history, strict=True))),
            "prefix_top1": float((prefix_logits.argmax(axis=1) == bucket[target]).mean()),
            "prefix_nll_bits": float(((logsumexp(prefix_logits, axis=1)
                                        - prefix_logits[np.arange(len(target)), bucket[target]]) / np.log(2)).mean()),
            "metrics": {name: {"all": metric_means(metrics, slice(None)),
                               "competing": metric_means(metrics, competing)} for name, metrics in by_user.items()},
            "paired_all_vs_truth": comparison(by_user, slice(None), "truth"),
            "paired_competing_vs_truth": comparison(by_user, competing, "truth"),
            "paired_all_vs_popularity": comparison(by_user, slice(None), "popularity"),
            "paired_competing_vs_popularity": comparison(by_user, competing, "popularity"),
        }
        if shuffled is not None:
            pair = {key: by_user[key] for key in (selected, finalists[-1])}
            results[split]["paired_all_cf_vs_shuffled"] = comparison(pair, slice(None), finalists[-1])[selected]
            results[split]["paired_competing_cf_vs_shuffled"] = comparison(pair, competing, finalists[-1])[selected]
        print(f"Finished {split} ranking", flush=True)

    configuration = {**vars(args), "output": str(args.output), "folds": 3, "teacher_top_k": 32,
                     "teacher_weights": list(weights), "max_history": MAX_HISTORY,
                     "cf_selection": "minimum validation leaf NLL in non-singleton buckets",
                     "shuffle_control_seed": args.seed + 1 if args.shuffle_control else None}
    manifest = {"dataset": origin["dataset"], "encoder": origin["encoder"], "split": origin["split"],
                "source_sid": str(source_path.relative_to(WORKSPACE)), "source_sid_sha256": digest(source_path),
                "data_sha256": {name: digest(CACHE / name) for name in (
                    "Beauty.inter.json", "items.json", "Beauty.emb-sentence-t5-base-td.npy")},
                "configuration": configuration}
    for name in finalists:
        variant = {**manifest, "method": f"fixed_prefix_leaf_{name}", "leaf_order": name,
                   "training_trace": trace.get(name, [])}
        if name.startswith(("cf_", "shuffled_cf_")):
            variant["teacher_weight"] = float(name.rsplit("_", 1)[1])
        stats = export_sids(args.output / name, items, list(codes[:, :4].T), observed, variant,
                           leaf_ranks=leaf_order[name])
        expected = [int(value) + 1 for value in codes.max(axis=0)]
        if stats["codebook_sizes"] != expected or stats["after_leaf"]["num_unique_sids"] != len(items):
            raise ValueError("Changed SID widths or produced a collision")
        published = read(args.output / name / "Beauty.sem_ids")
        if any(published[item] != [*codes[i, :4], leaf_order[name][i]] for i, item in enumerate(items)):
            raise ValueError("Export changed the catalog alignment or an assigned SID")
    teacher_gold = np.asarray(teacher[np.arange(len(y_train)), y_train]).ravel()
    output = {**manifest, "method": "fixed_prefix_leaf_experiment", "queries": len(users),
              "teacher_query_coverage": float((teacher.getnnz(axis=1) > 0).mean()),
              "teacher_mean_candidates": float(teacher.getnnz(axis=1).mean()),
              "teacher_gold_coverage": float((teacher_gold > 0).mean()),
              "teacher_mean_gold_probability": float(teacher_gold.mean()),
              "selected_cf": selected, "validation_selection": dev_metrics, "training_trace": trace,
              "truth_only_evaluator_fit": fit_summary,
              "changed_vs_popularity": {name: int((leaf != leaf_order["popularity"]).sum())
                                        for name, leaf in leaf_order.items()}, **results}
    if shuffled is not None:
        shuffled_gold = np.asarray(shuffled[np.arange(len(y_train)), y_train]).ravel()
        output["shuffled_teacher_gold_coverage"] = float((shuffled_gold > 0).mean())
        output["shuffled_teacher_mean_gold_probability"] = float(shuffled_gold.mean())
    (args.output / "results.json").write_text(json.dumps(output, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    print(args.output / "results.json")


if __name__ == "__main__":
    main()
