"""Propose fourth- and fifth-digit assignments with a frozen, cross-fitted SID student."""

import argparse
from pathlib import Path

import numpy as np
from numba import njit
from scipy.special import logsumexp

from slot_exchange import optimize_slots
from train import (CACHE, FOLDS, HERE, PRIOR, ROUNDS, SEED, TOP_K, TRIALS, build_training_graph,
                   digest, export_sids, load_data, read, teacher_folds, write_json)


BASE = HERE / "outputs/Beauty/se"
OUTPUT = HERE / "outputs/slots"
STRENGTH = 0.25
MASS_SCALE = 0.15
BEAM = 20
LOG_TWO = np.log(2.0)


class Slots:
    """Index the only allowed moves, within one third-level parent."""

    def __init__(self, codes):
        self.codes = codes
        parent = codes[:, 2]
        size = np.bincount(parent)
        self.bounds = np.r_[0, size.cumsum()]
        self.order = np.lexsort((codes[:, 4], codes[:, 3], parent))
        self.offset = np.argsort(self.order) - self.bounds[parent]
        self.cost_shape = (len(codes), size.max())


class SlotCost:
    def __init__(self, slots, values):
        self.shape = (len(values), len(values))
        self.values = values
        self.offset = slots.offset

    def __getitem__(self, key):
        item, slot = key
        return self.values[item, self.offset[slot]]


@njit
def add_teacher(cost, codes, order, bounds, bucket_cost, leaf, bias, ptr, items, weight, start):
    """Each sparse row spreads its confidence over all of its direct candidates."""
    for row in range(len(leaf)):
        event = start + row
        for pos in range(ptr[event], ptr[event + 1]):
            item = items[pos]
            parent = codes[item, 2]
            for k in range(bounds[parent], bounds[parent + 1]):
                slot = order[k]
                bucket, rank = codes[slot, 3], codes[slot, 4]
                nll = bucket_cost[row, bucket] - leaf[row, rank] - bias[bucket, rank]
                cost[item, k - bounds[parent]] += weight[pos] * nll / LOG_TWO


@njit
def add_labels(nll, margin, codes, order, bounds, bucket_cost, leaf, bias, target, logits, cutoffs, sizes):
    """Compare each hypothetical slot with the other buckets and the other legal leaves."""
    for row, item in enumerate(target):
        parent = codes[item, 2]
        for k in range(bounds[parent], bounds[parent + 1]):
            slot = order[k]
            bucket, rank = codes[slot, 3], codes[slot, 4]
            offset = k - bounds[parent]
            z = logits[row, bucket]
            # Remove this candidate before taking the twentieth competitor.
            boundary = cutoffs[row, 0] if z >= cutoffs[row, 1] else cutoffs[row, 1]
            penalty = np.logaddexp(0.0, boundary - z)
            score = leaf[row, rank] + bias[bucket, rank]
            if sizes[bucket] > 1:
                other = -np.inf
                for alt in range(sizes[bucket]):
                    if alt != rank:
                        other = max(other, leaf[row, alt] + bias[bucket, alt])
                penalty += np.logaddexp(0.0, other - score)
            nll[item, offset] += (bucket_cost[row, bucket] - score) / LOG_TWO
            margin[item, offset] += penalty / LOG_TWO


def weighted_teacher(direct):
    mass = np.asarray(direct.sum(axis=1)).ravel()
    weights = direct.data / np.repeat(mass + MASS_SCALE, np.diff(direct.indptr))
    return weights, mass / (mass + MASS_SCALE)


def fold_costs(slots, scores, bias, target, direct, shuffled, costs):
    """Accumulate the costs once. No logits or histories change during the swaps."""
    bucket, leaf = scores
    codes = slots.codes
    sizes = np.bincount(codes[:, 3], minlength=bucket.shape[1])
    legal = np.arange(leaf.shape[1])[None, :] < sizes[:, None]
    if not sizes.min() or not legal[codes[:, 3], codes[:, 4]].all():
        raise ValueError("Expected contiguous legal slots in every SE bucket")
    bias = bias.astype(np.float64)
    exp_bias = np.exp(np.where(legal, bias, -np.inf))
    teacher_weight, confidence = weighted_teacher(direct)
    shuffled_weight, shuffled_confidence = weighted_teacher(shuffled)
    np.testing.assert_array_equal(np.sort(confidence), np.sort(shuffled_confidence))
    for start in range(0, len(target), 512):
        part = slice(start, start + 512)
        z, u = bucket[part].astype(np.float64), leaf[part].astype(np.float64)
        cutoffs = np.partition(z, (-BEAM - 1, -BEAM), axis=1)[:, -BEAM - 1:-BEAM + 1].copy()
        # -log p(bucket | h) + log Z_leaf(h,bucket), before subtracting the leaf logit.
        maximum = u.max(axis=1, keepdims=True)
        normalizer = np.log(np.exp(u - maximum) @ exp_bias.T) + maximum
        bucket_cost = logsumexp(z, axis=1, keepdims=True) - z + normalizer
        if not np.isfinite(bucket_cost).all():
            raise ValueError("Nonfinite student slot cost")
        args = (codes, slots.order, slots.bounds, bucket_cost, u, bias)
        add_labels(costs["nll"], costs["margin"], *args, target[part], z, cutoffs, sizes)
        for name, matrix, weight in (("teacher", direct, teacher_weight),
                                     ("shuffled", shuffled, shuffled_weight)):
            add_teacher(costs[name], *args, matrix.indptr, matrix.indices, weight, start)
    return float(confidence.mean())


def score_slots(slots, predictions, train):
    scores = (predictions["bucket_logits"], predictions["leaf_logits"])
    bias = predictions["bucket_bias"]
    targets, fold = predictions["target"], predictions["fold"]
    costs = {key: np.zeros(slots.cost_shape) for key in ("nll", "margin", "teacher", "shuffled")}
    diagnostics = []
    start = 0
    for f, (y, teacher, shuffled, _, stats) in enumerate(teacher_folds(train, len(slots.codes))):
        part = slice(start, start + len(y))
        np.testing.assert_array_equal(targets[part], y)
        np.testing.assert_array_equal(fold[part], f)
        logits = tuple(array[part] for array in scores)
        confidence = fold_costs(slots, logits, bias[f], y, teacher, shuffled, costs)
        diagnostics.append({**stats, "mean_confidence": confidence})
        print(f"Fold {f}: {len(y)} queries, mean confidence {confidence:.5f}", flush=True)
        start = part.stop
    if start != len(targets) or len(diagnostics) != FOLDS:
        raise ValueError("Student and teacher did not cover the same training rows")
    return costs, diagnostics


def variants(costs):
    labels = costs["nll"] + costs["margin"]
    yield "entropy", labels, 0.0
    yield "labels", labels, STRENGTH
    yield "distill", labels + costs["teacher"], STRENGTH
    yield "shuffled", labels + costs["shuffled"], STRENGTH
    yield "no_margin", costs["nll"] + costs["teacher"], STRENGTH


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--student", type=Path, default=OUTPUT)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    items, users, sequences, _ = load_data()
    initial = read(BASE / "training.json")
    table = read(BASE / "Beauty.sem_ids")
    codes = np.asarray([table[item] for item in items])
    slots = Slots(codes)
    graph, split = build_training_graph(dict(zip(users, sequences)), len(items))
    train = [row[:-2] for row in sequences]
    warm = np.flatnonzero(graph.getnnz(axis=1))
    student = read(args.student / "student.json")
    prediction = args.student / "student.npz"
    if (split != initial["split"] or student["codebook_sha256"] != digest(BASE / "Beauty.sem_ids")
            or student["predictions_sha256"] != digest(prediction)
            or any(student["inputs_sha256"][name] != digest(CACHE / name) for name in ("Beauty.inter.json", "items.json"))):
        raise ValueError("Student logits, SE codebook or Beauty inputs changed")
    with np.load(prediction, allow_pickle=False) as predictions:
        costs, folds = score_slots(slots, predictions, train)
    events = sum(row["queries"] for row in folds)
    if events != split["train_adjacent_pairs"]:
        raise ValueError("Missing training events")
    metadata = {key: initial[key] for key in ("dataset", "encoder", "embedding_shape", "split")}
    metadata.update(seed=SEED, rounds=ROUNDS, trials=TRIALS, prior=PRIOR, folds=folds, top_k=TOP_K,
                    mass_scale=MASS_SCALE, bucket_cutoff=BEAM, student_sha256=student["predictions_sha256"],
                    initial_sha256=student["codebook_sha256"], inputs_sha256=student["inputs_sha256"],
                    leaf_order="optimized_slot", code_sha256={name: digest(HERE / name) for name in
                                                             ("slot_loss.py", "slot_exchange.py", "train.py")})
    report = {}
    catalog = np.arange(len(items))
    for name, cost, strength in variants(costs):
        permutation, trace = optimize_slots(codes, graph, SlotCost(slots, cost), events,
                                            strength=strength, seed=SEED, rounds=ROUNDS, trials=TRIALS)
        new = codes[permutation]
        parts = {key: float(values[catalog, slots.offset[permutation]].sum() / events)
                 for key, values in costs.items()}
        changes = {"different_bucket": int((new[:, 3] != codes[:, 3]).sum()),
                   "different_leaf": int((new[:, 4] != codes[:, 4]).sum())}
        info = {**metadata, "method": name, "strength": strength, "history": trace,
                "surrogate_bits_per_query": parts, **changes}
        destination = args.output / name
        export_sids(destination, items, list(new[:, :4].T), warm, info, leaf_ranks=new[:, 4])
        saved = read(destination / "Beauty.sem_ids")
        np.testing.assert_array_equal(new, [saved[item] for item in items])
        report[name] = {"sid_sha256": digest(destination / "Beauty.sem_ids"), "strength": strength,
                        "surrogate_bits_per_query": parts, **changes, **trace[-1]}
        print(name, report[name], flush=True)
    write_json(args.output / "summary.json", {**metadata, "results": report})


if __name__ == "__main__":
    main()
