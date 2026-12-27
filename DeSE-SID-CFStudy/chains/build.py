"""Build SID codebooks with a common directed transition rule across buckets."""

import argparse
import heapq
import shutil
import sys
from pathlib import Path

import numpy as np
from numba import njit
from scipy.sparse import csr_matrix

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
OUTPUT = HERE / "outputs/Beauty"

sys.path.insert(0, str(STUDY))
from roles.build import (BASE, CACHE, OUTPUT as ROLES, SEED, build_training_graph, catalog, digest, entropy,
                         export_sids, load_data, processed_dir, read, stage_se_cache, write_json)

sys.path.insert(0, str(STUDY / "prefix"))
from slot_exchange import _bucket_gain


STRENGTH = 2.0
ROUNDS = 5
UNIFORM_TRIALS = 8


def slots_for(codes):
    # A chronological edge is expected to advance one slot (decrease the last digit).
    return np.lexsort((-codes[:, 4], codes[:, 3]))


def paths(items, directed, tie):
    """Extract disjoint directed chains, giving heavily observed transitions priority."""
    edges = directed[items][:, items].tocoo()
    order = np.lexsort((tie[items[edges.col]], tie[items[edges.row]], -edges.data))
    group = np.arange(len(items))
    successor = np.full(len(items), -1, dtype=np.int64)
    predecessor = successor.copy()
    weights = np.zeros(len(items), dtype=np.float64)

    def find(node):
        while node != group[node]:
            group[node] = group[group[node]]
            node = group[node]
        return node

    for edge in order:
        left, right = edges.row[edge], edges.col[edge]
        if successor[left] >= 0 or predecessor[right] >= 0:
            continue
        a, b = find(left), find(right)
        if a != b:
            group[b] = a
            successor[left], predecessor[right] = right, left
            weights[left] = edges.data[edge]

    for start in np.flatnonzero((predecessor < 0) & (successor >= 0)):
        nodes = [start]
        while successor[nodes[-1]] >= 0:
            nodes.append(successor[nodes[-1]])
        yield items[nodes], weights[nodes[:-1]]


def free_runs(at, bounds, buckets):
    for bucket in buckets:
        start, end = bounds[bucket:bucket + 2]
        vacancy = at[start:end] < 0
        changes = np.flatnonzero(np.diff(np.r_[False, vacancy, False])) + start
        for first, stop in changes.reshape(-1, 2):
            yield int(first), int(stop), int(bucket)


def pack_parent(at, runs, items, codes, directed, tie):
    queue = []

    def enqueue(path, weights):
        if weights.size:
            heapq.heappush(queue, (-weights.sum(), tie[path[0]], path, weights))

    for path, weights in paths(items, directed, tie):
        enqueue(path, weights)

    while queue and runs:
        length = max(stop - start for start, stop, _ in runs)
        if length < 2:
            break
        _, _, path, weights = heapq.heappop(queue)
        n = min(length, len(path))
        sums = np.r_[0.0, weights.cumsum()]
        left = int(np.argmax(sums[n - 1:] - sums[:len(path) - n + 1]))
        right = left + n
        fragment = path[left:right]
        old_bucket = codes[fragment, 3]
        eligible = [entry for entry in runs if entry[1] - entry[0] >= n]
        location = min(eligible, key=lambda span: (-int((old_bucket == span[2]).sum()), span[1] - span[0], span[0]))
        start, stop, bucket = location
        at[start:start + n] = fragment
        runs.remove(location)
        if start + n < stop:
            runs.append((start + n, stop, bucket))
        enqueue(path[:left], weights[:max(0, left - 1)])
        enqueue(path[right:], weights[right:])


def pack(codes, directed, active, tie):
    order = slots_for(codes)
    bounds = np.r_[0, np.bincount(codes[:, 3]).cumsum()]
    at = np.where(active[order], -1, order)
    for parent in np.unique(codes[:, 2]):
        parent_rows = np.flatnonzero(codes[:, 2] == parent)
        buckets = np.unique(codes[parent_rows, 3])
        items = parent_rows[active[parent_rows]]
        pack_parent(at, list(free_runs(at, bounds, buckets)), items, codes, directed, tie)

        # Where no chain was assigned, keep each item in its own slot or bucket if possible.
        candidate_slots = np.flatnonzero(codes[order, 2] == parent)
        empty = candidate_slots[at[candidate_slots] < 0]
        remaining = np.setdiff1d(items, at[candidate_slots], assume_unique=False)
        home = empty[np.isin(order[empty], remaining)]
        at[home] = order[home]
        empty = empty[at[empty] < 0]
        remaining = remaining[~np.isin(remaining, order[home])]
        for bucket in buckets:
            free = empty[codes[order[empty], 3] == bucket]
            local = remaining[codes[remaining, 3] == bucket]
            count = min(len(local), len(free))
            at[free[:count]] = local[:count]
        remaining = remaining[~np.isin(remaining, at[candidate_slots])]
        at[empty[at[empty] < 0]] = remaining[np.argsort(tie[remaining])]
    return at


@njit
def edge_value(indices, indptr, weights, source, target):
    lo, hi = indptr[source], indptr[source + 1]
    pos = lo + np.searchsorted(indices[lo:hi], target)
    if pos < hi and indices[pos] == target:
        return weights[pos]
    return 0.0


@njit
def local_rule(at, bucket, indexes, indptr, weights, left, right):
    score = 0.0
    for index, pos in enumerate((left - 1, left, right - 1, right)):
        if pos < 0 or pos + 1 >= len(at) or bucket[pos] != bucket[pos + 1]:
            continue
        if index >= 2 and (pos == left - 1 or pos == left):
            # Count a shared slot edge in the left pair only.
            continue
        score += edge_value(indexes, indptr, weights, at[pos], at[pos + 1])
    return score


@njit
def exchange(at, where, proposals, active, bucket, starts, parent_volume, degrees, volume,
             direct_idx, direct_ptr, direct_weight, local_idx, local_ptr, local_weight,
             bucket_gains, n_events, hard_entropy, max_entropy):
    """Evaluate both parts of the exact objective under a one-to-one slot swap."""
    marked = np.zeros(len(at), dtype=np.bool_)
    accepted = 0
    across = 0
    rule_gain = 0.0
    entropy_before = hard_entropy
    for item, alternative, mode in proposals:
        left = where[item]
        if mode != 0:
            destination = left + mode
            if destination < 0 or destination >= len(at) or bucket[destination] != bucket[left]:
                continue
            # Hold the anchor in place and move the other endpoint next to it.
            item, alternative = alternative, at[destination]
            left = where[item]
        right = where[alternative]
        if left == right or not active[item] or not active[alternative]:
            continue
        b, c = bucket[left], bucket[right]
        old = local_rule(at, bucket, direct_idx, direct_ptr, direct_weight, left, right)
        at[left], at[right] = alternative, item
        weight = local_rule(at, bucket, direct_idx, direct_ptr, direct_weight, left, right) - old
        reduction = 0.0
        if b != c:
            gain_b = _bucket_gain(at[starts[b]:starts[b + 1]], marked, degrees, local_ptr, local_idx,
                                  local_weight, parent_volume[b], volume)
            gain_c = _bucket_gain(at[starts[c]:starts[c + 1]], marked, degrees, local_ptr, local_idx,
                                  local_weight, parent_volume[c], volume)
            reduction = gain_b + gain_c - bucket_gains[b] - bucket_gains[c]
        if hard_entropy - reduction <= max_entropy + 1e-10 and reduction + STRENGTH * weight / n_events > 1e-12:
            where[item], where[alternative] = right, left
            hard_entropy -= reduction
            rule_gain += weight
            accepted += 1
            if b != c:
                across += 1
                bucket_gains[b], bucket_gains[c] = gain_b, gain_c
        else:
            at[left], at[right] = item, alternative
    return entropy_before - hard_entropy, rule_gain, accepted, across


def edge_metrics(codes, source, target, weights):
    same = codes[source, 3] == codes[target, 3]
    offset = codes[target, 4] - codes[source, 4]
    return {
        "events": int(weights.sum()),
        "same_parent": int(weights[codes[source, 2] == codes[target, 2]].sum()),
        "same_bucket": int(weights[same].sum()),
        "minus1": int(weights[same & (offset == -1)].sum()),
        "plus1": int(weights[same & (offset == 1)].sum()),
    }


def track(at, code_by_slot, graph, direct):
    codes = code_by_slot[np.argsort(at)]
    edges = direct.tocoo()
    values = edge_metrics(codes, edges.row, edges.col, edges.data)
    bits = entropy(codes[:, :4], graph)
    return {"entropy_bits": bits, "rule_weight": values["minus1"],
            "loss_bits": bits - STRENGTH * values["minus1"] / values["events"]}


def warm_start(initial, reverse, active):
    order = slots_for(initial)
    at = slots_for(reverse)
    where = np.argsort(at)
    for slot, item in enumerate(order):
        if not active[item] and at[slot] != item:
            old, other = where[item], at[slot]
            at[old], at[slot] = other, item
            where[other], where[item] = old, slot
    return at


def improve(initial, reverse, graph, direct, active):
    order = slots_for(initial)
    code_by_slot = initial[order]
    bucket = code_by_slot[:, 3]
    starts = np.r_[0, np.bincount(bucket).cumsum()]
    parent = initial[:, 2]
    at = warm_start(initial, reverse, active)
    where = np.argsort(at)
    degrees = np.asarray(graph.sum(axis=1)).ravel()
    volume = degrees.sum()
    parent_volume = np.bincount(parent, weights=degrees)[code_by_slot[starts[:-1], 2]]
    mask = np.zeros(len(at), dtype=bool)
    graph_edges = graph.tocoo()
    same_parent = parent[graph_edges.row] == parent[graph_edges.col]
    local = csr_matrix((graph_edges.data[same_parent], (graph_edges.row[same_parent], graph_edges.col[same_parent])),
                       shape=graph.shape)
    bucket_gains = np.asarray([
        _bucket_gain(at[start:stop], mask, degrees, local.indptr, local.indices, local.data, parent_volume[b], volume)
        for b, (start, stop) in enumerate(zip(starts[:-1], starts[1:], strict=True))
    ])

    edges = direct.tocoo()
    eligible = parent[edges.row] == parent[edges.col]
    source, target = edges.row[eligible], edges.col[eligible]
    guided = np.concatenate((np.column_stack((source, target, np.ones(len(source), dtype=np.int64))),
                             np.column_stack((target, source, -np.ones(len(source), dtype=np.int64)))))
    candidates = np.flatnonzero(active)
    by_parent = candidates[np.argsort(parent[candidates], kind="stable")]
    bound = np.r_[0, np.bincount(parent[candidates], minlength=parent.max() + 1).cumsum()]
    uniform = np.repeat(candidates, UNIFORM_TRIALS)
    group = parent[uniform]
    rng = np.random.default_rng(SEED)
    trace = [{"round": 0, **track(at, code_by_slot, graph, direct)}]
    cap = entropy(initial[:, :4], graph)
    n_events = direct.sum()
    for epoch in range(1, ROUNDS + 1):
        partner = by_parent[rng.integers(bound[group], bound[group + 1])]
        proposals = np.concatenate((guided, np.column_stack((uniform, partner, np.zeros_like(uniform)))))
        rng.shuffle(proposals)
        previous = trace[-1]
        reduction, gain, swaps, across = exchange(
            at, where, proposals, active, bucket, starts, parent_volume, degrees, volume,
            direct.indices, direct.indptr, direct.data, local.indices, local.indptr, local.data,
            bucket_gains, n_events, previous["entropy_bits"], cap)
        checked = track(at, code_by_slot, graph, direct)
        np.testing.assert_allclose(checked["entropy_bits"], previous["entropy_bits"] - reduction, rtol=0, atol=1e-9)
        np.testing.assert_equal(checked["rule_weight"], previous["rule_weight"] + gain)
        np.testing.assert_array_equal(where[at], np.arange(len(at)))
        if checked["entropy_bits"] > cap + 1e-9 or checked["loss_bits"] > previous["loss_bits"] + 1e-9:
            raise ValueError("The full objective violates the entropy cap or moved in the wrong direction")
        trace.append({"round": epoch, "swaps": swaps, "cross_bucket_swaps": across, **checked})
    return at, trace


def verify(codes, initial, active):
    np.testing.assert_array_equal(codes[:, :3], initial[:, :3])
    np.testing.assert_array_equal(codes[~active], initial[~active])
    np.testing.assert_array_equal(codes[slots_for(codes)], initial[slots_for(initial)])


def measure(codes, initial, graph, direct, sequences, days):
    out = {"entropy_bits": entropy(codes[:, :4], graph),
           "bucket_changes": int((codes[:, 3] != initial[:, 3]).sum()),
           "leaf_changes": int((codes[:, 4] != initial[:, 4]).sum())}
    for split, end in (("train", None), ("validation", -2), ("test", -1)):
        if end is None:
            source = np.concatenate([row[:-3] for row in sequences])
            target = np.concatenate([row[1:-2] for row in sequences])
            tied = np.concatenate([row[:-3] == row[1:-2] for row in days])
        else:
            source = np.asarray([row[end - 1] for row in sequences])
            target = np.asarray([row[end] for row in sequences])
            tied = np.asarray([row[end - 1] == row[end] for row in days])
        weights = np.ones(len(source), dtype=np.int64)
        groups = {"all": np.ones(len(source), dtype=bool), "same_day": tied, "later_day": ~tied}
        if end is not None:
            unseen = np.asarray(direct[source, target] + direct[target, source]).ravel() == 0
            groups["later_day_unseen_both"] = ~tied & unseen
        out[split] = {label: edge_metrics(codes, source[keep], target[keep], weights[keep])
                      for label, keep in groups.items()}
    return out


def stage_reverse_cache(out):
    for seed in (42, 43, 44):
        source = ROLES / "probe/reverse" / f"seed-{seed}"
        destination = out / "probe/reverse" / source.name
        if all((source / name).is_file() for name in ("run.json", "validation.npz", "test.npz")):
            destination.mkdir(parents=True, exist_ok=True)
            for name in ("run.json", "validation.npz", "test.npz"):
                shutil.copyfile(source / name, destination / name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    destination = parser.parse_args().output
    items, users, sequences, days = load_data()
    initial_path, reverse_path = BASE / "Beauty.sem_ids", ROLES / "reverse/Beauty.sem_ids"
    initial, reverse = catalog(initial_path, items), catalog(reverse_path, items)
    np.testing.assert_array_equal(initial[:, :4], reverse[:, :4])
    graph, split, direct = build_training_graph(dict(zip(users, sequences, strict=True)), len(items), return_directed=True)
    direct.sort_indices()
    previous = read(BASE / "training.json")
    if split != previous["split"] or direct.sum() != split["train_adjacent_pairs"]:
        raise ValueError("Training data differ from the hard-SE codebook split")
    active = graph.getnnz(axis=1) > 0
    slot_codes = initial[slots_for(initial)]
    tie = np.random.default_rng(SEED).permutation(len(items))
    direct_order = pack(initial, direct, active, tie)
    joint_order, trace = improve(initial, reverse, graph, direct, active)
    results = {}
    source_hashes = {"se": digest(initial_path), "reverse": digest(reverse_path)}
    processed = processed_dir()
    data_paths = (CACHE / "items.json", CACHE / "Beauty.inter.json", processed / "all_seqs.json",
                  processed / "id_mapping.json")
    common = {"dataset": previous["dataset"], "encoder": previous["encoder"], "split": split, "seed": SEED,
              "source_sid_sha256": source_hashes, "build_sha256": digest(Path(__file__)), "sign": -1,
              "data_sha256": {path.name: digest(path) for path in data_paths},
              "entropy_cap_bits": entropy(initial[:, :4], graph), "strength": STRENGTH, "rounds": ROUNDS,
              "uniform_trials": UNIFORM_TRIALS}
    for name, codes in (("se", initial), ("reverse", reverse), ("pack", slot_codes[np.argsort(direct_order)]),
                        ("joint", slot_codes[np.argsort(joint_order)])):
        result = measure(codes, initial, graph, direct, sequences, days)
        if name in ("pack", "joint"):
            verify(codes, initial, active)
            folder = destination / name
            manifest = {**common, "method": name, "diagnostics": result}
            if name == "joint":
                manifest["trajectory"] = trace
            export_sids(folder, items, list(codes[:, :4].T), np.flatnonzero(active), manifest, leaf_ranks=codes[:, 4])
            np.testing.assert_array_equal(catalog(folder / "Beauty.sem_ids", items), codes)
            result["codebook_sha256"] = digest(folder / "Beauty.sem_ids")
        else:
            result["codebook_sha256"] = source_hashes[name]
        results[name] = result
        print(name, result["entropy_bits"], result["train"]["all"], flush=True)
    stage_se_cache(destination, source_hashes["se"])
    stage_reverse_cache(destination)
    design = destination / "design.json"
    write_json(design, {**common, "results": results, "joint_trajectory": trace})
    print(design, flush=True)


if __name__ == "__main__":
    main()
