"""Optimize the two final SID slots while keeping the top three prefixes fixed."""

import math

import numpy as np
from numba import njit
from scipy import sparse

from train import entropy


MIN_GAIN = 1e-12
AUDIT_ATOL = 1e-9


@njit
def _bucket_gain(members, selected, degrees, indptr, indices, weights, parent_volume, total_volume):
    """Compression from adding the fourth-level bucket under its fixed parent."""
    volume = 0.0
    for item in members:
        selected[item] = True
        volume += degrees[item]

    internal = 0.0
    for item in members:
        for edge in range(indptr[item], indptr[item + 1]):
            if selected[indices[edge]]:
                internal += weights[edge]
    for item in members:
        selected[item] = False

    if internal == 0:
        return 0.0
    return (internal / total_volume) * np.log2(parent_volume / volume)


def _assigned_cost(cost, slots):
    # Some callers expose a virtual dense table backed by parent-local blocks.
    values = np.fromiter((cost[item, int(slot)] for item, slot in enumerate(slots)),
                         count=len(slots), dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("Assigned slot costs must be finite")
    return values


def _verify(codes, graph, cost, slots, catalog, parents, movable, events, strength):
    np.testing.assert_array_equal(np.sort(slots), catalog)
    np.testing.assert_array_equal(parents[slots], parents)
    np.testing.assert_array_equal(slots[~movable], catalog[~movable])
    # A bijection within the fixed parents preserves all bucket counts and
    # distinct complete SIDs. The fifth digit is only an item leaf for SE.
    entropy_bits = entropy(codes[slots, :4], graph)
    assigned = _assigned_cost(cost, slots)
    cost_sum = math.fsum(assigned)
    cost_per_event = cost_sum / events
    return assigned, {"entropy_bits": entropy_bits, "slot_cost_sum": cost_sum,
                      "slot_cost_per_event": cost_per_event, "loss": entropy_bits + strength * cost_per_event,
                      "moved_items": int(np.count_nonzero(slots != catalog))}


def optimize_slots(codes, graph, cost, events, strength=0.25, seed=42, rounds=5, trials=8):
    """Minimize hard SE plus the assigned slot cost averaged over training events.

    Return the permutation mapping items to original catalog slots and a
    trajectory with an initial entry plus one entry for every completed round.
    The cost table only needs shape metadata and scalar indexing.
    """
    codes = np.asarray(codes)
    if (codes.ndim != 2 or codes.shape[1] != 5 or not len(codes) or codes.dtype.kind not in "iu"
            or (codes < 0).any() or len(np.unique(codes, axis=0)) != len(codes)):
        raise ValueError("Expected one distinct five-token integer SID per item")
    for depth in (1, 2, 3):
        links = np.unique(codes[:, depth - 1:depth + 1], axis=0)
        if len(links) != len(np.unique(links[:, 1])):
            raise ValueError("The first four SID levels must use globally nested cluster IDs")

    n_items = len(codes)
    if not sparse.issparse(graph) or graph.shape != (n_items, n_items) or graph.dtype.kind not in "biuf":
        raise ValueError("Expected a real sparse catalog-by-catalog graph")
    graph = sparse.csr_matrix(graph, dtype=np.float64, copy=True)
    graph.sum_duplicates()
    graph.eliminate_zeros()
    if not np.isfinite(graph.data).all() or (graph.data < 0).any():
        raise ValueError("Graph weights must be finite and nonnegative")
    if getattr(cost, "shape", None) != (n_items, n_items):
        raise ValueError("Expected a catalog-by-catalog slot cost table")
    if not np.isfinite(events) or events <= 0 or not np.isfinite(strength):
        raise ValueError("Expected a positive event denominator and finite loss weight")
    if any(not isinstance(value, (int, np.integer)) or value < 0 for value in (rounds, trials)):
        raise ValueError("Rounds and trials must be nonnegative integers")

    degrees = np.asarray(graph.sum(axis=1)).ravel()
    total_volume = float(degrees.sum())
    if not np.isfinite(total_volume):
        raise ValueError("Graph volume must be finite")
    movable = degrees > 0
    catalog = np.arange(n_items)
    slots = catalog.copy()
    _, parents = np.unique(codes[:, 2], return_inverse=True)
    _, first, bucket_of_slot = np.unique(codes[:, 3], return_index=True, return_inverse=True)
    parent_volume = np.bincount(parents, weights=degrees)[parents[first]]

    # A fourth-level bucket only changes the entropy through its internal
    # off-diagonal edge weight times log(parent volume / bucket volume).
    edges = graph.tocoo(copy=False)
    local = (parents[edges.row] == parents[edges.col]) & (edges.row != edges.col)
    local_edges = sparse.csr_matrix((edges.data[local], (edges.row[local], edges.col[local])), shape=graph.shape)
    order = np.argsort(bucket_of_slot, kind="stable")
    bounds = np.r_[0, np.cumsum(np.bincount(bucket_of_slot))]
    position = np.empty_like(order)
    position[order] = catalog
    selected = np.zeros(n_items, dtype=bool)

    def gain_for_bucket(bucket):
        members = order[bounds[bucket]:bounds[bucket + 1]]
        return _bucket_gain(members, selected, degrees, local_edges.indptr, local_edges.indices,
                            local_edges.data, parent_volume[bucket], total_volume)

    bucket_gains = np.array([gain_for_bucket(bucket) for bucket in range(len(first))])
    active = np.flatnonzero(movable)
    by_parent = active[np.argsort(parents[active], kind="stable")]
    parent_ends = np.cumsum(np.bincount(parents[active], minlength=len(np.unique(parents))))
    parent_starts = np.r_[0, parent_ends[:-1]]
    rng = np.random.default_rng(seed)
    assigned, initial = _verify(codes, graph, cost, slots, catalog, parents, movable, events, strength)
    trajectory = [{"epoch": 0, "swaps": 0, "same_bucket_swaps": 0, "cross_bucket_swaps": 0,
                   "gain_bits": 0.0, **initial}]

    for epoch in range(1, rounds + 1):
        source = np.repeat(active, trials)
        group = parents[source]
        partner = by_parent[rng.integers(parent_starts[group], parent_ends[group])]
        candidates = np.column_stack((source, partner))
        rng.shuffle(candidates)
        accepted_entropy = []
        accepted_cost = []
        same_bucket = 0
        for i, j in candidates:
            if i == j:
                continue
            slot_i, slot_j = slots[i], slots[j]
            left, right = bucket_of_slot[slot_i], bucket_of_slot[slot_j]
            new_i, new_j = float(cost[int(i), int(slot_j)]), float(cost[int(j), int(slot_i)])
            if not (math.isfinite(new_i) and math.isfinite(new_j)):
                raise ValueError("Candidate slot costs must be finite")
            cost_gain = math.fsum((assigned[i], assigned[j], -new_i, -new_j)) / events
            entropy_gain = 0.0
            if left != right:
                a, b = position[i], position[j]
                order[a], order[b] = j, i
                left_gain, right_gain = gain_for_bucket(left), gain_for_bucket(right)
                entropy_gain = math.fsum((left_gain, right_gain, -bucket_gains[left], -bucket_gains[right]))

            if entropy_gain + strength * cost_gain > MIN_GAIN:
                slots[i], slots[j] = slot_j, slot_i
                assigned[i], assigned[j] = new_i, new_j
                accepted_entropy.append(entropy_gain)
                accepted_cost.append(cost_gain)
                if left == right:
                    same_bucket += 1
                else:
                    position[i], position[j] = b, a
                    bucket_gains[left], bucket_gains[right] = left_gain, right_gain
            elif left != right:
                order[a], order[b] = i, j

        checked_cost, checked = _verify(codes, graph, cost, slots, catalog, parents, movable, events, strength)
        np.testing.assert_array_equal(assigned, checked_cost)
        entropy_gain = math.fsum(accepted_entropy)
        cost_gain = math.fsum(accepted_cost)
        loss_gain = entropy_gain + strength * cost_gain
        previous = trajectory[-1]
        for key, gain in (("entropy_bits", entropy_gain), ("slot_cost_per_event", cost_gain), ("loss", loss_gain)):
            np.testing.assert_allclose(checked[key], previous[key] - gain, rtol=1e-12, atol=AUDIT_ATOL,
                                       err_msg=f"Round {epoch} {key} differs from the full objective")
        swaps = len(accepted_entropy)
        trajectory.append({"epoch": epoch, "swaps": swaps, "same_bucket_swaps": same_bucket,
                           "cross_bucket_swaps": swaps - same_bucket, "gain_bits": loss_gain, **checked})
    return slots, trajectory
