"""Coordinate descent on a nested SID tree with fixed branching factors."""

from typing import NamedTuple

import numpy as np
from numba import njit
from scipy import sparse


class Layer(NamedTuple):
    # Each row is a direct child (subtree or item). Edges between children
    # from different parents cannot become internal during this update.
    edge_ptr: np.ndarray
    neighbor: np.ndarray
    weight: np.ndarray
    volume: np.ndarray
    parent_volume: np.ndarray
    event_ptr: np.ndarray
    previous: np.ndarray
    count: np.ndarray
    mass: np.ndarray
    parent_mass: np.ndarray
    graph_total: float
    event_total: float


def layer_data(codes, depth, graph, folds):
    """Aggregate the original graph and both directed folds at a given depth."""
    size = len(codes)
    if depth not in range(4):
        raise ValueError("Expected a zero-based prefix depth in [0, 3]")
    if len(folds) != 2:
        raise ValueError("Expected two disjoint user folds")
    for table in (graph, *folds):
        if (not sparse.issparse(table) or table.shape != (size, size) or table.dtype.kind == "c"
                or not np.isfinite(table.data).all() or (table.data < 0).any()):
            raise ValueError("Expected finite nonnegative square graph and fold tables")
    children = codes[:, depth + 1] if depth < 3 else np.arange(size)
    _, first, index = np.unique(children, return_index=True, return_inverse=True)
    labels = codes[first, depth].copy()
    parents = codes[first, depth - 1] if depth else np.zeros(len(first), dtype=np.int64)
    if not np.array_equal(labels[index], codes[:, depth]):
        raise ValueError("A child must belong to one cluster")
    if depth and not np.array_equal(parents[index], codes[:, depth - 1]):
        raise ValueError("A child must have one grandparent")
    _, representatives = np.unique(labels, return_index=True)
    if len(np.unique(np.column_stack((labels, parents)), axis=0)) != len(representatives):
        raise ValueError("Each cluster must have one parent")
    membership = sparse.csr_matrix((np.ones(size), (index, np.arange(size))), shape=(len(first), size))
    pooled = (membership @ graph @ membership.T).tocoo()
    volume = np.bincount(pooled.row, weights=pooled.data, minlength=len(first))
    total = float(volume.sum())
    if total <= 0:
        raise ValueError("Structural entropy requires nonzero graph volume")
    parent_volume = np.bincount(parents, weights=volume)
    valid = (pooled.row != pooled.col) & (parents[pooled.row] == parents[pooled.col])
    edges = sparse.csr_matrix((pooled.data[valid], (pooled.row[valid], pooled.col[valid])), shape=pooled.shape)

    # Rows of the two sparse tables must use exactly the same event order.
    tables = [(membership @ fold.T).tocsr() for fold in folds]
    union = (tables[0] + tables[1]).tocsr()
    union.eliminate_zeros()
    if not union.nnz:
        raise ValueError("Expected at least one transition across the two user folds")
    rows = np.repeat(np.arange(len(first)), np.diff(union.indptr))
    counts = np.column_stack([np.asarray(table[rows, union.indices]).ravel() for table in tables])
    prior = 0.5 * np.bincount(index)
    mass = np.stack([prior + np.asarray(table.sum(axis=1)).ravel() for table in tables], axis=1)
    parent_mass = np.stack([np.bincount(parents, weights=col) for col in mass.T], axis=1)
    layer = Layer(edges.indptr, edges.indices, edges.data, volume, parent_volume,
                  union.indptr, union.indices, counts, mass, parent_mass, total, float(union.sum()))
    return index, labels, parents, layer


@njit
def _child_gain(count, mass, alpha, child_mass):
    ratio = (count * mass / child_mass) / alpha
    if np.isfinite(ratio):
        return np.log2(1 + ratio)
    return np.log2(count) + np.log2(mass) - np.log2(alpha) - np.log2(child_mass)


@njit
def group_gain(layer, children, parent, alpha, strength, selected, context):
    """Reduction in SE + weighted NLL from inserting a cluster below parent.

    Terms invariant under sibling exchanges are omitted. The work arrays are
    zero on entry and on return. The two count columns exchange fit/score roles.
    """
    volume = 0.0
    mass0 = 0.0
    mass1 = 0.0
    for child in children:
        selected[child] = True
        volume += layer.volume[child]
        mass0 += layer.mass[child, 0]
        mass1 += layer.mass[child, 1]
        if strength > 0:
            for pos in range(layer.event_ptr[child], layer.event_ptr[child + 1]):
                x = layer.previous[pos]
                context[x, 0] += layer.count[pos, 0]
                context[x, 1] += layer.count[pos, 1]

    internal = 0.0
    log_gain = 0.0
    for child in children:
        for pos in range(layer.edge_ptr[child], layer.edge_ptr[child + 1]):
            if selected[layer.neighbor[pos]]:
                internal += layer.weight[pos]
        if strength == 0:
            continue
        for pos in range(layer.event_ptr[child], layer.event_ptr[child + 1]):
            x = layer.previous[pos]
            n0, n1 = context[x, 0], context[x, 1]
            # The parent -> cluster term occurs once per context. Clearing
            # the accumulator prevents a second visit from counting it twice.
            if n0 > 0 and n1 > 0:
                log_gain += n1 * np.log2((alpha + n0 * layer.parent_mass[parent, 0] / mass0) / (alpha + n0))
                log_gain += n0 * np.log2((alpha + n1 * layer.parent_mass[parent, 1] / mass1) / (alpha + n1))
            context[x, 0] = 0.0
            context[x, 1] = 0.0
            a0, a1 = layer.count[pos, 0], layer.count[pos, 1]
            if a0 > 0 and a1 > 0:
                log_gain += a1 * _child_gain(a0, mass0, alpha, layer.mass[child, 0])
                log_gain += a0 * _child_gain(a1, mass1, alpha, layer.mass[child, 1])

    for child in children:
        selected[child] = False
    compression = 0.0
    if internal > 0:
        compression = internal * np.log2(layer.parent_volume[parent] / volume) / layer.graph_total
    return compression + strength * log_gain / layer.event_total


@njit
def _exchange(layer, labels, parents, order, group_ptr, candidates, alpha, strength, size):
    selected = np.zeros(len(labels), dtype=np.bool_)
    context = np.zeros((size, 2))
    position = np.empty_like(order)
    position[order] = np.arange(len(order))
    gains = np.zeros(len(group_ptr) - 1)
    for group in range(len(gains)):
        children = order[group_ptr[group]:group_ptr[group + 1]]
        if len(children):
            gains[group] = group_gain(layer, children, parents[children[0]], alpha, strength, selected, context)
    improvement = 0.0
    swaps = 0
    for i, j in candidates:
        left, right = labels[i], labels[j]
        if left == right:
            continue
        a, b = position[i], position[j]
        order[a], order[b] = j, i
        left_members = order[group_ptr[left]:group_ptr[left + 1]]
        right_members = order[group_ptr[right]:group_ptr[right + 1]]
        left_gain = group_gain(layer, left_members, parents[i], alpha, strength, selected, context)
        right_gain = group_gain(layer, right_members, parents[j], alpha, strength, selected, context)
        delta = (left_gain + right_gain) - (gains[left] + gains[right])
        if delta > 1e-12:
            labels[i], labels[j] = right, left
            position[i], position[j] = b, a
            gains[left], gains[right] = left_gain, right_gain
            improvement += delta
            swaps += 1
        else:
            order[a], order[b] = i, j
    return swaps, improvement


def refine_layer(codes, depth, graph, folds, alpha, strength, rng, trials=8):
    """Exchange two direct children of sibling clusters, preserving the tree."""
    if not np.isfinite(alpha) or alpha <= 0 or not np.isfinite(strength) or strength < 0:
        raise ValueError("Expected alpha > 0 and a nonnegative finite loss weight")
    index, labels, parents, layer = layer_data(codes, depth, graph, folds)
    order = np.argsort(labels, kind="stable")
    group_ptr = np.r_[0, np.cumsum(np.bincount(labels))]
    # Sample before scoring. This keeps the proposal rule independent of the
    # objective. Isolated items retain their text-based finest bucket.
    active = np.flatnonzero(layer.volume > 0)
    by_parent = active[np.argsort(parents[active], kind="stable")]
    lengths = np.bincount(parents[active])
    ends = np.cumsum(lengths)
    starts = ends - lengths
    source = np.repeat(active, trials)
    group = parents[source]
    partner = by_parent[rng.integers(starts[group], ends[group])]
    candidates = np.column_stack((source, partner))
    rng.shuffle(candidates)
    swaps, gain = _exchange(layer, labels, parents, order, group_ptr, candidates, alpha, strength, len(codes))
    codes[:, depth] = labels[index]
    return swaps, gain
