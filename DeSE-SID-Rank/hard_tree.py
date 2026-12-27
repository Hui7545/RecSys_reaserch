"""Optimize multilevel structural entropy directly over hard, capacity-limited SID trees."""

from __future__ import annotations

import heapq
import math

import numpy as np
import scipy.sparse as sp


WIDTHS = (6, 36, 216, 1224)
LEAF_LIMIT = 53


def _group_edges(graph, labels, n_groups):
    n_nodes = graph.shape[0]
    indicator = sp.csr_matrix((np.ones(n_nodes), (np.arange(n_nodes), labels)),
                              shape=(n_nodes, n_groups))
    grouped = (indicator.T @ graph @ indicator).tocsr()
    grouped.setdiag(0)
    grouped.eliminate_zeros()
    return grouped


def _unit(features):
    norm = np.linalg.norm(features, axis=1, keepdims=True)
    return features / np.maximum(norm, 1e-12)


def _compression(inner, volume, total):
    """Unnormalized bit reduction of a group of existing root children."""
    return inner * math.log2(total / volume) if inner > 0 and volume > 0 else 0.0


def _grow_groups(graph, volumes, sizes, features, target, capacity):
    """Insert one depth. Count only edges between children newly placed together."""
    n_nodes = len(sizes)
    total = volumes.sum()
    if n_nodes <= target:
        return np.arange(n_nodes)
    parents = np.arange(n_nodes)
    members = sizes.copy()
    degree = volumes.copy()
    summary = features.copy()
    internal = np.zeros(n_nodes)
    generation = np.zeros(n_nodes, dtype=np.int64)
    links = []
    for start, end in zip(graph.indptr[:-1], graph.indptr[1:]):
        links.append(dict(zip(graph.indices[start:end].tolist(), graph.data[start:end].tolist())))
    queue = []

    def entry(i, j, weight):
        combined = _compression(internal[i] + internal[j] + 2 * weight, degree[i] + degree[j], total)
        separate = _compression(internal[i], degree[i], total) + _compression(internal[j], degree[j], total)
        return (separate - combined, i, j, generation[i], generation[j])

    for i, neighbors in enumerate(links):
        for j, cross_weight in neighbors.items():
            if j > i and members[i] + members[j] <= capacity:
                queue.append(entry(i, j, cross_weight))
    heapq.heapify(queue)

    for _ in range(n_nodes - target):
        while queue:
            _, i, j, gi, gj = heapq.heappop(queue)
            if generation[i] == gi and generation[j] == gj:
                break
        else:
            # Disconnected components have no entropy-reducing link. Merge the
            # smallest component with a text-near component that still fits.
            active = np.flatnonzero(members)
            i = active[members[active].argmin()]
            feasible = active[(active != i) & (members[active] + members[i] <= capacity)]
            if not len(feasible):
                raise ValueError("The requested group count is infeasible under the capacity")
            j = int(feasible[(_unit(summary[feasible]) @ _unit(summary[i:i + 1]).T).argmax()])
        direct = links[i].pop(j, 0.0)
        links[j].pop(i, None)
        parents[j] = i
        generation[i] += 1
        generation[j] += 1
        members[i] += members[j]
        members[j] = 0
        internal[i] += internal[j] + 2 * direct
        degree[i] += degree[j]
        summary[i] += summary[j]
        for k, weight in links[j].items():
            links[k].pop(j)
            links[i][k] = links[i].get(k, 0.0) + weight
            links[k][i] = links[i][k]
        links[j].clear()
        for k, weight in links[i].items():
            if members[i] + members[k] <= capacity:
                heapq.heappush(queue, entry(i, k, weight))
    for item in range(n_nodes):
        root = item
        while root != parents[root]:
            root = parents[root]
        parents[item] = root
    _, labels = np.unique(parents, return_inverse=True)
    return labels


def _refine_groups(graph, labels, volumes, sizes, capacity, rng):
    """Move existing children while maintaining capacity and nonempty groups."""
    total = volumes.sum()
    n_groups = int(labels.max()) + 1
    degree = np.bincount(labels, weights=volumes)
    members = np.bincount(labels, weights=sizes).astype(int)
    children = np.bincount(labels)
    edges = graph.tocoo()
    within = labels[edges.row] == labels[edges.col]
    internal = np.bincount(labels[edges.row[within]], weights=edges.data[within], minlength=n_groups)
    for _ in range(4):
        moved = False
        for i in rng.permutation(len(labels)):
            source = labels[i]
            if children[source] <= 1:
                continue
            start, end = graph.indptr[i:i + 2]
            neighbors = labels[graph.indices[start:end]]
            joined = np.bincount(neighbors, weights=graph.data[start:end], minlength=n_groups)
            detached = _compression(internal[source] - 2 * joined[source], degree[source] - volumes[i], total)
            removed = detached - _compression(internal[source], degree[source], total)
            available = np.flatnonzero((joined > 0) & (members + sizes[i] <= capacity))
            target, best_gain = source, 1e-9
            for j in available:
                if j == source:
                    continue
                attached = _compression(internal[j] + 2 * joined[j], degree[j] + volumes[i], total)
                gain = removed + attached - _compression(internal[j], degree[j], total)
                if gain > best_gain:
                    target, best_gain = j, gain
            if target != source:
                moved = True
                labels[i] = target
                degree[source] -= volumes[i]
                degree[target] += volumes[i]
                members[source] -= sizes[i]
                members[target] += sizes[i]
                children[source] -= 1
                children[target] += 1
                internal[source] -= 2 * joined[source]
                internal[target] += 2 * joined[target]
        if not moved:
            break
    return labels


def build_tree(graph: sp.csr_matrix, features: np.ndarray, seed: int = 42) -> list[np.ndarray]:
    """Fit four nested, globally numbered hard prefixes, from coarse to fine."""
    features = np.asarray(features)
    if features.ndim != 2 or not all(features.shape) or graph.shape != (len(features), len(features)):
        raise ValueError("Expected one text row per catalog item and a matching square graph")
    if np.iscomplexobj(features) or not np.isfinite(features).all():
        raise ValueError("Expected finite, real text features")
    n_items = len(features)
    if n_items > WIDTHS[-1] * LEAF_LIMIT:
        raise ValueError("The catalog exceeds the SID leaf capacity")
    if not sp.issparse(graph) or np.iscomplexobj(graph) or not np.isfinite(graph.data).all() or (graph.data < 0).any():
        raise ValueError("Expected finite, nonnegative sparse edge weights")
    graph = graph.astype(np.float64).tocsr()
    graph.sum_duplicates()
    graph.eliminate_zeros()
    graph.sort_indices()
    if graph.diagonal().any() or (graph != graph.T).nnz:
        raise ValueError("Expected a symmetric graph without self-loops")
    features = _unit(features.astype(np.float32) - features.mean(axis=0, dtype=np.float32))
    degree = np.asarray(graph.sum(axis=1)).ravel()
    warm = degree > 0
    if not warm.any():
        warm.fill(True)
    volumes = degree[warm].copy()
    sizes = np.ones(warm.sum(), dtype=np.int64)
    centroids = features[warm].copy()
    graph = graph[warm][:, warm]
    item_to_group = np.arange(warm.sum())
    fine_to_coarse = []
    rng = np.random.default_rng(seed)
    for depth, width in enumerate(reversed(WIDTHS)):
        target = min(width, len(sizes))
        capacity = 2 * math.ceil(sizes.sum() / target)
        if depth == 0:
            capacity = min(capacity, LEAF_LIMIT)
        else:
            capacity = max(capacity, int(sizes.max()))
        labels = _grow_groups(graph, volumes, sizes, centroids, target, capacity)
        labels = _refine_groups(graph, labels, volumes, sizes, capacity, rng)
        item_to_group = labels[item_to_group]
        fine_to_coarse.append(item_to_group)
        graph = _group_edges(graph, labels, target)
        volumes = np.bincount(labels, weights=volumes)
        sizes = np.bincount(labels, weights=sizes).astype(np.int64)
        pooled = np.zeros((target, centroids.shape[1]), dtype=centroids.dtype)
        np.add.at(pooled, labels, centroids)
        centroids = pooled

    levels = [np.empty(n_items, dtype=np.int64) for _ in WIDTHS]
    for dst, src in zip(levels, reversed(fine_to_coarse)):
        dst[warm] = src
    leaf = levels[-1]
    warm_items = np.flatnonzero(warm)
    representatives = np.empty(int(leaf[warm].max()) + 1, dtype=np.int64)
    representatives[leaf[warm]] = warm_items
    centers = np.zeros((len(representatives), features.shape[1]), dtype=features.dtype)
    np.add.at(centers, leaf[warm], features[warm])
    scores = features[~warm] @ _unit(centers).T
    occupied = np.bincount(leaf[warm])
    for item, score in zip(np.flatnonzero(~warm), scores):
        score[occupied == LEAF_LIMIT] = -np.inf
        target = score.argmax()
        if occupied[target] == LEAF_LIMIT:
            raise ValueError("No free position remains for a cold item")
        for labels in levels:
            labels[item] = labels[representatives[target]]
        occupied[target] += 1
    return levels
