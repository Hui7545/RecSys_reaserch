"""Hard structural entropy and out-of-fold transition code length in bits."""

import numpy as np
from scipy import sparse

from probe import _prefix_tables, _validate


def behavior_graph(counts):
    """Form the undirected co-occurrence graph from directed transition counts."""
    if (not sparse.issparse(counts) or counts.ndim != 2 or counts.shape[0] != counts.shape[1]
            or counts.dtype.kind == "c"):
        raise ValueError("Expected a real sparse square transition table")
    counts = sparse.csr_matrix(counts, dtype=np.float64)
    if not np.isfinite(counts.data).all() or (counts.data < 0).any():
        raise ValueError("Transition counts must be finite and nonnegative")
    graph = (counts + counts.T).tocsr()
    graph.setdiag(0)
    graph.eliminate_zeros()
    return graph


def entropy(codes, graph):
    """Evaluate Eq. (1) for an undirected graph on four SID levels and item leaves."""
    codes, graph, _, _ = _validate(codes, graph, [], [], 1.0)
    degrees = np.asarray(graph.sum(axis=1)).ravel()
    total = degrees.sum()
    if total == 0:
        return 0.0

    edges = graph.tocoo(copy=False)
    item_ids = np.arange(len(codes))
    parent = np.zeros(len(codes), dtype=np.intp)
    parent_volume = np.array([total])
    bits = 0.0
    for depth in range(1, 6):
        if depth <= 4:
            _, first, group = np.unique(codes[:, :depth], axis=0, return_index=True, return_inverse=True)
            group = group.reshape(-1)
        else:
            first = group = item_ids
        volume = np.bincount(group, weights=degrees)
        external = group[edges.row] != group[edges.col]
        cut = np.bincount(group[edges.row[external]], weights=edges.data[external], minlength=len(volume))
        active = cut > 0
        enclosing_volume = parent_volume[parent[first[active]]]
        bits += (cut[active] / total) @ np.log2(enclosing_volume / volume[active])
        parent, parent_volume = group, volume
    return float(bits)


def path_bits(codes, counts, previous, target, alpha):
    """Return five child-given-parent costs and the flat item cost for each transition."""
    codes, counts, previous, target = _validate(codes, counts, previous, target, alpha)
    steps = np.empty((len(target), 5))
    if not target.size:
        return steps, np.empty(0)

    log_item_mass, levels = _prefix_tables(codes, counts)
    leaves = (np.arange(len(codes)), None, log_item_mass, counts)
    log_alpha = np.log(alpha)
    log_two = np.log(2.0)
    with np.errstate(divide="ignore"):
        parent_count = np.log(np.asarray(counts.sum(axis=1)).ravel()[previous])
        parent_mass = 0.0
        root_denom = np.logaddexp(parent_count, log_alpha)
        for depth, (groups, _, log_mass, table) in enumerate((*levels, leaves)):
            group = groups[target]
            child_count = np.log(np.asarray(table[previous, group]).ravel())
            child_mass = log_mass[group]
            log_numerator = np.logaddexp(child_count, log_alpha + child_mass - parent_mass)
            log_denom = np.logaddexp(parent_count, log_alpha)
            steps[:, depth] = (log_denom - log_numerator) / log_two
            parent_count, parent_mass = child_count, child_mass

        flat_numerator = np.logaddexp(parent_count, log_alpha + parent_mass)
    return steps, (root_denom - flat_numerator) / log_two


def cross_fit(codes, folds, alpha):
    """Fit on each of two user folds and average prediction bits over all held-out events."""
    first, second = folds
    if not sparse.issparse(first) or not sparse.issparse(second):
        raise ValueError("Expected two sparse user-fold transition tables")

    tree_bits = flat_bits = events = 0.0
    for fit, held_out in ((first, second), (second, first)):
        held_out = held_out.tocoo(copy=False)
        steps, flat = path_bits(codes, fit, held_out.row, held_out.col, alpha)
        tree_bits += steps.sum(axis=1) @ held_out.data
        flat_bits += flat @ held_out.data
        events += held_out.data.sum(dtype=np.float64)
    if events == 0:
        raise ValueError("Expected at least one transition across the two user folds")
    return float(tree_bits / events), float(flat_bits / events)
