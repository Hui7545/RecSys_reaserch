"""Full-catalog ranking for the conditional SID path objective."""

import numpy as np

from probe import _prefix_tables, _validate


def _log_scores(levels, counts_per_source, source, log_alpha):
    """Accumulate the log ratio to the catalog mass along each eligible path."""
    parent_mass = np.zeros(1)
    ratio = np.zeros((len(source), 1))
    with np.errstate(divide="ignore"):
        parent_penalty = np.logaddexp(0.0, np.log(counts_per_source[source, None]) - log_alpha)
        for parents, mass, table in levels:
            # The catalog mass ratio telescopes. For unobserved children the
            # numerator correction is zero, including every child of a cold row.
            ratio = ratio[:, parents] - parent_penalty[:, parents]
            observed = table[source].tocoo()
            location = observed.row, observed.col
            log_count = np.log(observed.data) - log_alpha
            adjustment = log_count + parent_mass[parents[observed.col]] - mass[observed.col]
            ratio[location] += np.logaddexp(0.0, adjustment)
            parent_penalty = np.zeros_like(ratio)
            parent_penalty[location] = np.logaddexp(0.0, log_count)
            parent_mass = mass
    return ratio + parent_mass


def rank(codes, counts, previous, target, alpha, *, flat=False, batch_size=128):
    """Return each target's one-based rank among all catalog items, keeping history.

    Each conditional uses the training count of the parent as its denominator
    and the catalog prior mass ratio as its pseudocount, as in objective.path_bits.
    Flat ranking applies a single root-to-item conditional. Exact score ties
    follow the zero-based item order.
    """
    codes, counts, previous, target = _validate(codes, counts, previous, target, alpha)
    if not isinstance(batch_size, (int, np.integer)) or batch_size <= 0:
        raise ValueError("Batch size must be a positive integer")
    result = np.empty(len(target), dtype=np.int64)
    if not target.size:
        return result

    if not counts.has_canonical_format:
        counts = counts.copy()
        counts.sum_duplicates()
    log_item_mass, prefixes = _prefix_tables(codes, counts)
    levels = [] if flat else [(parents, mass, table) for _, parents, mass, table in prefixes]
    leaf_parents = np.zeros(len(codes), dtype=np.intp) if flat else prefixes[-1][0]
    levels.append((leaf_parents, log_item_mass, counts))
    counts_per_source = np.asarray(counts.sum(axis=1)).ravel()
    log_alpha = np.log(alpha)

    query_order = np.argsort(previous, kind="stable")
    sources, starts = np.unique(previous[query_order], return_index=True)
    stops = np.r_[starts, len(query_order)]
    positions = np.arange(1, len(codes) + 1, dtype=np.int64)
    for start in range(0, len(sources), batch_size):
        stop = min(start + batch_size, len(sources))
        source = sources[start:stop]
        scores = _log_scores(levels, counts_per_source, source, log_alpha)
        order = np.argsort(-scores, axis=1, kind="stable")
        ranks = np.empty(order.shape, dtype=np.int64)
        np.put_along_axis(ranks, order, np.broadcast_to(positions, ranks.shape), axis=1)
        query = query_order[stops[start]:stops[stop]]
        result[query] = ranks[np.searchsorted(source, previous[query]), target[query]]
    return result
