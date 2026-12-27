"""Measure how much hard SID prefixes help predict unseen item transitions."""

import numpy as np
from scipy import sparse


def _validate(codes, counts, previous, target, alpha):
    codes = np.asarray(codes)
    size = len(codes) if codes.ndim else 0
    if not size or codes.shape != (size, 4) or not np.issubdtype(codes.dtype, np.integer):
        raise ValueError("Expected four integer prefix tokens for every catalog item")
    if not sparse.issparse(counts) or counts.shape != (size, size) or counts.dtype.kind == "c":
        raise ValueError("Expected a real sparse catalog-by-catalog transition table")
    counts = sparse.csr_matrix(counts, dtype=np.float64)
    if not np.isfinite(counts.data).all() or (counts.data < 0).any():
        raise ValueError("Transition counts must be finite and nonnegative")
    if not np.isfinite(alpha) or alpha <= 0:
        raise ValueError("Smoothing alpha must be finite and positive")

    previous, target = np.asarray(previous), np.asarray(target)
    if previous.ndim != 1 or target.shape != previous.shape:
        raise ValueError("Expected aligned one-dimensional query item indices")
    for indices in (previous, target):
        if indices.size and (not np.issubdtype(indices.dtype, np.integer)
                             or (indices < 0).any() or (indices >= size).any()):
            raise ValueError("Query contains an invalid catalog index")
    return codes, counts, previous.astype(np.intp, copy=False), target.astype(np.intp, copy=False)


def _prefix_tables(codes, counts):
    size = len(codes)
    item_mass = np.asarray(counts.sum(axis=0)).ravel() + 0.5
    item_mass /= item_mass.sum()
    previous_groups = np.zeros(size, dtype=np.intp)
    levels = []
    for depth in range(1, 5):
        _, first, groups = np.unique(codes[:, :depth], axis=0, return_index=True, return_inverse=True)
        groups = groups.reshape(-1)
        group_mass = np.bincount(groups, weights=item_mass)
        membership = sparse.csr_matrix((np.ones(size), (np.arange(size), groups)),
                                       shape=(size, len(group_mass)))
        levels.append((groups, previous_groups[first], np.log(group_mass), counts @ membership))
        previous_groups = groups
    return np.log(item_mass), levels


def _log_weights(counts, previous, alpha):
    context_count = np.asarray(counts.sum(axis=1)).ravel()[previous]
    with np.errstate(divide="ignore"):
        log_denom = np.logaddexp(np.log(context_count), np.log(alpha))
    return log_denom, np.log(alpha) - log_denom


def _log_evidence(observed, log_mass, log_denom):
    with np.errstate(divide="ignore"):
        return np.log(observed) - log_mass - log_denom


def evaluate(codes, counts, previous, target, alpha=30.0):
    """Score held-out (previous item, target item) pairs with training counts.

    The item marginal is the training target frequency with an add-half prior.
    Item probabilities back off along the full four-level tree. The separate
    prefix diagnostic smooths each level directly to its marginal.

    Item NLL and gain are in bits per query. Prefix gain and support have one
    column per prefix length, coarse to fine. Support means a positive training
    count from the previous item to any target beginning with that prefix.
    """
    codes, counts, previous, target = _validate(codes, counts, previous, target, alpha)
    if not target.size:
        return {"item_nll_bits": np.empty(0), "item_gain_bits": np.empty(0),
                "prefix_gain_bits": np.empty((0, 4)), "prefix_supported": np.empty((0, 4), dtype=bool)}
    log_item_mass, levels = _prefix_tables(codes, counts)
    log_denom, log_shrinkage = _log_weights(counts, previous, alpha)
    # Ratios q_i(C) / p(C) telescope in the backoff term: the child's p(C)
    # cancels, so only the queried path and its ancestor ratios are needed.
    log_ratio = np.zeros(len(target))
    prefix_gain = np.empty((len(target), 4))
    prefix_supported = np.empty((len(target), 4), dtype=bool)
    for depth, (groups, _, log_mass, table) in enumerate(levels):
        group = groups[target]
        observed = np.asarray(table[previous, group]).ravel()
        evidence = _log_evidence(observed, log_mass[group], log_denom)
        prefix_gain[:, depth] = np.logaddexp(evidence, log_shrinkage) / np.log(2)
        prefix_supported[:, depth] = observed > 0
        log_ratio = np.logaddexp(evidence, log_shrinkage + log_ratio)

    observed = np.asarray(counts[previous, target]).ravel()
    evidence = _log_evidence(observed, log_item_mass[target], log_denom)
    log_ratio = np.logaddexp(evidence, log_shrinkage + log_ratio)
    return {"item_nll_bits": -(log_item_mass[target] + log_ratio) / np.log(2),
            "item_gain_bits": log_ratio / np.log(2),
            "prefix_gain_bits": prefix_gain, "prefix_supported": prefix_supported}


def ranking(codes, counts, previous, target, alpha=30.0, batch_size=128):
    """Rank each target among all catalog items using the same backoff as evaluate.

    Ties favor the smaller zero-based item index. All items remain eligible,
    including the previous item, so a repeated target is scored normally.
    """
    codes, counts, previous, target = _validate(codes, counts, previous, target, alpha)
    if not isinstance(batch_size, (int, np.integer)) or batch_size <= 0:
        raise ValueError("Batch size must be a positive integer")
    rank = np.empty(len(target), dtype=np.int64)
    if target.size:
        log_item_mass, levels = _prefix_tables(codes, counts)
        log_denom, log_shrinkage = _log_weights(counts, previous, alpha)
        item_ids = np.arange(len(codes))
        leaf_groups = levels[-1][0]
        for start in range(0, len(target), batch_size):
            batch = slice(start, start + batch_size)
            source, gold = previous[batch], target[batch]
            denom = log_denom[batch, None]
            shrinkage = log_shrinkage[batch, None]
            log_ratio = np.zeros((len(source), 1))
            for _, parents, log_mass, table in levels:
                evidence = _log_evidence(table[source].toarray(), log_mass, denom)
                log_ratio = np.logaddexp(evidence, shrinkage + log_ratio[:, parents])
            evidence = _log_evidence(counts[source].toarray(), log_item_mass, denom)
            scores = log_item_mass + np.logaddexp(evidence, shrinkage + log_ratio[:, leaf_groups])
            truth = scores[np.arange(len(gold)), gold, None]
            outranks = (scores > truth) | ((scores == truth) & (item_ids < gold[:, None]))
            rank[batch] = 1 + outranks.sum(axis=1)
    hit10 = rank <= 10
    return {"rank": rank, "hit10": hit10, "ndcg10": np.where(hit10, 1 / np.log2(rank + 1), 0.0)}
