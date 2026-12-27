"""A training-only item transition prior smoothed along a structural entropy tree."""

import numpy as np
import scipy.sparse as sp


MAX_HISTORY = 20


def _transition_graph(histories, n_items, max_lag, decay, reverse_weight):
    """Count nearby interactions with geometric decay, retaining asymmetric evidence."""
    sources, targets, weights = [], [], []
    for lag in range(1, max_lag + 1):
        eligible = [row for row in histories if len(row) > lag]
        if not eligible:
            break
        left = np.concatenate([row[:-lag] for row in eligible])
        sources.append(left)
        targets.append(np.concatenate([row[lag:] for row in eligible]))
        weights.append(np.full(len(left), decay ** (lag - 1), dtype=np.float32))
    shape = (n_items, n_items)
    if not sources:
        return sp.csr_matrix(shape, dtype=np.float32)
    counts = sp.csr_matrix((np.concatenate(weights), (np.concatenate(sources), np.concatenate(targets))),
                           shape=shape)
    result = counts + reverse_weight * counts.T
    result.setdiag(0)
    result.eliminate_zeros()
    return result


class TreePrior:
    def __init__(self, catalog_mass, recency, groups, backoff, direct):
        self.catalog_mass = catalog_mass
        self.groups = groups
        self.backoff = backoff
        self.direct = direct
        self.weights = recency ** np.arange(MAX_HISTORY, dtype=np.float32)

    def score(self, histories: list[np.ndarray]) -> np.ndarray:
        """Return full-catalog probabilities for chronological histories."""
        n_items = len(self.catalog_mass)
        if not len(histories):
            return np.empty((0, n_items), dtype=np.float32)
        recent = [np.asarray(row, dtype=np.int32)[-MAX_HISTORY:][::-1] for row in histories]
        lengths = np.array([len(row) for row in recent])
        source = np.concatenate(recent)
        if (source < 0).any() or (source >= n_items).any():
            raise ValueError("History includes an item outside the catalog")
        weight = np.concatenate([self.weights[:length] for length in lengths])
        # Use reverse chronological recency, with the same last-20 window as T5.
        profiles = sp.csr_matrix((weight, source, np.r_[0, lengths.cumsum()]), shape=(len(recent), n_items))
        item_scores = (profiles @ self.direct).toarray()
        prefix_scores = profiles @ self.backoff
        item_scores += prefix_scores[:, self.groups] * self.catalog_mass
        item_scores[lengths == 0] = self.catalog_mass
        return item_scores / item_scores.sum(axis=1, keepdims=True)


def build_prior(
    train: list[np.ndarray], codes: np.ndarray, *, depth: int = 4,
    smoothing: float = 50.0, recency: float = 0.35,
    max_lag: int = 16, decay: float = 0.5, reverse_weight: float = 0.35,
) -> TreePrior:
    """Fit a positive prior from training histories. Depth zero gives flat shrinkage."""
    n_items = len(codes)
    if not n_items or codes.shape != (n_items, 5) or not 0 <= depth <= 4:
        raise ValueError("Use a five-digit catalog SID table and a prefix depth in [0, 4]")
    if not (smoothing > 0 and np.isfinite(smoothing) and max_lag >= 1
            and 0 < decay <= 1 and 0 < recency <= 1 and 0 <= reverse_weight <= 1):
        raise ValueError("Invalid transition or smoothing weights")
    rows = [np.asarray(row, dtype=np.int32) for row in train]
    observed = np.concatenate(rows) if rows else np.empty(0, dtype=np.int32)
    if (observed < 0).any() or (observed >= n_items).any():
        raise ValueError("Training history includes an item outside the catalog")
    catalog_mass = np.bincount(observed, minlength=n_items).astype(np.float32) + 0.5
    catalog_mass /= catalog_mass.sum()
    counts = _transition_graph(rows, n_items, max_lag, decay, reverse_weight)
    denominator = np.asarray(counts.sum(axis=1)).ravel() + smoothing
    mix = smoothing / denominator
    groups = np.zeros(n_items, dtype=np.int32)
    # Store q(group | source) / p(group). A parent's ratio applies to every
    # child when its posterior mass is distributed by the catalog frequencies.
    ratio = np.ones((n_items, 1), dtype=np.float32)
    for level in range(depth):
        paths, groups = np.unique(np.column_stack((groups, codes[:, level])), axis=0, return_inverse=True)
        width = len(paths)
        partition = sp.csr_matrix((np.ones(n_items, dtype=np.float32), (np.arange(n_items), groups)),
                                  shape=(n_items, width))
        observed_groups = (counts @ partition).toarray()
        group_mass = np.bincount(groups, weights=catalog_mass, minlength=width).astype(np.float32)
        observed_groups /= group_mass
        observed_groups /= denominator[:, None]
        observed_groups += mix[:, None] * ratio[:, paths[:, 0]]
        ratio = observed_groups
    direct = counts.multiply(1.0 / denominator[:, None]).tocsr()
    return TreePrior(catalog_mass, recency, groups, mix[:, None] * ratio, direct)
