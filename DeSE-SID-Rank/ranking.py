"""Train-only graph retrieval and candidate features for the Beauty entropy tree."""

import numpy as np
import scipy.sparse as sp

from prior import MAX_HISTORY, _transition_graph, build_prior


def profile(histories, size, decay=1.0):
    lengths = np.array([len(s) for s in histories])
    weights = np.concatenate([decay ** np.arange(n - 1, -1, -1, dtype=np.float32) for n in lengths])
    return sp.csr_matrix((weights, np.concatenate(histories), np.r_[0, lengths.cumsum()]),
                         shape=(len(lengths), size))


def normalized(matrix, frequency, shrinkage, row_power, item_power):
    matrix = matrix.tocsr().astype(np.float32)
    matrix.setdiag(0)
    matrix.eliminate_zeros()
    degree = np.asarray(matrix.sum(axis=1)).ravel()
    matrix.data *= np.repeat((degree + shrinkage) ** -row_power, np.diff(matrix.indptr))
    matrix.data *= (frequency[matrix.indices] + 2) ** -item_power
    return matrix


def interaction_graphs(train, days, size):
    """Long histories contribute less to baskets. Each row is a source item."""
    ui = profile(train, size)
    frequency = np.asarray(ui.sum(axis=0)).ravel()
    lengths = np.diff(ui.indptr)
    user_weight = (lengths.astype(np.float32) + 2) ** -0.5
    together = ui.T @ ui.multiply(user_weight[:, None])
    times = np.concatenate(days)
    users = np.repeat(np.arange(len(train)), lengths)
    new_day = (times[1:] != times[:-1]) | (users[1:] != users[:-1])
    session = np.r_[0, new_day.cumsum()]
    baskets = sp.csr_matrix((np.ones(len(times), np.float32), (session, np.concatenate(train))),
                            shape=(int(session[-1]) + 1, size))
    scale = (np.diff(baskets.indptr).astype(np.float32) + 1) ** -0.5
    same_day = baskets.T @ baskets.multiply(scale[:, None])

    # Swing-style confidence from pairs of users with at least two common purchases.
    overlap = sp.triu(ui @ ui.T, k=1, format="coo")
    keep = overlap.data >= 2
    left, right = overlap.row[keep], overlap.col[keep]
    shared = ui[left].multiply(ui[right])
    scale = (lengths.astype(np.float32) + 5) ** -0.3
    weight = 2 * scale[left] * scale[right] / (1 + overlap.data[keep])
    swing = shared.T @ shared.multiply(weight[:, None])
    position = _transition_graph(train, size, 16, 0.5, 0.35)
    forward = _transition_graph(train, size, 12, 0.72, 0.0)
    jumps = _transition_graph(train, size, 1, 1.0, 0.0)
    # Fold-local counts allow the ranker to learn directional reliability separately.
    edges = {
        "next": normalized(jumps, frequency, 15, 1, 0),
        "reverse": normalized(jumps.T, frequency, 15, 1, 0),
        "position": normalized(position, frequency, 35, 1, 0),
        "forward": normalized(forward, frequency, 10, 0.75, 0.15),
        "basket": normalized(same_day, frequency, 3, 0.4, 0.2),
        "together": normalized(together, frequency, 8, 0.5, 0.35),
        "swing": normalized(swing, frequency, 1, 0.5, 0.45),
    }
    return frequency, edges


def top_items(scores, k):
    """A stable item order for equal scores, including ties at the cutoff."""
    subset = np.argpartition(-scores, k - 1, axis=1)[:, :k]
    values = np.take_along_axis(scores, subset, axis=1)
    cutoff = values.min(axis=1)
    tied = (scores == cutoff[:, None]).sum(axis=1) > (values == cutoff[:, None]).sum(axis=1)
    for row in np.flatnonzero(tied & (cutoff > 0)):
        larger = np.flatnonzero(scores[row] > cutoff[row])
        equal = np.flatnonzero(scores[row] == cutoff[row])
        subset[row] = np.r_[larger, equal[:k - len(larger)]]
    values = np.take_along_axis(scores, subset, axis=1)
    order = np.lexsort((subset, -values), axis=1)
    return np.take_along_axis(subset, order, axis=1)


def normalized_text(text):
    matrix = text.astype(np.float32) - text.mean(axis=0, dtype=np.float32)
    matrix /= np.maximum(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-8)
    return matrix


class GraphRanker:
    """Build once per fold. Candidate extraction never receives the target item or its date."""

    def __init__(self, train, days, codes, text):
        self.size = len(text)
        self.codes = codes
        self.freq, self.edges = interaction_graphs(train, days, self.size)
        self.prior = build_prior(train, codes, depth=4, smoothing=50, recency=0.6)
        self.flat = build_prior(train, codes, depth=0, smoothing=50, recency=0.6)
        self.text = normalized_text(text)
        # Encode (item, day) as one sortable key to vectorize per-item range lookups.
        observed = np.concatenate(train).astype(np.int64)
        self.dates = np.sort((observed << 32) + np.concatenate(days))
        volume_by_item = self.freq + 0.5
        self.path_gain = []
        parent_volume = volume_by_item.sum()
        for level in codes[:, :4].T:
            volume = np.bincount(level, weights=volume_by_item)[level]
            self.path_gain.append(np.log2(parent_volume / volume).astype(np.float32))
            parent_volume = volume

    def _time_features(self, candidates, day):
        keys = (candidates.astype(np.int64) << 32) + day
        stop = self.dates.searchsorted(keys, side="right")
        result = {}
        for period in (7, 30, 90, 365):
            count = stop - self.dates.searchsorted(keys - period)
            result[f"events_{period}d"] = count
        previous = self.dates[np.maximum(stop - 1, 0)]
        exists = (stop > 0) & ((previous >> 32) == candidates)
        result["since_last_event"] = np.where(exists, keys - previous, 10000)
        return result

    def batch(self, histories, dates):
        histories = [s[-MAX_HISTORY:] for s in histories]
        dates = [s[-MAX_HISTORY:] for s in dates]
        last = np.array([s[-1] for s in histories])
        query_day = np.array([s[-1] for s in dates])
        basket = [s[t == t[-1]] for s, t in zip(histories, dates, strict=True)]
        recent = profile(histories, self.size, 0.35)
        longer = profile(histories, self.size, 0.75)
        session = profile(basket, self.size)
        edges = self.edges
        scores = {
            "next": recent @ edges["next"], "reverse": recent @ edges["reverse"],
            "position": recent @ edges["position"], "context": longer @ edges["position"],
            "forward": longer @ edges["forward"], "basket": session @ edges["basket"],
            "recent_basket": recent @ edges["basket"], "together": longer @ edges["together"],
            "swing": recent @ edges["swing"], "long_swing": longer @ edges["swing"],
            "two_hops": (longer @ edges["position"]) @ edges["position"],
        }
        tree = self.prior.score(histories)
        flat = self.flat.score(histories)
        seen = recent.nonzero()
        tree[seen] = 0
        flat[seen] = 0
        choices = [top_items(tree, 64), top_items(flat, 32)]
        for key, k in (("position", 20), ("basket", 12), ("together", 15),
                       ("forward", 12), ("swing", 12), ("two_hops", 12)):
            dense = scores[key].toarray()
            dense[seen] = 0
            best = top_items(dense, k)
            choices.append(np.where(np.take_along_axis(dense, best, axis=1) > 0, best, -1))
        pool = np.unique(
            np.arange(len(histories))[:, None] * (self.size + 1) + np.column_stack(choices) + 1
        )
        row, item = np.divmod(pool, self.size + 1)
        item -= 1
        valid = (item >= 0) & (tree[row, item] > 0)
        row, item = row[valid], item[valid]
        fields = {}
        for name, matrix in scores.items():
            value = np.asarray(matrix[row, item]).ravel()
            peak = matrix.max(axis=1).toarray().ravel()
            fields[name] = value
            fields[name + "_relative"] = value / (peak[row] + 1e-8)
        fields["flat"] = flat[row, item]
        fields["popularity"] = self.freq[item]
        fields["source_popularity"] = self.freq[last[row]]
        fields["history_length"] = np.array(list(map(len, histories)))[row]
        fields["session_length"] = np.array(list(map(len, basket)))[row]
        fields["last_gap"] = np.array([t[-1] - t[-2] for t in dates])[row]
        fields["span"] = np.array([t[-1] - t[0] for t in dates])[row]
        fields.update(self._time_features(item, query_day[row]))
        for lag in (1, 2):
            anchor = np.array([s[-lag] for s in histories])
            sim = self.text[anchor] @ self.text.T
            fields[f"text_{lag}"] = sim[row, item]
        average = longer @ self.text
        average /= np.maximum(np.linalg.norm(average, axis=1, keepdims=True), 1e-8)
        fields["text_history"] = (average @ self.text.T)[row, item]
        fields["tree_prior"] = tree[row, item]
        fields["tree_lift"] = tree[row, item] / flat[row, item]
        # Each common ancestor earns only its incremental code length saving.
        shared = np.zeros(len(item), dtype=np.float32)
        for level, gain in zip(self.codes[:, :4].T, self.path_gain, strict=True):
            shared += gain[item] * (level[item] == level[last[row]])
        fields["tree_shared_bits"] = shared
        fields["tree_leaf_frequency_rank"] = self.codes[item, 4]
        result = np.column_stack(list(fields.values())).astype(np.float32)
        return row, item, result, list(fields)
