"""Calendar recommendation metrics and deterministic top-item ordering."""

import numpy as np


TOP_K = 10
DISCOUNTS = 1 / np.log2(np.arange(TOP_K) + 2)
IDEAL = np.r_[0.0, DISCOUNTS.cumsum()]


def top_items(scores):
    """Break score ties by the ASIN order of catalog columns."""
    scores_top, top = scores.topk(TOP_K + 1, dim=1)
    ids = top[:, :TOP_K].sort(dim=1).values
    positions = scores.gather(1, ids).argsort(dim=1, descending=True, stable=True)
    ids = ids.gather(1, positions)
    tied = scores_top[:, TOP_K - 1] == scores_top[:, TOP_K]
    if tied.any():
        ids[tied] = scores[tied].argsort(dim=1, descending=True, stable=True)[:, :TOP_K]
    return ids


def measure(top, test):
    matches = top[test.owner] == test.targets[:, None]
    hit = matches.any(axis=1)
    target_rank = matches.argmax(axis=1) + 1
    target_rank[~hit] = 0
    gains = np.where(hit, DISCOUNTS[target_rank - 1], 0)
    n_users = len(test.users)
    dcg = np.bincount(test.owner, weights=gains, minlength=n_users)
    hits = np.bincount(test.owner, weights=hit, minlength=n_users)
    available = np.bincount(test.owner, minlength=n_users)
    return dict(user=test.users, first_future_day=test.days, available=available, all_targets=test.all_target_count,
                user_relation=test.user_relation, target_item=test.targets, target_user_row=test.owner,
                target_relation=test.target_relation, top10_item=top, target_rank10=target_rank,
                ndcg10=dcg / IDEAL[np.minimum(available, TOP_K)], recall10=hits / available, hit10=hits > 0,
                ndcg10_all_targets=dcg / IDEAL[np.minimum(test.all_target_count, TOP_K)],
                recall10_all_targets=hits / test.all_target_count)
