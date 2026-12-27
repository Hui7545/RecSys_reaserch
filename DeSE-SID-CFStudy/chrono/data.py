"""Build Beauty daily baskets and a strictly pre-cutoff transition graph."""

from dataclasses import dataclass
from datetime import date
from pathlib import Path
import sys

import numpy as np
from scipy.sparse import csr_matrix

WORKSPACE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WORKSPACE / "DeSE-SID-Rank"))
from beauty_data import CACHE, digest, features, load_data, processed_dir

CUTOFF_DATE = date(2014, 1, 23)
CUTOFF = (CUTOFF_DATE - date(1970, 1, 1)).days
MAX_HISTORY = 20
RELATIONS = ("forward_seen", "reverse_only", "unseen_both")


@dataclass
class Examples:
    history: np.ndarray
    length: np.ndarray
    target: np.ndarray


@dataclass
class Test:
    history: np.ndarray
    length: np.ndarray
    users: np.ndarray
    days: np.ndarray
    seen: np.ndarray
    seen_ptr: np.ndarray
    targets: np.ndarray
    owner: np.ndarray
    all_target_count: np.ndarray
    target_relation: np.ndarray
    user_relation: np.ndarray
    pair: np.ndarray
    pair_owner: np.ndarray


@dataclass
class Split:
    items: list[str]
    embedding: np.ndarray
    baskets: np.ndarray
    basket_ptr: np.ndarray
    train: Examples
    test: Test
    directed: csr_matrix
    coverage: dict
    sources: dict


def history_matrix(rows):
    history = np.zeros((len(rows), MAX_HISTORY), dtype=np.int64)
    lengths = np.fromiter((len(row) for row in rows), dtype=np.int64, count=len(rows))
    for values, row in zip(history, rows, strict=True):
        values[:len(row)] = row
    if not len(rows) or (lengths < 1).any() or (lengths > MAX_HISTORY).any():
        raise ValueError("Expected nonempty, bounded basket histories")
    return history, lengths


def flatten(rows):
    return np.concatenate(rows), np.r_[0, np.cumsum([len(row) for row in rows])]


def transition_relations(directed, last_baskets, targets, owner):
    """Use every item in the last known day when classifying each target."""
    sizes = np.array([len(row) for row in last_baskets])
    pair_owner = np.repeat(np.arange(len(targets)), sizes[owner])
    source = np.concatenate([last_baskets[index] for index in owner])
    next_item = targets[pair_owner]
    forward = np.asarray(directed[source, next_item]).ravel() > 0
    reverse = np.asarray(directed[next_item, source]).ravel() > 0
    groups = np.full(len(targets), 2, dtype=np.int8)
    np.minimum.at(groups, pair_owner, np.where(forward, 0, np.where(reverse, 1, 2)))
    queries = np.full(len(last_baskets), 2, dtype=np.int8)
    np.minimum.at(queries, owner, groups)
    return groups, queries, np.stack((source, next_item)), pair_owner


def prepare():
    all_items, users, sequences, days = load_data()
    known = np.unique(np.concatenate([seq[day < CUTOFF] for seq, day in zip(sequences, days, strict=True)]))
    indices = sorted(known.tolist(), key=all_items.__getitem__)
    items = [all_items[index] for index in indices]
    item_map = np.full(len(all_items), -1, dtype=np.int64)
    item_map[indices] = np.arange(len(items))
    baskets = [np.empty(0, dtype=np.int64)]  # Index 0 is padding.
    train_rows, train_targets, test_rows, test_seen = [], [], [], []
    test_users, test_dates, test_targets, test_last, test_all_count = [], [], [], [], []
    edge_source, edge_target = [], []
    coverage = {"cutoff_utc": CUTOFF_DATE.isoformat(), "catalog_all": len(all_items),
                "catalog_train_known": len(items), "users_all": len(users), "users_train_known": 0,
                "train_interactions": 0, "cutoff_day_interactions_removed": 0,
                "test_users_future_day": 0, "test_users_future_with_history": 0,
                "test_users_future_with_available_target": 0, "test_targets_all": 0,
                "test_targets_train_known": 0, "test_targets_with_history": 0,
                "test_targets_train_known_with_history": 0, "test_targets_history_repeats": 0}
    for user, seq, day in zip(users, sequences, days, strict=True):
        past, future = day.searchsorted(CUTOFF, side="left"), day.searchsorted(CUTOFF, side="right")
        coverage["cutoff_day_interactions_removed"] += int(future - past)
        past_items = item_map[seq[:past]]
        start = len(baskets)
        if past:
            coverage["users_train_known"] += 1
            coverage["train_interactions"] += int(past)
            starts = np.flatnonzero(np.diff(day[:past])) + 1
            daily = [np.unique(basket) for basket in np.split(past_items, starts)]
            for step, (previous, following) in enumerate(zip(daily[:-1], daily[1:], strict=True), 1):
                row = np.arange(start + max(0, step - MAX_HISTORY), start + step)
                train_rows.extend([row] * len(following))
                train_targets.extend(following)
                edge_source.append(np.repeat(previous, len(following)))
                edge_target.append(np.tile(following, len(previous)))
            baskets.extend(daily)

        if future == len(seq):
            continue
        first_day = day[future]
        first = np.unique(seq[future:day.searchsorted(first_day, side="right")])
        targets = item_map[first]
        warm = targets[targets >= 0]
        coverage["test_users_future_day"] += 1
        coverage["test_targets_all"] += len(targets)
        coverage["test_targets_train_known"] += len(warm)
        coverage["test_users_future_with_available_target"] += int(bool(warm.size))
        if not past:
            continue
        seen = np.unique(past_items)
        eligible = warm[~np.isin(warm, seen)]
        coverage["test_users_future_with_history"] += 1
        coverage["test_targets_with_history"] += len(targets)
        coverage["test_targets_train_known_with_history"] += len(warm)
        coverage["test_targets_history_repeats"] += len(warm) - len(eligible)
        if eligible.size:
            test_rows.append(np.arange(max(start, len(baskets) - MAX_HISTORY), len(baskets)))
            test_seen.append(seen)
            test_last.append(daily[-1])
            test_users.append(user)
            test_dates.append(first_day)
            test_targets.append(eligible)
            test_all_count.append(len(targets))

    source, target = np.concatenate(edge_source), np.concatenate(edge_target)
    directed = csr_matrix((np.ones(len(source), dtype=np.int64), (source, target)), shape=(len(items), len(items)))
    directed.setdiag(0)
    directed.eliminate_zeros()
    directed.sort_indices()
    targets, target_ptr = flatten(test_targets)
    owner = np.repeat(np.arange(len(test_users)), np.diff(target_ptr))
    relations = transition_relations(directed, test_last, targets, owner)
    seen, seen_ptr = flatten(test_seen)
    test = Test(*history_matrix(test_rows), np.array(test_users), np.array(test_dates), seen, seen_ptr,
                targets, owner, np.array(test_all_count), *relations)
    coverage.update(train_baskets=len(baskets) - 1, train_next_day_target_examples=len(train_targets),
                    largest_train_basket=int(max(map(len, baskets))), train_directed_events=int(directed.sum()),
                    train_distinct_directed_edges=int(directed.nnz),
                    train_graph_items=int(((directed.getnnz(axis=0) + directed.getnnz(axis=1)) > 0).sum()),
                    test_users_eligible=len(test_users), test_targets_eligible=len(targets),
                    test_users_eligible_single_target=int((np.diff(target_ptr) == 1).sum()))
    coverage["cutoff_prior_fraction_of_leave_two_records"] = (
        sum(np.count_nonzero(day[:-2] < CUTOFF) for day in days) / sum(len(day) - 2 for day in days)
    )
    coverage["test_first_day_range_utc"] = [date.fromordinal(date(1970, 1, 1).toordinal() + int(value)).isoformat()
                                            for value in (test.days.min(), test.days.max())]
    source_dir = processed_dir()
    paths = (CACHE / "items.json", CACHE / "Beauty.inter.json", CACHE / "Beauty.emb-sentence-t5-base-td.npy",
             source_dir / "all_seqs.json", source_dir / "id_mapping.json")
    sources = {path.name: digest(path) for path in paths}
    basket_items, basket_ptr = flatten(baskets)
    train = Examples(*history_matrix(train_rows), np.array(train_targets))
    if (basket_items < 0).any() or int(directed.sum()) != int((source != target).sum()):
        raise ValueError("The pre-cutoff basket graph lost a valid edge or included an unknown item")
    return Split(items, features()[indices], basket_items, basket_ptr, train, test, directed, coverage, sources)
