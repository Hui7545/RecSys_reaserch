"""Recover time ties after checking the GrIS and DeSE Beauty sequences item by item."""

import json
from pathlib import Path

import numpy as np
import scipy.sparse as sp


def timed_pairs(processed, items, sequences):
    mapping = json.loads((processed / "id_mapping.json").read_text())
    records = json.loads((processed / "all_seqs.json").read_text())
    users = mapping["id2user"][1:]
    assert list(records) == users and len(users) == len(sequences)
    assert mapping["id2item"][1:] == items
    train, validation, test = [], [], []
    for index, user in enumerate(users):
        seq = sequences[str(index)]
        times = records[user]["time"]
        assert [items[i] for i in seq] == records[user]["item"]
        assert len(times) == len(seq) and times == sorted(times)
        pairs = [(x, y, t0 == t1) for x, y, t0, t1 in zip(seq, seq[1:], times, times[1:])]
        train.extend(pairs[:-2])
        validation.append(pairs[-2])
        test.append(pairs[-1])
    return users, [np.asarray(rows, dtype=np.int64) for rows in (train, validation, test)]


def processed_folder(run):
    config = json.loads((run / "tiger/seed-42/effective-config.json").read_text())
    return Path(config["cache_dir"]) / "AmazonReviews2014/Beauty/processed"


def symmetrize_ties(counts, train):
    """Split the unit weight of a tied training pair evenly across its two directions."""
    x, y = train[train[:, 2] == 1, :2].T
    half = sp.csr_matrix((np.full(len(x), 0.5, np.float32), (x, y)), shape=counts.shape)
    adjusted = counts - half + half.T
    assert adjusted.min() >= 0 and adjusted.sum() == counts.sum()
    assert (adjusted + adjusted.T != counts + counts.T).nnz == 0
    return adjusted
