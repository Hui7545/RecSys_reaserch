"""Load the original Beauty histories and archived DeSE SID prefixes."""

import json
import sys
from pathlib import Path

import numpy as np
from scipy import sparse

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "DeSE-SID/cache/Beauty"
DIAGNOSTICS = ROOT / "DeSE-SID-MI/diagnostics"
RUNS = {
    "base": ROOT / "DeSE-SID/outputs/Beauty/bottom_up/balanced_k3",
    "mi": ROOT / "DeSE-SID-MI/outputs/Beauty/seed-42",
}
sys.path.insert(0, str(DIAGNOSTICS))

from transitions import processed_folder, timed_pairs


def _user_folds(n_users):
    order = np.random.default_rng(2026).permutation(n_users)
    assignment = np.empty(n_users, dtype=np.int8)
    for fold, members in enumerate(np.array_split(order, 2)):
        assignment[members] = fold
    return assignment


def load() -> tuple[list[str], tuple[sparse.csr_matrix, ...], np.ndarray, np.ndarray]:
    """Return catalog order, two disjoint-user training count tables, and holdouts.

    Keep direction, repeated events, and self-transitions. The first user fold
    receives the extra user when the number of users is odd. Holdout columns
    are previous item, next item, and a flag for equal original timestamps.
    """
    items = json.loads((CACHE / "items.json").read_text())
    sequences = json.loads((CACHE / "Beauty.inter.json").read_text())
    users, (train, validation, test) = timed_pairs(processed_folder(RUNS["base"]), items, sequences)

    per_user = [len(sequences[str(index)]) - 3 for index in range(len(users))]
    event_fold = np.repeat(_user_folds(len(users)), per_user)
    source, target = train[:, :2].T
    shape = (len(items), len(items))
    folds = []
    for fold in range(2):
        selected = event_fold == fold
        weights = np.ones(np.count_nonzero(selected), dtype=np.float64)
        folds.append(sparse.csr_matrix((weights, (source[selected], target[selected])), shape=shape))
    return items, tuple(folds), validation, test


def history_folds(sequences, size, max_lag=5):
    """Give each training target one vote, distributed across preceding items."""
    users = _user_folds(len(sequences))
    sources, targets, weights, assignments = [], [], [], []
    for user, fold in enumerate(users):
        train = sequences[str(user)][:-2]
        for lag in range(1, min(len(train), max_lag + 1)):
            sources.extend(train[:-lag])
            targets.extend(train[lag:])
            assignments.extend([fold] * (len(train) - lag))
            weights.extend(2.0 ** (1 - lag) / (2 - 2.0 ** (1 - min(t, max_lag)))
                           for t in range(lag, len(train)))
    x, y, w, folds = map(np.asarray, (sources, targets, weights, assignments))
    return tuple(sparse.csr_matrix((w[mask], (x[mask], y[mask])), shape=(size, size))
                 for mask in (folds == 0, folds == 1))


def load_codes(variant: str, seed: int) -> np.ndarray:
    """Return globally numbered hard prefixes in the original Beauty item order."""
    if variant not in RUNS or seed not in (42, 43, 44):
        raise ValueError("Expected base or mi and seed 42, 43, or 44")
    items = json.loads((CACHE / "items.json").read_text())
    path = DIAGNOSTICS / "results" / f"{variant}-{seed}.npz"
    with np.load(path, allow_pickle=False) as archive:
        codes = archive["labels"]
        if archive["variant"].item() != variant or archive["seed"].item() != seed:
            raise ValueError(f"Unexpected experiment metadata in {path}")
    if codes.shape != (len(items), 4) or not np.issubdtype(codes.dtype, np.integer):
        raise ValueError(f"Expected four integer prefix labels per item in {path}")
    codes = codes.astype(np.int64, copy=False)
    if (codes < 0).any():
        raise ValueError(f"Invalid prefix label in {path}")
    for depth in range(1, codes.shape[1]):
        order = np.argsort(codes[:, depth])
        child, parent = codes[order, depth], codes[order, depth - 1]
        if np.any((child[1:] == child[:-1]) & (parent[1:] != parent[:-1])):
            raise ValueError(f"A level-{depth + 1} cluster has multiple parents in {path}")
    if seed == 42:
        by_item = json.loads((RUNS[variant] / "Beauty.sem_ids").read_text())
        if not np.array_equal(codes, [by_item[item][:4] for item in items]):
            raise ValueError(f"Archive item order or prefix labels differ from Beauty.sem_ids in {path}")
    return codes
