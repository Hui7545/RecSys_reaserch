"""Build cross-fitted ranking examples and the full-graph inference features."""

import argparse
from pathlib import Path

import numpy as np

from beauty_data import OUTPUT, features, load_data, read
from hard_tree import build_tree
from main import leaf_ranks, make_graph
from provenance import feature_provenance, write_cache
from ranking import GraphRanker


def get_codes(items):
    table = read(OUTPUT / "Beauty.sem_ids")
    return np.asarray([table[item] for item in items], dtype=np.int32)


def fold_codes(train, dates, text):
    graph = make_graph(train, dates, text)
    levels = build_tree(graph, text)
    freq = np.bincount(np.concatenate(train), minlength=len(text))
    return np.column_stack([*levels, leaf_ranks(levels[-1], freq)])


def materialize(ranker, histories, dates):
    rows, items, features = [], [], []
    for start in range(0, len(histories), 256):
        batch = slice(start, start + 256)
        user, item, values, names = ranker.batch(histories[batch], dates[batch])
        rows.append(user + start)
        items.append(item)
        features.append(values)
    return np.concatenate(rows), np.concatenate(items), np.concatenate(features), names


def training_data(train, dates, text):
    # A query user's interactions, including their pseudo-label, are excluded from
    # all graph edges, tree construction, feature statistics and candidate retrieval.
    indices = np.arange(len(train))
    folds = np.array_split(np.random.default_rng(42).permutation(indices), 3)
    samples, labels = [], []
    for fold, query in enumerate(folds):
        other = np.setdiff1d(indices, query)
        subset, times = [train[i] for i in other], [dates[i] for i in other]
        codes = fold_codes(subset, times, text)
        ranker = GraphRanker(subset, times, codes, text)
        histories = [train[i][:-1] for i in query]
        days = [dates[i][:-1] for i in query]
        row, item, values, names = materialize(ranker, histories, days)
        target = np.array([train[i][-1] for i in query])
        matches = target[row] == item
        samples.append(values)
        labels.append(matches)
        print(f"Fold {fold + 1}: {len(query)} queries, {len(item)} candidates, {matches.sum()} hits", flush=True)
    return {"x": np.concatenate(samples), "y": np.concatenate(labels), "names": names}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=["train", "val", "test"])
    parser.add_argument("--cache", type=Path, required=True)
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    provenance = feature_provenance()
    items, _, sequences, days = load_data()
    text = features()
    train = [seq[:-2] for seq in sequences]
    dates = [t[:-2] for t in days]
    if args.split == "train":
        fields = training_data(train, dates, text)
    else:
        ranker = GraphRanker(train, dates, get_codes(items), text)
        end = -2 if args.split == "val" else -1
        history = [seq[:end] for seq in sequences]
        visible_dates = [t[:end] for t in days]
        row, item, values, names = materialize(ranker, history, visible_dates)
        fields = {"row": row.astype(np.int32), "item": item.astype(np.int32), "x": values, "names": names}
    if not np.isfinite(fields["x"]).all():
        raise ValueError("Non-finite ranking features")
    if feature_provenance() != provenance:
        raise ValueError("Ranking features or inputs changed during cache generation. Retry the command.")
    out = args.cache / f"{args.split}.npz"
    write_cache(out, fields, {**provenance, "split": args.split})
    print("Wrote", out, fields["x"].shape)


if __name__ == "__main__":
    main()
