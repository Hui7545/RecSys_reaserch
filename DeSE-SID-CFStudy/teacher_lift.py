"""Measure true-item log lift from the fixed rank teacher at each SID depth."""

import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from decode_study import (FOLDERS, PRIOR_ARGS, CatalogTokenizer, digest,
                          experiment, load_data, processed_dir, read, write_json)
from mechanisms import direct_support
from prior import MAX_HISTORY, build_prior
from ranking import profile


HERE = Path(__file__).resolve().parent
CODEBOOKS = ("text", "dese", "predictive", "rank", "rq")
SPLIT_END = {"test": -1, "val": -2}
BATCH_SIZE = 64


def load_codebook(name, items, users, test_target, mapping):
    run, path = experiment(name)
    config = read(run / "effective-config.json")
    metadata = read(run / "sid.json")["table"] if name == "rq" else config["sid_file"]
    checksum = digest(path)
    if checksum != metadata["sha256"]:
        raise ValueError(f"Codebook checksum differs from the {name} training archive")
    config.update(accelerator=None, sem_ids_path=str(path))
    data = SimpleNamespace(id_mapping=mapping, user2id=mapping["user2id"], item2id=mapping["item2id"])
    tokenizer = CatalogTokenizer(config, data)
    tokens = np.array([tokenizer.item2tokens[item] for item in items], dtype=np.int64)
    with np.load(run / "test-predictions.npz", allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive["user"], users)
        np.testing.assert_array_equal(archive["target_item_id"], test_target + 1)
        np.testing.assert_array_equal(archive["target_sid_tokens"][:, :-1], tokens[test_target])

    prefix_levels, widths = [], []
    for depth in range(1, tokens.shape[1] + 1):
        _, group, counts = np.unique(tokens[:, :depth], axis=0, return_inverse=True, return_counts=True)
        widths.append(len(counts))
        if len(counts) == len(items):
            prefix_levels.append(None)
        else:
            order = np.argsort(group, kind="stable")
            members = np.split(order, counts.cumsum()[:-1])
            prefix_levels.append((group, members))
    needs_item_resolution = len(counts) < len(items)
    if needs_item_resolution != (name == "rq") or tokens.shape[1] + needs_item_resolution != 5:
        raise ValueError(f"Unexpected semantic ID hierarchy in {path}")
    if needs_item_resolution:
        # Like decode_study.levels_for_items, give each product its own terminal
        # state after the last actual token. Singleton prefixes are unaffected.
        widths.append(len(items))
        prefix_levels.append(None)
    return prefix_levels, {
        "path": str(path),
        "sha256": checksum,
        "sid_token_levels": tokens.shape[1],
        "item_resolution_level": len(widths) if needs_item_resolution else None,
        "distinct_prefixes": widths,
        "items_in_shared_full_sid": int((counts[group] > 1).sum()),
    }


def conditional_probabilities(prior, histories):
    q = prior.score(histories).astype(np.float64)
    p = np.broadcast_to(prior.catalog_mass, q.shape).astype(np.float64)
    seen = profile(histories, len(prior.catalog_mass)).nonzero()
    q[seen] = 0
    p[seen] = 0
    q /= q.sum(axis=1, keepdims=True)
    p /= p.sum(axis=1, keepdims=True)
    np.testing.assert_allclose(q.sum(axis=1), 1, rtol=0, atol=1e-12)
    np.testing.assert_allclose(p.sum(axis=1), 1, rtol=0, atol=1e-12)
    return q, p


def prefix_increments(q, p, target, levels, q_item, p_item):
    users = np.arange(len(target))
    root_mass = np.ones(len(target))
    q_mass, p_mass = [root_mass], [root_mass]
    for level in levels:
        if level is None:
            q_mass.append(q_item)
            p_mass.append(p_item)
            continue
        group, members = level
        # Only the true prefix is needed for each user. Gather its members.
        selected = [members[node] for node in group[target]]
        counts = np.array([len(items) for items in selected])
        starts = np.r_[0, counts.cumsum()[:-1]]
        rows = np.repeat(users, counts)
        items = np.concatenate(selected)
        q_mass.append(np.add.reduceat(q[rows, items], starts))
        p_mass.append(np.add.reduceat(p[rows, items], starts))
    return (np.diff(np.log2(np.column_stack(q_mass)), axis=1)
            - np.diff(np.log2(np.column_stack(p_mass)), axis=1))


def audit_split(split, sequences, prior, codebooks):
    end = SPLIT_END[split]
    histories = [row[:end][-MAX_HISTORY:] for row in sequences]
    target = np.array([row[end] for row in sequences])
    lengths = np.array([len(row) for row in histories])
    supported = direct_support(prior.direct, np.concatenate(histories), lengths, target)
    groups = {"all": np.ones(len(target), dtype=bool), "direct_support": supported,
              "no_direct_support": ~supported}
    increments = {name: np.empty((len(target), len(levels)))
                  for name, (levels, _) in codebooks.items()}
    lift = np.empty(len(target))
    print(f"{split}: aggregating true-item prefixes for {len(target):,} users", flush=True)
    for start in range(0, len(target), BATCH_SIZE):
        batch = slice(start, start + BATCH_SIZE)
        gold = target[batch]
        q, p = conditional_probabilities(prior, histories[batch])
        rows = np.arange(len(gold))
        q_item, p_item = q[rows, gold], p[rows, gold]
        if np.any((q_item <= 0) | (p_item <= 0)):
            raise ValueError("A true item was removed by history filtering or had zero prior mass")
        lift[batch] = np.log2(q_item / p_item)
        for name, (levels, _) in codebooks.items():
            increments[name][batch] = prefix_increments(q, p, gold, levels, q_item, p_item)

    max_error = {}
    for name, value in increments.items():
        summed = value.sum(axis=1)
        np.testing.assert_allclose(summed, lift, rtol=0, atol=1e-12)
        max_error[name] = float(np.max(np.abs(summed - lift)))
    results = {}
    for name, selected in groups.items():
        item_lift = lift[selected]
        books = {}
        for book, value in increments.items():
            average = value[selected].mean(axis=0)
            books[book] = {"mean_layer_lift_bits": average.tolist(),
                           "mean_cumulative_lift_bits": average.cumsum().tolist()}
        results[name] = {"users": int(selected.sum()), "mean_item_lift_bits": float(item_lift.mean()),
                         "median_item_lift_bits": float(np.median(item_lift)),
                         "positive_item_lift_fraction": float(np.mean(item_lift > 0)), "codebooks": books}
    print(f"{split}: {len(target):,} users, {supported.sum():,} with direct graph support", flush=True)
    return {"groups": results, "max_abs_per_user_telescope_error_bits": max_error}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=SPLIT_END, nargs="+", default=list(SPLIT_END))
    parser.add_argument("--output", type=Path, default=HERE / "outputs/teacher_lift.json")
    args = parser.parse_args()
    items, users, sequences, _ = load_data()
    directory = processed_dir()
    mapping = read(directory / "id_mapping.json")
    test_target = np.array([row[-1] for row in sequences])
    codebooks = {name: load_codebook(name, items, users, test_target, mapping) for name in CODEBOOKS}
    prior = build_prior([row[:-2] for row in sequences], np.zeros((len(items), 5), dtype=np.int32),
                        depth=0, **PRIOR_ARGS)
    for split in args.split:
        archive = read(FOLDERS["rank"] / "ranking" / f"beam-flat-{split}.json")["config"]
        if (archive["prior_depth"] != 0 or archive["prior_parameters"] != PRIOR_ARGS
                or archive["exclude_recent"] != MAX_HISTORY or archive["catalog_size"] != len(items)):
            raise ValueError(f"Flat Rank {split} prior does not match the archived experiment")
    report = {
        "unit": "bits of true-item log lift relative to the filtered training frequency baseline",
        "prior_depth": 0,
        "prior_parameters": PRIOR_ARGS,
        "exclude_recent": MAX_HISTORY,
        "catalog_size": len(items),
        "baseline_additive_count": 0.5,
        "training_split": "all user sequences excluding their final two items",
        "groups": {"all": "all held-out users",
                   "direct_support": "positive flat transition graph edge from a recent history item to target",
                   "no_direct_support": "no such edge"},
        "inputs": {name: digest(directory / name) for name in ("all_seqs.json", "id_mapping.json")},
        "codebooks": {name: metadata for name, (_, metadata) in codebooks.items()},
        "splits": {split: audit_split(split, sequences, prior, codebooks) for split in args.split},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, report)
    print(args.output)


if __name__ == "__main__":
    main()
