"""Score the true SID child against all eligible siblings on a frozen CPU TIGER."""

import argparse
import os
from pathlib import Path

import numpy as np
import torch

from decode_study import (CACHE, FOLDERS, OUTPUT, PRIOR_ARGS, T5_WEIGHT, digest, history_inputs,
                          load_data, load_model, next_log_p, processed_dir, read, write_json)
from cf_only import SPLITS, minimum_lag
from mechanisms import direct_support
from prior import MAX_HISTORY, _transition_graph, build_prior
from ranking import profile


MODELS = {name: folder for name, folder in FOLDERS.items() if name != "rq"}
METHODS = ("t5", "flat_cf", "fusion")
LOG_TWO = np.log(2.0)
GROUPS = {
    "all": "All held-out users",
    "seen_last_forward_adjacent": "Last history item to target appears as a forward adjacent training pair",
    "unseen_last_forward_adjacent": "That forward adjacent training pair is absent",
    "direct_support": "A recent history item has a direct edge to the target in the original flat prior graph",
    "no_direct_support": "No such edge in the original flat prior graph",
    "lag_1": "Minimum training lag in either direction between recent history items and target is 1",
    "lag_2_to_5": "Minimum training lag is 2 through 5",
    "lag_6_to_16": "Minimum training lag is 6 through 16",
}


class SiblingLevel:
    """Find the padded siblings of a gold token and their catalog descendants."""

    def __init__(self, tokens, depth, previous):
        paths, first, node, sizes = np.unique(tokens[:, :depth], axis=0, return_index=True,
                                               return_inverse=True, return_counts=True)
        parents = previous[first]
        parent_sizes = np.bincount(parents)
        starts = np.r_[0, parent_sizes.cumsum()[:-1]]
        children = np.full((len(starts), parent_sizes.max()), -1, dtype=np.int64)
        offset = np.arange(len(paths)) - starts[parents]
        children[parents, offset] = np.arange(len(paths))
        self.gold_slot = offset[node]
        self.node = node
        self.parents = parents
        self.children = children
        self.token = paths[:, -1]
        self.descendants = np.split(np.argsort(node, kind="stable"), sizes.cumsum()[:-1])
        self.size = len(paths)

    def masses(self, probability, target):
        children = self.children[self.parents[self.node[target]]]
        rows, slots = np.nonzero(children >= 0)
        descendants = [self.descendants[node] for node in children[rows, slots]]
        sizes = np.fromiter((len(items) for items in descendants), dtype=np.intp, count=len(descendants))
        starts = np.r_[0, sizes.cumsum()[:-1]]
        weights = probability[np.repeat(rows, sizes), np.concatenate(descendants)]
        mass = np.zeros(children.shape, dtype=np.float64)
        mass[rows, slots] = np.add.reduceat(weights, starts, dtype=np.float64)
        return self.token[children.clip(min=0)], self.gold_slot[target], mass


def make_levels(tokens):
    levels = []
    previous = np.zeros(len(tokens), dtype=np.int64)
    for depth in range(1, tokens.shape[1] + 1):
        level = SiblingLevel(tokens, depth, previous)
        levels.append(level)
        previous = level.node
    return levels


def conditions(scores, legal, tokens, gold):
    scores = torch.from_numpy(scores).masked_fill(~torch.from_numpy(legal), -torch.inf)
    row = torch.arange(len(gold))
    gold = torch.from_numpy(gold)
    tokens = torch.from_numpy(tokens)
    true_score = scores[row, gold]
    if not torch.isfinite(true_score).all():
        raise ValueError("True child has no score under the eligible sibling set")
    true_token = tokens[row, gold]
    better = (scores > true_score[:, None]) | ((scores == true_score[:, None]) & (tokens < true_token[:, None]))
    rank = better.sum(dim=1) + 1
    nll = (scores.logsumexp(dim=1) - true_score) / LOG_TWO
    return nll.numpy(), rank.numpy()


@torch.inference_mode()
def teacher_scores(model, ids, mask, gold, verify):
    encoded = model.t5.encoder(input_ids=ids, attention_mask=mask, return_dict=True)
    decoder = model.t5._shift_right(gold)
    logits = model.t5(encoder_outputs=encoded, attention_mask=mask, decoder_input_ids=decoder,
                      use_cache=False).logits
    log_p = logits.log_softmax(dim=-1)
    if verify:
        for depth in range(gold.shape[1]):
            prefix = gold[:4, None, :depth]
            step = next_log_p(model, encoded.last_hidden_state[:4], mask[:4], prefix)[:, 0]
            torch.testing.assert_close(log_p[:4, depth], step, rtol=1e-5, atol=5e-5)
    return log_p.numpy()


def support_groups(split, train, users, catalog, histories, target, prior, adjacent):
    lengths = np.array([len(row) for row in histories])
    supported = direct_support(prior.direct, np.concatenate(histories), lengths, target)
    last = np.array([row[-1] for row in histories])
    forward = np.asarray(adjacent[last, target]).ravel() > 0
    path = OUTPUT / f"history-support-{split}.npz"
    with np.load(path, allow_pickle=False) as data:
        np.testing.assert_array_equal(data["user"], users)
        np.testing.assert_array_equal(data["target_item"], target)
        np.testing.assert_array_equal(data["target_asin"], np.asarray(catalog)[target])
        lag = data["minimum_training_lag"]
    np.testing.assert_array_equal(lag, minimum_lag(train, histories, target, len(catalog), PRIOR_ARGS["max_lag"]))
    np.testing.assert_array_equal(supported, lag > 0)
    if np.any(forward & (lag != 1)):
        raise ValueError("An adjacent target must be supported at lag 1")
    return {"all": np.ones(len(target), dtype=bool), "seen_last_forward_adjacent": forward,
            "unseen_last_forward_adjacent": ~forward, "direct_support": supported, "no_direct_support": ~supported,
            "lag_1": lag == 1, "lag_2_to_5": (lag >= 2) & (lag <= 5), "lag_6_to_16": lag >= 6}


def summarize(groups, nll, rank, legal_counts):
    result = {}
    for key, keep in groups.items():
        children = legal_counts[keep]
        row = {"users": int(keep.sum()), "mean_eligible_children": children.mean(axis=0).tolist(),
               "multiple_eligible_children_fraction": (children > 1).mean(axis=0).tolist(), "methods": {}}
        for name in METHODS:
            loss, place = nll[name][keep], rank[name][keep]
            nonsingletons = children[:, -1] > 1
            row["methods"][name] = {
                "mean_true_child_probability": np.exp2(-loss).mean(axis=0).tolist(),
                "mean_nll_bits": loss.mean(axis=0).tolist(),
                "mean_total_path_nll_bits": float(loss.sum(axis=1).mean()),
                "top1": (place == 1).mean(axis=0).tolist(),
                "top3": (place <= 3).mean(axis=0).tolist(),
                "top10": (place <= 10).mean(axis=0).tolist(),
                "mrr": (1.0 / place).mean(axis=0).tolist(),
                "mean_rank": place.mean(axis=0).tolist(),
                "median_rank": np.median(place, axis=0).tolist(),
                "true_bucket": {"rank_histogram": np.bincount(place[:, -1])[1:].tolist(),
                                "top1_among_nonsingletons": (float((place[nonsingletons, -1] == 1).mean())
                                                             if nonsingletons.any() else None)},
            }
        row["true_bucket_rank_comparisons"] = {}
        for method, baseline in (("flat_cf", "t5"), ("fusion", "t5"), ("fusion", "flat_cf")):
            a, b = rank[method][keep, -1], rank[baseline][keep, -1]
            row["true_bucket_rank_comparisons"][f"{method}_minus_{baseline}"] = {
                "rank_improved": int((a < b).sum()), "rank_worsened": int((a > b).sum()),
                "rank_unchanged": int((a == b).sum()),
                "moved_to_top1": int(((a == 1) & (b != 1)).sum()),
                "moved_out_of_top1": int(((a != 1) & (b == 1)).sum()),
            }
        result[key] = row
    return result


def evaluate(model, catalog, users, sequences, tokens, levels, train, prior, adjacent, split, batch_size):
    end = SPLITS[split]
    histories = [row[:end][-MAX_HISTORY:] for row in sequences]
    target = np.array([row[end] for row in sequences])
    groups = support_groups(split, train, users, catalog, histories, target, prior, adjacent)
    ids, masks = history_inputs(model, catalog, users, histories, "cpu")
    lengths = masks.sum(dim=1).numpy()
    order = np.argsort(lengths, kind="stable")
    gold = torch.from_numpy(tokens[target])
    nll = {name: np.empty((len(users), len(levels)), dtype=np.float64) for name in METHODS}
    rank = {name: np.empty((len(users), len(levels)), dtype=np.int32) for name in METHODS}
    legal_counts = np.empty((len(users), len(levels)), dtype=np.int32)
    max_telescoping_error = 0.0
    print(f"{split}: scoring {len(users):,} true SID paths on CPU", flush=True)
    for start in range(0, len(users), batch_size):
        selected = order[start:start + batch_size]
        length = int(lengths[selected].max())
        log_p = teacher_scores(model, ids[selected, :length], masks[selected, :length], gold[selected], start == 0)
        history = [histories[i] for i in selected]
        y = target[selected]
        p = prior.score(history)
        p[profile(history, len(catalog)).nonzero()] = 0.0
        row = np.arange(len(selected))
        incoming = p.sum(axis=1, dtype=np.float64)
        terminal_nll = (np.log(incoming) - np.log(p[row, y].astype(np.float64))) / LOG_TWO
        for depth, level in enumerate(levels):
            sibling, slot, mass = level.masses(p, y)
            np.testing.assert_allclose(mass.sum(axis=1), incoming, rtol=1e-12, atol=1e-15)
            np.testing.assert_array_equal(sibling[row, slot], tokens[y, depth])
            incoming = mass[row, slot]
            legal = mass > 0
            legal_counts[selected, depth] = legal.sum(axis=1)
            lm = log_p[row[:, None], depth, sibling].astype(np.float64)
            with np.errstate(divide="ignore"):
                cf = np.log(mass)
            for name, scores in zip(METHODS, (lm, cf, T5_WEIGHT * lm + cf), strict=True):
                loss, position = conditions(scores, legal, sibling, slot)
                if (position > legal.sum(axis=1)).any():
                    raise ValueError("Rank exceeds eligible sibling count")
                nll[name][selected, depth], rank[name][selected, depth] = loss, position
        telescope = nll["flat_cf"][selected].sum(axis=1) - terminal_nll
        max_telescoping_error = max(max_telescoping_error, float(np.max(np.abs(telescope))))
        np.testing.assert_allclose(telescope, 0.0, rtol=0, atol=1e-12)
        if start // 4000 != (start + batch_size) // 4000:
            print(f"{split}: {min(start + batch_size, len(users)):,}/{len(users):,}", flush=True)
    result = summarize(groups, nll, rank, legal_counts)
    print(split, {name: values["mean_nll_bits"] for name, values in result["all"]["methods"].items()}, flush=True)
    return {"groups": result, "max_per_user_cf_telescope_error_bits": max_telescoping_error}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    which = parser.add_mutually_exclusive_group()
    which.add_argument("--model", choices=MODELS, default="dese", help="Use a known codebook and its selected TIGER")
    which.add_argument("--folder", type=Path, help="Folder containing Beauty.sem_ids and tiger/seed-42")
    parser.add_argument("--split", choices=SPLITS, nargs="+", default=list(SPLITS))
    parser.add_argument("--threads", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.threads <= 0 or args.batch_size <= 0:
        parser.error("Use a positive CPU thread count and batch size")
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    folder = MODELS[args.model] if args.folder is None else args.folder.resolve()
    run = folder / "tiger/seed-42"
    if not (run / "command-result.json").is_file():
        parser.error(f"No finalized TIGER run in {run}. Use its completed checkpoint and run metadata.")
    name = args.model if args.folder is None else folder.name
    suffix = "" if name == "dese" else f"-{name}"
    output = args.output or OUTPUT / f"path_scores{suffix}.json"

    model = load_model("cpu", folder)
    catalog, users, sequences, _ = load_data()
    tokens = np.array([model.tokenizer.item2tokens[item] for item in catalog], dtype=np.int64)
    if (tokens.shape != (len(catalog), 5) or len(np.unique(tokens, axis=0)) != len(catalog)
            or model.config["max_item_seq_len"] != MAX_HISTORY):
        raise ValueError("Expected five unique SID positions and the original last-20 protocol")
    with np.load(run / "test-predictions.npz", allow_pickle=False) as archive:
        truth = np.array([row[-1] for row in sequences])
        np.testing.assert_array_equal(archive["user"], users)
        np.testing.assert_array_equal(archive["target_item_id"], truth + 1)
        np.testing.assert_array_equal(archive["target_sid_tokens"][:, :-1], tokens[truth])

    levels = make_levels(tokens)
    train = [row[:-2] for row in sequences]
    prior = build_prior(train, tokens, depth=0, **PRIOR_ARGS)
    adjacent = _transition_graph(train, len(catalog), 1, 0.5, 0.0)

    data = processed_dir()
    report = {
        "model": name, "model_folder": str(folder), "checkpoint_sha256": digest(run / "checkpoints/best.pth"),
        "sid_sha256": digest(folder / "Beauty.sem_ids"), "items": len(catalog),
        "distinct_prefixes": [level.size for level in levels],
        "input_sha256": {path.name: digest(path) for path in (CACHE / "Beauty.inter.json", data / "id_mapping.json")},
        "protocol": {"max_history": MAX_HISTORY, "prior_depth": 0, "prior_parameters": PRIOR_ARGS,
                     "fusion_t5_weight": T5_WEIGHT, "unit": "bits, fractions and one-based ranks",
                     "condition": "true parent prefix and all children with at least one unmasked catalog descendant",
                     "tied_rank": "prefer the lower child token ID",
                     "threads": args.threads, "batch_size": args.batch_size, "torch_version": torch.__version__},
        "group_definitions": GROUPS,
        "splits": {split: evaluate(model, catalog, users, sequences, tokens, levels, train, prior, adjacent, split,
                                   args.batch_size) for split in args.split},
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json(output, report)


if __name__ == "__main__":
    main()
