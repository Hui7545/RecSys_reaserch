"""TIGER beam search over the catalog trie with a history-dependent graph prior."""

import argparse

import numpy as np
import torch
from transformers.modeling_outputs import BaseModelOutput

from beauty_data import OUTPUT, digest, load_data, read, source_hashes
from prior import MAX_HISTORY, build_prior
from rank import RANK_DIR, summarize, write_arrays, write_json
from ranking import profile
from rescore import RUN, history_inputs, load_model, score_paths


PRIOR_ARGS = dict(smoothing=50.0, recency=0.6, max_lag=16, decay=0.5, reverse_weight=0.35)
# Transfer the validation-selected coefficient of the tree-prior + T5 scorer.
T5_WEIGHT = 0.3


class TrieLevel:
    """Each node has a unique token path and a contiguous block of descendant items."""

    def __init__(self, tokens, previous, device):
        paths, first, groups = np.unique(tokens, axis=0, return_index=True, return_inverse=True)
        parent = previous[first]
        starts = np.r_[0, np.cumsum(np.bincount(parent))[:-1]]
        offsets = np.arange(len(paths)) - starts[parent]
        children = np.full((len(starts), offsets.max() + 1), -1, dtype=np.int64)
        children[parent, offsets] = np.arange(len(paths))
        self.children = torch.as_tensor(children, device=device)
        self.paths = torch.as_tensor(paths, device=device)
        self.first = torch.as_tensor(first, device=device)
        self.groups = groups
        self.order = np.argsort(groups, kind="stable")
        self.starts = np.r_[0, np.cumsum(np.bincount(groups))[:-1]]

    def log_mass(self, item_prob):
        mass = np.add.reduceat(item_prob[:, self.order], self.starts, axis=1)
        return torch.as_tensor(mass, device=self.paths.device).log()


def catalog_trie(model, items, device):
    tokens = np.array([model.tokenizer.item2tokens[item] for item in items], dtype=np.int64)
    previous = np.zeros(len(items), dtype=np.int64)
    levels = []
    for depth in range(1, tokens.shape[1] + 1):
        level = TrieLevel(tokens[:, :depth], previous, device)
        levels.append(level)
        previous = level.groups
    if len(levels[-1].paths) != len(items):
        raise ValueError("Beam search requires one complete SID per item")
    return levels


def next_log_p(model, encoded, mask, paths):
    batch, width, depth = paths.shape
    inputs = paths.new_zeros((batch * width, depth + 1))
    inputs[:, 1:] = paths.reshape(batch * width, depth)
    repeated = BaseModelOutput(last_hidden_state=encoded.repeat_interleave(width, dim=0))
    logits = model.t5(encoder_outputs=repeated, attention_mask=mask.repeat_interleave(width, dim=0),
                      decoder_input_ids=inputs, use_cache=False).logits[:, -1]
    return logits.log_softmax(-1).reshape(batch, width, -1)


@torch.inference_mode()
def beam_search(model, trie, ids, mask, item_prob, beam_size, weight, *, prior_enabled=True):
    """Score a prefix by its cumulative T5 log probability and its graph mass once."""
    batch = len(ids)
    encoded = model.t5.encoder(input_ids=ids, attention_mask=mask).last_hidden_state
    active = ids.new_zeros((batch, 1))
    paths = ids.new_empty((batch, 1, 0))
    path_log_p = encoded.new_zeros((batch, 1))
    for level in trie:
        children = level.children[active]
        # -1 pads child lists. Its temporary lookup is masked out before selection.
        token = level.paths[children, -1]
        next_p = next_log_p(model, encoded, mask, paths)
        expanded = path_log_p.unsqueeze(-1) + next_p.gather(2, token)
        log_mass = level.log_mass(item_prob).gather(1, children.flatten(1).clamp_min(0))
        if not prior_enabled:
            # Keep trie constraints and exclude observed items, without favoring larger subtrees.
            log_mass.masked_fill_(log_mass.isfinite(), 0.0)
        score = weight * expanded.flatten(1) + log_mass
        score.masked_fill_(children.flatten(1) < 0, -torch.inf)
        value, keep = score.topk(min(beam_size, len(level.paths)), dim=1)
        active = children.flatten(1).gather(1, keep).clamp_min(0)
        path_log_p = expanded.flatten(1).gather(1, keep).masked_fill(value.isneginf(), -torch.inf)
        paths = level.paths[active]
    eos = next_log_p(model, encoded, mask, paths)[:, :, model.tokenizer.eos_token]
    log_p = path_log_p + eos
    final_score, order = (value + weight * eos).topk(10, dim=1)
    if not torch.isfinite(final_score).all():
        raise ValueError("Fewer than ten valid completed paths")
    product = trie[-1].first[active.gather(1, order)]
    return product, log_p.gather(1, order), final_score


def generate(model, items, users, histories, prior, device):
    trie = catalog_trie(model, items, device)
    ids, masks = history_inputs(model, items, users, histories, device)
    weight = T5_WEIGHT if prior is not None else 1.0
    result = []
    for start in range(0, len(users), 32):
        batch = slice(start, start + 32)
        rows = histories[batch]
        mass = prior.score(rows) if prior is not None else np.ones((len(rows), len(items)), dtype=np.float32)
        mass[profile(rows, len(items)).nonzero()] = 0
        length = int(masks[batch].sum(1).max())
        x, mask = ids[batch, :length], masks[batch, :length]
        pred, log_p, scores = beam_search(model, trie, x, mask, mass, model.config["num_beams"], weight,
                                         prior_enabled=prior is not None)
        if start == 0:
            # Cross-check autoregressive accumulation against full, independent SID scoring.
            tokens = torch.as_tensor([model.tokenizer.item2tokens[item] for item in items], device=device)
            expected = score_paths(model, x, mask, tokens[pred])
            torch.testing.assert_close(log_p, expected, rtol=1e-5, atol=3e-5)
            graph = torch.as_tensor(mass, device=device).gather(1, pred).log()
            torch.testing.assert_close(scores, graph + weight * expected, rtol=1e-5, atol=3e-5)
        result.append((pred.cpu().numpy(), log_p.cpu().numpy(), scores.cpu().numpy()))
        if start % 4000 == 0:
            print(f"Decoded {start}/{len(users)} users", flush=True)
    return [np.concatenate(field) for field in zip(*result)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=("val", "test"))
    parser.add_argument("--prior", choices=("none", "flat", "tree"), default="tree")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    items, users, sequences, _ = load_data()
    model = load_model(args.device)
    depth = {"tree": 4, "flat": 0, "none": None}[args.prior]
    config = {"inputs": source_hashes(), "checkpoint": digest(RUN / "checkpoints/best.pth"),
              "beam_size": model.config["num_beams"], "prior_depth": depth,
              "t5_weight": T5_WEIGHT if depth is not None else 1.0,
              "prior_parameters": PRIOR_ARGS if depth is not None else {},
              "exclude_recent": MAX_HISTORY, "catalog_size": len(items)}
    name = f"beam-{args.prior}"
    RANK_DIR.mkdir(parents=True, exist_ok=True)
    if args.split == "test" and config != read(RANK_DIR / f"{name}-val.json")["config"]:
        raise ValueError("Use the validated model and decoding settings for test")
    prior = None
    if depth is not None:
        table = read(OUTPUT / "Beauty.sem_ids")
        codes = np.asarray([table[item] for item in items], dtype=np.int32)
        prior = build_prior([s[:-2] for s in sequences], codes, depth=depth, **PRIOR_ARGS)
    end = -2 if args.split == "val" else -1
    histories = [s[:end][-MAX_HISTORY:] for s in sequences]
    predictions, log_p, scores = generate(model, items, users, histories, prior, args.device)
    gold = np.asarray([seq[end] for seq in sequences])
    if args.split == "test":
        with np.load(RUN / "test-predictions.npz") as reference:
            np.testing.assert_array_equal(reference["user"], users)
            np.testing.assert_array_equal(reference["target_item_id"], gold + 1)
    metrics = summarize(predictions, gold)
    path = RANK_DIR / f"{name}-{args.split}"
    write_arrays(path.with_suffix(".npz"), user=users, target_item=gold, target_asin=np.asarray(items)[gold],
                 preds=predictions, t5_log_p=log_p, scores=scores)
    write_json(path.with_suffix(".json"), {"config": config, "split": args.split, "users": len(users),
                                          "metrics": metrics})
    print(metrics)


if __name__ == "__main__":
    main()
