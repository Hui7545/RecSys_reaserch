"""Evaluate native and catalog TIGER decoding on multi-target calendar queries."""

import numpy as np
import torch
from torch.nn.functional import pad
from transformers.modeling_outputs import BaseModelOutput

from .decode import catalog_trie, next_log_p
from .metrics import TOP_K, measure


TEST_FIELDS = {
    "user_id": "users", "first_future_day": "days", "target_item": "targets",
    "target_user_row": "owner", "target_relation": "target_relation",
    "user_relation": "user_relation", "all_targets": "all_target_count",
}
METRICS = ("ndcg10", "recall10", "hit10", "ndcg10_all_targets", "recall10_all_targets")


def native_paths(model, encoded, mask):
    """Mirror TIGER's native generation and extract its fixed number of SID digits."""
    digits = model.tokenizer.n_digit
    # Generation expands the encoder output object across beams in place.
    sequences = model.t5.generate(
        encoder_outputs=BaseModelOutput(last_hidden_state=encoded), attention_mask=mask,
        max_new_tokens=digits + 1, num_beams=model.config["num_beams"],
        num_return_sequences=TOP_K, return_dict_in_generate=False, use_cache=True,
    )
    paths = sequences.reshape(len(mask), TOP_K, -1)[..., 1:digits + 1]
    return pad(paths, (0, digits - paths.size(-1))).cpu().numpy()


def catalog_beams(model, trie, encoded, mask, allowed, *, prior=None, weight=0.0):
    """Return completed beam items and their T5 and fused log scores."""
    batch, width = len(mask), model.config["num_beams"]
    active = mask.new_zeros((batch, 1), dtype=torch.long)
    paths = active.new_empty((batch, 1, 0))
    path_score = encoded.new_zeros((batch, 1))
    for depth, level in enumerate(trie):
        children = level.children[active]
        token = level.paths[children, -1]
        log_prob = next_log_p(model, encoded, mask, paths)
        expanded = (path_score.unsqueeze(-1) + log_prob.gather(2, token)).flatten(1)
        flat = children.flatten(1)
        index = flat.clamp_min(0)
        valid = (flat >= 0) & allowed[depth].gather(1, index)
        # Apply the current prefix prior once; only the T5 score carries forward.
        score = expanded if prior is None else expanded + weight * prior[depth].gather(1, index)
        score.masked_fill_(~valid, -torch.inf)
        value, keep = score.topk(min(width, len(level.paths)), dim=1)
        path_score = expanded.gather(1, keep).masked_fill(value.isneginf(), -torch.inf)
        active = flat.gather(1, keep).clamp_min(0)
        paths = level.paths[active]
    eos = next_log_p(model, encoded, mask, paths)[..., model.tokenizer.eos_token]
    return trie[-1].first[active], path_score + eos, value + eos


def catalog_paths(model, trie, encoded, mask, available):
    """Keep the best prefixes with an unseen descendant, then score completed paths with EOS."""
    allowed = [level.log_mass(available).isfinite() for level in trie]
    items, _, scores = catalog_beams(model, trie, encoded, mask, allowed)
    score, order = scores.topk(TOP_K, dim=1)
    if not score.isfinite().all():
        raise ValueError("Catalog decoding did not produce ten eligible paths")
    return items.gather(1, order).cpu().numpy()


def diagnostics(top, test):
    invalid = int(np.count_nonzero(top < 0))
    seen = sum(np.isin(row, test.seen[lo:hi]).sum() for row, lo, hi in
               zip(top, test.seen_ptr[:-1], test.seen_ptr[1:], strict=True))
    ordered = np.sort(top, axis=1)
    repeats = int(np.count_nonzero((ordered[:, 1:] == ordered[:, :-1]) & (ordered[:, 1:] >= 0)))
    return dict(invalid_positions=invalid, seen_positions=int(seen), repeated_positions=repeats)


def score_predictions(top, test):
    values = measure(top, test)
    scores = {name: float(values[name].mean()) for name in METRICS}
    scores.update(diagnostics(top, test), hits=int(np.count_nonzero(values["target_rank10"])))
    return scores, {name: values[name] for name in (*METRICS, "top10_item", "target_rank10")}


def native_items(paths, token_to_item):
    """Resolve complete catalog paths and map all other beam slots to -1."""
    return np.asarray([[token_to_item.get(tuple(path), -1) for path in row]
                       for row in paths.tolist()], dtype=np.int32)


@torch.inference_mode()
def evaluate(model, test, encode, items, *, batch_size=32, catalog=False):
    """Run Beam-20 on one cohort. encode(start, stop) returns encoder states and a mask."""
    model.eval()
    if model.config["num_beams"] != 20:
        raise ValueError("Expected beam width 20 for the calendar comparison")
    token_to_item = {tuple(model.tokenizer.item2tokens[item]): i for i, item in enumerate(items)}
    if len(token_to_item) != len(items):
        raise ValueError("Calendar evaluation requires a unique complete SID per catalog item")
    native, constrained, raw = [], [], []
    trie = None
    for start in range(0, len(test.users), batch_size):
        stop = min(start + batch_size, len(test.users))
        encoded, mask = encode(start, stop)
        if not isinstance(encoded, torch.Tensor):
            encoded = encoded.last_hidden_state
        if encoded.shape[:2] != mask.shape or len(mask) != stop - start:
            raise ValueError("Encoder outputs do not align with the chronological query batch")
        paths = native_paths(model, encoded, mask)
        native.append(native_items(paths, token_to_item))
        raw.append(paths)
        if catalog:
            if trie is None:
                trie = catalog_trie(model, items, encoded.device)
            available = np.ones((stop - start, len(items)), dtype=np.float32)
            ptr = test.seen_ptr[start:stop + 1]
            rows = np.repeat(np.arange(stop - start), np.diff(ptr))
            available[rows, test.seen[ptr[0]:ptr[-1]]] = 0
            constrained.append(catalog_paths(model, trie, encoded, mask, available))
    rankings = {"native": np.concatenate(native)}
    if catalog:
        rankings["catalog"] = np.concatenate(constrained)
    metrics = {}
    arrays = {name: getattr(test, field) for name, field in TEST_FIELDS.items()}
    arrays.update(native_sid_tokens=np.concatenate(raw), seen=test.seen, seen_ptr=test.seen_ptr)
    for name, top in rankings.items():
        metrics[name], values = score_predictions(top, test)
        if name == "catalog" and any(metrics[name][key] for key in
                                      ("invalid_positions", "seen_positions", "repeated_positions")):
            raise ValueError("Catalog predictions must be unique, legal, and outside the seen history")
        arrays.update({f"{name}_{key}": value for key, value in values.items()})
    return metrics, arrays
