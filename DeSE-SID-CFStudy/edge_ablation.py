"""Vary only the history prior for the frozen mixed-graph DeSE checkpoint."""

import argparse

import numpy as np
import torch

from decode_study import FOLDERS, OUTPUT, levels_for_items, trace
from beauty_data import CACHE, digest, load_data, read
from decode import PRIOR_ARGS, T5_WEIGHT
from hierarchy import build_training_graph
from prior import MAX_HISTORY, TreePrior, _transition_graph, build_prior
from rank import summarize, write_arrays, write_json
from ranking import profile
from rescore import history_inputs, load_model


VARIANTS = ("popular", "binary", "counts", "directional")


def make_prior(variant, sequences, n_items):
    train = [row[:-2] for row in sequences]
    # Use the very same count matrix as the upstream DeSE experiment.
    counts, stats = build_training_graph(read(CACHE / "Beauty.inter.json"), n_items)
    check = _transition_graph(train, n_items, 1, 0.5, 1.0)
    if (check != counts).nnz:
        raise ValueError("DeSE and Rank training edges differ")
    args = {**PRIOR_ARGS, "max_lag": 1}
    if variant == "directional":
        return build_prior(train, np.zeros((n_items, 5)), depth=0, **args), stats
    if variant == "binary":
        counts.data.fill(1)
    elif variant == "popular":
        counts = counts * 0
        counts.eliminate_zeros()
    elif variant != "counts":
        raise ValueError(variant)
    # Match the depth-zero prior exactly, including the same popularity backoff.
    popularity = np.bincount(np.concatenate(train), minlength=n_items).astype(np.float32) + 0.5
    popularity /= popularity.sum()
    denominator = np.asarray(counts.sum(axis=1)).ravel() + args["smoothing"]
    direct = counts.multiply(1.0 / denominator[:, None]).tocsr()
    backoff = (args["smoothing"] / denominator)[:, None]
    prior = TreePrior(popularity, args["recency"], np.zeros(n_items, dtype=int), backoff, direct)
    if variant == "counts":
        args["reverse_weight"] = 1.0
        ref = build_prior(train, np.zeros((n_items, 5)), depth=0, **args)
        np.testing.assert_array_equal(prior.score(train[:64]), ref.score(train[:64]))
    return prior, stats


@torch.inference_mode()
def evaluate(variant, device, split):
    items, users, sequences, _ = load_data()
    model = load_model(device, FOLDERS["dese"])
    tokens = np.array([model.tokenizer.item2tokens[item] for item in items], dtype=np.int64)
    trie, log_count = levels_for_items(tokens, device)
    prior, stats = make_prior(variant, sequences, len(items))
    end = -2 if split == "val" else -1
    histories = [s[:end][-MAX_HISTORY:] for s in sequences]
    target = np.array([s[end] for s in sequences])
    ids, masks = history_inputs(model, items, users, histories, device)
    predictions, alive = [], []
    for start in range(0, len(users), 32):
        batch = slice(start, start + 32)
        mass = prior.score(histories[batch])
        if variant == "popular":
            # Remove tiny float32 differences from summing identical rows.
            mass[:] = prior.catalog_mass
        mass[profile(histories[batch], len(items)).nonzero()] = 0
        length = int(masks[batch].sum(dim=1).max())
        x, mask = ids[batch, :length], masks[batch, :length]
        encoded = model.t5.encoder(input_ids=x, attention_mask=mask).last_hidden_state
        candidates, _, score, keep = trace(model, trie, log_count, encoded, mask, mass, target[batch], True)
        preds = candidates.gather(1, score.topk(10, dim=1).indices).cpu().numpy()
        if (np.take_along_axis(mass, preds, axis=1) <= 0).any():
            raise ValueError("Ineligible prediction")
        predictions.append(preds)
        alive.append(keep.cpu().numpy())
    preds, alive = np.concatenate(predictions), np.concatenate(alive)
    out = OUTPUT / f"edge-{variant}-{split}"
    OUTPUT.mkdir(exist_ok=True)
    write_arrays(out.with_suffix(".npz"), preds=preds, alive=alive, target=target, users=users)
    result = {"variant": variant, "split": split, "metrics": summarize(preds, target),
              "alive": alive.sum(axis=0).tolist(), "training_graph": stats,
              "smoothing": PRIOR_ARGS["smoothing"], "recency": PRIOR_ARGS["recency"],
              "max_lag": 0 if variant == "popular" else 1,
              "reverse_weight": PRIOR_ARGS["reverse_weight"] if variant == "directional" else 1.0,
              "t5_weight": T5_WEIGHT, "history": MAX_HISTORY, "beam_width": model.config["num_beams"],
              "checkpoint": digest(FOLDERS["dese"] / "tiger/seed-42/checkpoints/best.pth"),
              "codebook": digest(FOLDERS["dese"] / "Beauty.sem_ids")}
    write_json(out.with_suffix(".json"), result)
    print(split, variant, result["metrics"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=VARIANTS)
    parser.add_argument("--device", default="cuda:0")
    options = parser.parse_args()
    for split in ("val", "test"):
        evaluate(options.variant, options.device, split)
