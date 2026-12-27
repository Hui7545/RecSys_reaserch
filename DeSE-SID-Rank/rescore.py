"""Score retrieved products with the four-GPU TIGER model and freeze fusion on validation."""

import argparse
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from transformers.modeling_outputs import BaseModelOutput

from beauty_data import OUTPUT, ROOT, digest, load_data, read, source_hashes
from rank import RANK_DIR, summarize, verify_ranked_cache, write_arrays, write_json

sys.path.insert(1, str(ROOT.parent / "graph-informed-sids"))
from genrec.models.TIGER.model import TIGER
from genrec.tokenizer import BaseSIDTokenizer, EncoderDecoderTokenizerMixin


RUN = OUTPUT / "tiger/seed-42"
WEIGHTS = (0.0, 0.025, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 0.75, 1.0)


class CatalogTokenizer(EncoderDecoderTokenizerMixin, BaseSIDTokenizer):
    """Load the exported codebook through the original token and offset implementation."""


def load_model(device, folder=OUTPUT):
    run = folder / "tiger/seed-42"
    config = read(run / "effective-config.json")
    config["accelerator"] = None
    config["sem_ids_path"] = str(folder / "Beauty.sem_ids")
    directory = Path(config["cache_dir"]) / "AmazonReviews2014/Beauty/processed"
    mapping = read(directory / "id_mapping.json")
    data = SimpleNamespace(id_mapping=mapping, user2id=mapping["user2id"], item2id=mapping["item2id"])
    tokenizer = CatalogTokenizer(config, data)
    model = TIGER(config, data, tokenizer)
    checkpoint = run / "checkpoints/best.pth"
    if digest(checkpoint) != read(run / "command-result.json")["checkpoint"]["sha256"]:
        raise ValueError("T5 checkpoint differs from the selected run")
    if digest(folder / "Beauty.sem_ids") != config["sid_file"]["sha256"]:
        raise ValueError("SID table differs from the selected run")
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    return model.eval().to(device)


@torch.inference_mode()
def score_paths(model, input_ids, mask, candidate_tokens):
    """Reuse each history's encoded state across its candidate SID paths."""
    batch, width, digits = candidate_tokens.shape
    targets = candidate_tokens.reshape(batch * width, digits)
    eos = targets.new_full((len(targets), 1), model.tokenizer.eos_token)
    targets = torch.cat((targets, eos), dim=1)
    encoded = model.t5.encoder(input_ids=input_ids, attention_mask=mask).last_hidden_state
    repeated = BaseModelOutput(last_hidden_state=encoded.repeat_interleave(width, 0))
    logits = model.t5(encoder_outputs=repeated, attention_mask=mask.repeat_interleave(width, 0),
                      decoder_input_ids=model.t5._shift_right(targets), use_cache=False).logits
    scores = logits.log_softmax(-1).gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    return scores.sum(dim=1).reshape(batch, width)


def history_inputs(model, items, users, histories, device):
    # _tokenize_once treats the last entry as the training target. The placeholder
    # never enters the encoder, and its output label is discarded.
    examples = {"user": users, "item_seq": [[items[i] for i in s[-20:]] + [items[0]] for s in histories]}
    inputs = model.tokenizer.tokenize_function(examples, "val")
    ids = torch.as_tensor(inputs["input_ids"], device=device)
    masks = torch.as_tensor(inputs["attention_mask"], device=device)
    return ids, masks


def tiger_scores(model, items, users, histories, candidates, device):
    ids, masks = history_inputs(model, items, users, histories, device)
    catalog = torch.as_tensor([model.tokenizer.item2tokens[item] for item in items], device=device)
    paths = catalog[torch.as_tensor(candidates, device=device, dtype=torch.long)]
    results = []
    for start in range(0, len(histories), 16):
        batch = slice(start, start + 16)
        # Padding after EOS is masked. Trimming the unused batch tail saves cross-attention work.
        length = int(masks[batch].sum(1).max())
        scored = score_paths(model, ids[batch, :length], masks[batch, :length], paths[batch])
        results.append(scored.cpu().numpy())
        if start % 4000 == 0:
            print(f"Scored {start}/{len(users)} histories", flush=True)
    scores = np.concatenate(results)
    if not np.isfinite(scores).all():
        raise ValueError("TIGER produced a non-finite log probability")
    return scores


def combined(candidates, graph_score, log_p, weight):
    scores = graph_score + weight * log_p
    top = np.lexsort((candidates, -scores), axis=1)[:, :10]
    return np.take_along_axis(candidates, top, axis=1)


def select(candidates, scores, log_p, labels):
    # The standalone branch is reported separately. Choose the best nonzero
    # generator weight for the hybrid, including the small-weight regime.
    trials = []
    for weight in WEIGHTS:
        pred = combined(candidates, scores, log_p, weight)
        trials.append({"weight": weight, **summarize(pred, labels)})
    chosen = max(trials[1:], key=lambda trial: trial["ndcg@10"])
    return {"weight": chosen["weight"], "validation": trials}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=["val", "test"])
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    items, users, sequences, _ = load_data()
    candidate_digest = verify_ranked_cache(args.cache, args.split)
    candidate_path = args.cache / f"{args.split}-ranked.npz"
    with np.load(candidate_path) as archive:
        data = dict(archive)
    np.testing.assert_array_equal(data["user"], users)
    checksums = {"tree": digest(OUTPUT / "Beauty.sem_ids"), "ranker": digest(RANK_DIR / "graph.txt"),
                 "no_tree_features": digest(RANK_DIR / "no_tree_features.txt"),
                 "t5": digest(RUN / "checkpoints/best.pth")}
    if args.split == "test":
        frozen = read(RANK_DIR / "fusion.json")
        if checksums != frozen["models"] or source_hashes() != frozen["inputs"]:
            raise ValueError("Test scoring requires the same data and models selected on validation")
    else:
        frozen = {"selection": "full_validation_ndcg@10_best_positive_weight", "models": checksums,
                  "inputs": source_hashes(), "validation_candidates": candidate_digest}
    end = -2 if args.split == "val" else -1
    histories = [seq[:end] for seq in sequences]
    model = load_model(args.device)
    gold = np.array([seq[end] for seq in sequences])
    for variant, source, score in (("prior_t5", "tree_prior", "tree_log_p"), ("hybrid", "graph", "score")):
        candidates = data[source]
        log_p = tiger_scores(model, items, users, histories, candidates, args.device)
        if args.split == "val":
            frozen[variant] = select(candidates, data[score], log_p, gold)
        weight = frozen[variant]["weight"]
        data[variant] = combined(candidates, data[score], log_p, weight)
        data[variant + "_t5_log_p"] = log_p
        print(variant, "TIGER weight", weight, flush=True)
    if args.split == "val":
        write_json(RANK_DIR / "fusion.json", frozen)
    write_arrays(RANK_DIR / f"{args.split}-predictions.npz", **data,
                 target_item=gold, target_asin=np.asarray(items)[gold])
    if args.split == "test":
        with np.load(RUN / "test-predictions.npz") as original:
            np.testing.assert_array_equal(original["target_item_id"], gold + 1)
            np.testing.assert_array_equal(original["user"], users)
        metrics = {k: summarize(data[k], gold) for k in
                   ("flat", "tree_prior", "prior_t5", "no_tree_features", "graph", "hybrid")}
        metrics["tiger_beam20"] = read(RUN / "command-result.json")["test_results"]
        write_json(RANK_DIR / "test.json", metrics)
        print(metrics)


if __name__ == "__main__":
    main()
