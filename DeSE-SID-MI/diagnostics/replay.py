"""Trace active beams and teacher-forced token losses in the archived TIGER checkpoints."""

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
import transformers

from codebooks import BASE_RUN, HERE, MI_RUN

sys.path.insert(0, str(HERE.parents[1] / "graph-informed-sids"))
from genrec.models.TIGER.model import TIGER
from genrec.tokenizer import BaseSIDTokenizer, EncoderDecoderTokenizerMixin


class CachedTokenizer(EncoderDecoderTokenizerMixin, BaseSIDTokenizer):
    """Use the same GrIS tokenization, with precomputed item codes only."""


def read(path):
    return json.loads(path.read_text())


def load_run(folder, device):
    run = folder / "tiger/seed-42"
    config = read(run / "effective-config.json")
    assert config["software"]["transformers"] == transformers.__version__
    config["accelerator"] = None
    config["sem_ids_path"] = str(folder / "Beauty.sem_ids")
    processed = Path(config["cache_dir"]) / "AmazonReviews2014/Beauty/processed"
    mapping = read(processed / "id_mapping.json")
    records = read(processed / "all_seqs.json")
    dataset = SimpleNamespace(id_mapping=mapping, user2id=mapping["user2id"], item2id=mapping["item2id"])
    tokenizer = CachedTokenizer(config, dataset)
    model = TIGER(config, dataset, tokenizer)
    checkpoint = run / "checkpoints/best.pth"
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    assert digest == read(run / "command-result.json")["checkpoint"]["sha256"]
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    return model.eval().to(device), records


@torch.inference_mode()
def trace(model, batch):
    labels = batch["labels"][:, :-1]
    logits = model(batch).logits[:, :-1]
    bits = -logits.log_softmax(-1).gather(-1, labels.unsqueeze(-1)).squeeze(-1) / math.log(2)
    top1 = logits.argmax(-1).eq(labels)
    survival = []
    next_beams = model.t5._get_running_beams_for_next_iteration

    def observe(*args, **kwargs):
        result = next_beams(*args, **kwargs)
        depth = len(survival) + 1
        if depth <= labels.size(1):
            # The first column is the decoder start token. Skip the final EOS step.
            active = result[0][:, :, 1:depth + 1]
            match = (active == labels[:, None, :depth]).all(dim=-1)
            survival.append(match.any(dim=1))
        return result

    with patch.object(model.t5, "_get_running_beams_for_next_iteration", observe):
        pred = model.generate(batch, n_return_sequences=10)["preds"]
    survived = torch.stack(survival, dim=1)
    assert survived.shape == labels.shape
    hit = (pred == labels[:, None, :]).all(-1)
    return bits, top1, survived, hit, pred


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=["base", "mi"])
    parser.add_argument("split", choices=["val", "test"])
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--beams", type=int, default=20)
    args = parser.parse_args()
    folder = BASE_RUN if args.variant == "base" else MI_RUN
    run = folder / "tiger/seed-42"
    model, records = load_run(folder, args.device)
    original_beams = model.config["num_beams"]
    model.config["num_beams"] = args.beams
    selected = read(run / "validation-users.json")
    users = list(records)
    selection = np.array(selected["indices"])
    assert [users[i] for i in selection] == selected["users"]
    examples = {"user": users, "item_seq": [rec["item"] for rec in records.values()]}
    if args.split == "val":
        examples["item_seq"] = [seq[:-1] for seq in examples["item_seq"]]
    tokens = model.tokenizer.tokenize_function(examples, args.split)
    tensors = {key: torch.tensor(value, device=args.device) for key, value in tokens.items()}
    if args.split == "test":
        with np.load(run / "test-predictions.npz") as saved:
            np.testing.assert_array_equal(saved["user"], users)
            np.testing.assert_array_equal(saved["target_sid_tokens"], tensors["labels"].cpu().numpy())
            reference = saved["preds"]
    batch_size = model.config["local_eval_batch_size"]
    outputs = []
    for start in range(0, len(users), batch_size):
        batch = {key: value[start:start + batch_size] for key, value in tensors.items()}
        outputs.append(tuple(x.cpu().numpy() for x in trace(model, batch)))
        if start % 4000 == 0:
            print(args.variant, args.split, start, len(users), flush=True)
    bits, top1, survival, hit, pred = [np.concatenate(rows) for rows in zip(*outputs)]
    assert not (survival[:, 1:] & ~survival[:, :-1]).any()
    assert not (hit.any(axis=1) & ~survival[:, -1]).any()
    discount = 1 / np.log2(np.arange(2, 12))
    ndcg = hit @ discount
    if args.split == "test" and args.beams == original_beams:
        truth = tensors["labels"][:, None, :-1].cpu().numpy()
        np.testing.assert_array_equal(hit, (reference == truth).all(axis=2))
        print("exact candidate matches", (pred == reference).all(axis=-1).sum(), hit.size)
    elif args.split == "val" and args.beams == original_beams:
        best = read(run / "command-result.json")["best_val_score"]
        np.testing.assert_allclose(ndcg[selection].mean(), best, atol=1e-7)
    out = HERE / "results"
    out.mkdir(exist_ok=True)
    suffix = "" if args.beams == original_beams else f"-beam{args.beams}"
    target = out / f"replay-{args.variant}-{args.split}{suffix}.npz"
    tmp = target.with_suffix(".part.npz")
    np.savez_compressed(tmp, bits=bits, top1=top1, survival=survival, hit=hit, ndcg=ndcg, selection=selection)
    tmp.replace(target)
    print("wrote", target.name, "survival", survival.mean(axis=0), "ndcg", ndcg.mean())

if __name__ == "__main__":
    main()
