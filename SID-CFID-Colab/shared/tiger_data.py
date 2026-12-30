"""Tokenization for the fixed four-digit RQ-VAE SID table."""

from dataclasses import dataclass

import numpy as np
import torch

from .data import MAX_HISTORY, dataset_name, digest, read_json


@dataclass
class CalendarTokenizer:
    item2tokens: dict
    base_user_token: int
    n_user_tokens: int
    n_digit: int = 4
    padding_token: int = 0

    @property
    def eos_token(self):
        return self.base_user_token + self.n_user_tokens

    @property
    def vocab_size(self):
        return self.eos_token + 1

    @property
    def max_token_seq_len(self):
        return MAX_HISTORY * self.n_digit + 2


def load_tokenizer(data, config, archive):
    path = archive / "calendar_rq" / f"{dataset_name(data.metadata)}.sem_ids"
    manifest = read_json(path.with_name("training.json"))
    inputs = archive / "inputs/manifest.json"
    if (manifest["protocol"] != "strict_global_calendar"
            or manifest["cutoff_utc"] != data.metadata["train_end_exclusive_utc"]
            or manifest["codebook_design_sha256"] != data.metadata["codebook_design_sha256"]
            or manifest["input_manifest_sha256"] != digest(inputs)
            or manifest["catalog_items"] != len(data.split.items)
            or manifest["sid_sha256"] != digest(path)):
        raise ValueError("The RQ-VAE codebook does not match this training split")
    table = read_json(path)
    codes = np.asarray(list(table.values()))
    widths = manifest["widths"]
    if (list(table) != data.split.items or codes.shape != (len(data.split.items), 4)
            or codes.dtype.kind not in "iu" or codes.min() < 0
            or (codes.max(axis=0) + 1).tolist() != widths
            or len(np.unique(codes, axis=0)) != len(data.split.items)):
        raise ValueError("Expected a unique four-digit SID for every training item in catalog order")
    codebook_sizes = [*widths[:-1], widths[-1] + max(0, 1535 - sum(widths))]
    offsets = 1 + np.r_[0, np.cumsum(codebook_sizes[:-1])]
    tokens = codes + offsets
    item2tokens = dict(zip(table, map(tuple, tokens.tolist()), strict=True))
    tokenizer = CalendarTokenizer(item2tokens, 1 + sum(codebook_sizes), config["n_user_tokens"])
    config = {**config, "accelerator": None, "sem_ids_path": str(path), "rq_n_codebooks": 4,
              "rq_codebook_size": codebook_sizes, "deduplicate_on_creation": False,
              "deduplicate_on_load": False, "share_n_codebooks": 1, "max_item_seq_len": MAX_HISTORY}
    return tokenizer, config, widths


def catalog_tokens(data, tokenizer):
    return torch.as_tensor([tokenizer.item2tokens[item] for item in data.split.items], dtype=torch.long)


def user_tokens(tokenizer, user_ids):
    return tokenizer.base_user_token + user_ids % tokenizer.n_user_tokens


def make_batch(history, lengths, user_tokens, split, tokens, device):
    """Gather the distinct day baskets needed by one minibatch."""

    history = history[:, :int(lengths.max())]
    ids, inverse = np.unique(history, return_inverse=True)
    starts = split.basket_ptr[ids]
    sizes = split.basket_ptr[ids + 1] - starts
    group = np.repeat(np.arange(len(ids)), sizes)
    offsets = np.r_[0, sizes.cumsum()[:-1]]
    item = split.baskets[np.arange(len(group)) + (starts - offsets)[group]]
    return dict(item_tokens=tokens[item].to(device), group=torch.as_tensor(group, device=device),
                sizes=torch.as_tensor(sizes, device=device), history=torch.as_tensor(inverse.reshape(history.shape), device=device),
                lengths=torch.as_tensor(lengths, device=device), user_tokens=torch.as_tensor(user_tokens, device=device))


def basket_inputs(embedding, batch, eos_token):
    """Average each SID position per day and surround the days with user and EOS."""

    items = embedding(batch["item_tokens"])
    sizes = batch["sizes"]
    pooled = items.new_zeros((len(sizes), *items.shape[1:])).index_add_(0, batch["group"], items)
    daily = pooled / sizes.clamp_min(1)[:, None, None]
    history = daily[batch["history"]].flatten(1, 2)
    user = embedding(batch["user_tokens"][:, None])
    extra = history.new_zeros((len(history), 1, history.shape[-1]))
    inputs = torch.cat((user, history, extra), dim=1)
    positions = batch["lengths"] * items.size(1) + 1
    seq = torch.arange(inputs.size(1), device=inputs.device)[None, :]
    eos = embedding(batch["user_tokens"].new_full((1,), eos_token))
    inputs = torch.where((seq == positions[:, None])[:, :, None], eos, inputs)
    return inputs, (seq <= positions[:, None]).long()
