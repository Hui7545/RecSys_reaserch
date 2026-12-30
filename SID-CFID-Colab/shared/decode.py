"""Catalog trie and next-token scoring from DeSE-SID-Rank/decode.py."""

import numpy as np
import torch
from transformers.modeling_outputs import BaseModelOutput


class TrieLevel:
    """Each node has a unique token path and a contiguous block of descendant items."""

    def __init__(self, tokens, previous, device):
        paths, first, groups = np.unique(tokens, axis=0, return_index=True, return_inverse=True)
        groups = groups.ravel()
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
