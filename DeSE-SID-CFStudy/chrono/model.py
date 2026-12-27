"""Use a SID-GRU with order-invariant daily baskets and exact catalog ranking."""

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

PROBE_PATH = Path(__file__).resolve().parents[1] / "prefix/probe.py"
spec = spec_from_file_location("beauty_leave_two_sid_gru", PROBE_PATH)
reference = module_from_spec(spec)
sys.modules[spec.name] = reference
spec.loader.exec_module(reference)

SEEDS = reference.SEEDS
BATCH_SIZE = reference.BATCH_SIZE
EPOCHS = reference.EPOCHS
EMBEDDING = reference.EMBEDDING
HIDDEN = reference.HIDDEN
LR = reference.LR
WEIGHT_DECAY = reference.WEIGHT_DECAY
GRAD_CLIP = reference.GRAD_CLIP
save = reference.save
TOP_K = 10
DISCOUNTS = 1 / np.log2(np.arange(TOP_K) + 2)
IDEAL = np.r_[0.0, DISCOUNTS.cumsum()]


class BasketGRU(nn.Module):
    def __init__(self, widths):
        super().__init__()
        self.embeddings = nn.ModuleList(nn.Embedding(width + 1, EMBEDDING, padding_idx=width)
                                        for width in widths)
        self.encoder = nn.GRU(EMBEDDING * len(widths), HIDDEN, batch_first=True)
        self.prefix = nn.Linear(HIDDEN, widths[3])
        self.leaf = nn.Linear(HIDDEN, widths[4])
        self.bucket_bias = nn.Embedding(widths[3], widths[4])
        nn.init.zeros_(self.bucket_bias.weight)

    def forward(self, tokens, group, sizes, basket_by_step, lengths):
        embedded = torch.cat([space(tokens[:, depth]) for depth, space in enumerate(self.embeddings)], dim=1)
        combined = embedded.new_zeros((len(sizes), embedded.shape[1])).index_add_(0, group, embedded)
        daily = combined / sizes.clamp_min(1)[:, None]
        encoded, _ = self.encoder(daily[basket_by_step])
        last = encoded[torch.arange(len(encoded)), lengths - 1]
        return self.prefix(last), self.leaf(last)


def batch_baskets(history, lengths, split, catalog):
    """Gather and average just the distinct baskets required by this batch."""
    ids, inverse = np.unique(history, return_inverse=True)
    starts = split.basket_ptr[ids]
    sizes = split.basket_ptr[ids + 1] - starts
    group = np.repeat(np.arange(len(ids)), sizes)
    offsets = np.r_[0, sizes.cumsum()[:-1]]
    occurrence = np.arange(len(group)) + (starts - offsets)[group]
    tokens = catalog.tokens[split.baskets[occurrence]]
    return tokens, *(torch.from_numpy(x) for x in (group, sizes, inverse.reshape(history.shape), lengths))


def make_catalog(codes, widths):
    allowed = np.zeros((widths[3], widths[4]), dtype=bool)
    allowed[codes[:, 3], codes[:, 4]] = True
    return reference.Catalog(torch.from_numpy(np.vstack((codes, widths))), torch.from_numpy(allowed))


def fit(split, catalog, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = BasketGRU(catalog.tokens[-1].tolist())
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    train = split.train
    valid_bucket = catalog.allowed.any(dim=1)
    trace = []
    for epoch in range(1, EPOCHS + 1):
        start = time.monotonic()
        totals = torch.zeros(2)
        groups = reference.batches(train.length, rng)
        for rows, bound in groups:
            optimizer.zero_grad(set_to_none=True)
            length = train.length[rows]
            batch = batch_baskets(train.history[rows, :bound], length, split, catalog)
            bucket, leaf = catalog.tokens[train.target[rows], 3:].T
            prefix_logits, leaf_logits = model(*batch)
            prefix_logits = prefix_logits.masked_fill(~valid_bucket, -torch.inf)
            leaf_logits = (leaf_logits + model.bucket_bias(bucket)).masked_fill(~catalog.allowed[bucket], -torch.inf)
            prefix_loss = F.cross_entropy(prefix_logits, bucket)
            leaf_loss = F.cross_entropy(leaf_logits, leaf)
            (prefix_loss + leaf_loss).backward()
            nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            optimizer.step()
            totals += torch.stack((prefix_loss.detach(), leaf_loss.detach())) * len(rows)
        prefix, leaf = (totals / len(train.target)).tolist()
        seconds = time.monotonic() - start
        if not np.isfinite(prefix + leaf):
            raise RuntimeError("Nonfinite training loss")
        trace.append(dict(epoch=epoch, steps=len(groups), prefix_nats=prefix, leaf_nats=leaf, seconds=seconds))
        print(f"  epoch {epoch}/{EPOCHS} train NLL {prefix + leaf:.5f} ({seconds:.1f} s)", flush=True)
    return model, trace


def top_items(scores):
    """Break score ties by the ASIN order of catalog columns."""
    scores_top, top = scores.topk(TOP_K + 1, dim=1)
    ids = top[:, :TOP_K].sort(dim=1).values
    positions = scores.gather(1, ids).argsort(dim=1, descending=True, stable=True)
    ids = ids.gather(1, positions)
    tied = scores_top[:, TOP_K - 1] == scores_top[:, TOP_K]
    if tied.any():
        ids[tied] = scores[tied].argsort(dim=1, descending=True, stable=True)[:, :TOP_K]
    return ids


def measure(top, test):
    matches = top[test.owner] == test.targets[:, None]
    hit = matches.any(axis=1)
    target_rank = matches.argmax(axis=1) + 1
    target_rank[~hit] = 0
    gains = np.where(hit, DISCOUNTS[target_rank - 1], 0)
    n_users = len(test.users)
    dcg = np.bincount(test.owner, weights=gains, minlength=n_users)
    hits = np.bincount(test.owner, weights=hit, minlength=n_users)
    available = np.bincount(test.owner, minlength=n_users)
    return dict(user=test.users, first_future_day=test.days, available=available, all_targets=test.all_target_count,
                user_relation=test.user_relation, target_item=test.targets, target_user_row=test.owner,
                target_relation=test.target_relation, top10_item=top, target_rank10=target_rank,
                ndcg10=dcg / IDEAL[np.minimum(available, TOP_K)], recall10=hits / available, hit10=hits > 0,
                ndcg10_all_targets=dcg / IDEAL[np.minimum(test.all_target_count, TOP_K)],
                recall10_all_targets=hits / test.all_target_count)


@torch.inference_mode()
def evaluate(model, split, catalog):
    model.eval()
    test = split.test
    recommendation = []
    for start in range(0, len(test.users), BATCH_SIZE):
        stop = min(start + BATCH_SIZE, len(test.users))
        history, lengths = test.history[start:stop], test.length[start:stop]
        batch = batch_baskets(history[:, :lengths.max()], lengths, split, catalog)
        prefix, leaf = model(*batch)
        _, scores, _ = reference.catalog_log_scores(prefix, leaf, catalog, model.bucket_bias.weight)
        seen = test.seen[test.seen_ptr[start]:test.seen_ptr[stop]]
        user_rows = np.repeat(np.arange(stop - start), np.diff(test.seen_ptr[start:stop + 1]))
        scores[user_rows, seen] = -torch.inf
        recommendation.append(top_items(scores).numpy())
    return measure(np.concatenate(recommendation), test)
