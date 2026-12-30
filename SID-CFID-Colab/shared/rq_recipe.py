"""Stabilized RQ-VAE recipe from train_beauty_rqvae.py."""

from dataclasses import dataclass
import math

import numpy as np
import torch

from .rq_vae.modules.quantize import QuantizeForwardMode


MODEL = dict(input_dim=768, hidden_dims=[512, 256, 128], embed_dim=32, codebook_size=256,
             n_layers=3, n_cat_features=0, commitment_weight=0.25, codebook_kmeans_init=False,
             codebook_mode=QuantizeForwardMode.ROTATION_TRICK, mlp_activation="silu",
             decoder_output_normalize=True)


@dataclass(frozen=True)
class Recipe:
    batch_size: int
    learning_rate: float
    weight_decay: float = 1e-2
    warm_steps: int = 0
    warm_lr: float = 7.5e-4
    refresh_every: int = 0
    min_train_hits: int = 2
    max_refresh: int = 256
    refresh_until: int = 0
    lr_ramp: int = 0
    estimator: str = "rotation"
    code_reconstruction_weight: float = 0.0
    pca_skip: bool = False
    decoder_noise: float = 0.0
    mixup_weight: float = 0.0


STABILIZED = Recipe(256, 2e-4, warm_steps=2500, refresh_every=500, lr_ramp=300)


def nearest(x, codes):
    # x.norm() ** 2 cancels in the nearest-code search.
    return (2 * x @ codes.T - codes.square().sum(dim=1)).argmax(dim=1)


@torch.no_grad()
def initialize_codebooks(model, x, generator, iterations=50):
    residual = model.encode(x)
    for layer in model.layers:
        n = layer.n_embed
        centers = residual[torch.randperm(len(residual), device=x.device, generator=generator)[:n]].clone()
        labels = torch.arange(n, device=x.device)
        for _ in range(iterations):
            ids = nearest(residual, centers)
            assigned = (ids[:, None] == labels[None, :]).to(residual.dtype)
            count = assigned.sum(0)
            means = (assigned.T @ residual) / count.clamp_min(1)[:, None]
            # Reseed empty groups without replacing other centers.
            empty = count == 0
            if empty.any():
                distances = (residual - centers[ids]).square().sum(1)
                choices = distances.topk(n).indices
                means = torch.where(empty[:, None], residual[choices], means)
            if torch.equal(centers, means):
                break
            centers = means
        layer.weight.copy_(centers)
        residual = residual - centers[nearest(residual, centers)]


@torch.no_grad()
def refresh_codes(model, x, optimizer, generator, min_hits, max_refresh):
    residual = model.encode(x)
    refreshed = []
    for layer in model.layers:
        weight = layer.weight
        ids = nearest(residual, weight)
        counts = torch.bincount(ids, minlength=layer.n_embed)
        unassigned = (counts < min_hits).nonzero().flatten()
        if len(unassigned) > max_refresh:
            unassigned = unassigned[counts[unassigned].argsort(stable=True)[:max_refresh]]
        if len(unassigned):
            hard = (residual - weight[ids]).square().sum(1)
            probabilities = hard * counts[ids].float().sqrt() + 1e-20
            chosen = torch.multinomial(probabilities, len(unassigned), replacement=False, generator=generator)
            weight.index_copy_(0, unassigned, residual[chosen])
            state = optimizer.state[weight]
            for key in ("exp_avg", "exp_avg_sq"):
                if key in state:
                    state[key].index_fill_(0, unassigned, 0)
            ids = nearest(residual, weight)
        refreshed.append(len(unassigned))
        residual = residual - weight[ids]
    return refreshed


def batches(n, batch_size, seed, device):
    rng = torch.Generator().manual_seed(seed)
    while True:
        ix = torch.randperm(n, generator=rng)
        pad = (-n) % batch_size
        if pad:
            ix = torch.cat((ix, ix.repeat(math.ceil(pad / n))[:pad]))
        yield from ix.to(device).split(batch_size)


def id_stats(ids, codebook_size):
    counts = np.stack([np.bincount(col, minlength=codebook_size) for col in ids.T])
    p = counts / len(ids)
    # 0 log 0 = 0.
    exp_h = np.exp(-(p * np.log(np.where(p > 0, p, 1))).sum(axis=1))
    _, groups = np.unique(ids, axis=0, return_counts=True)
    return dict(active=(counts > 0).sum(axis=1).tolist(), perplexity=exp_h.tolist(),
                top1=(counts.max(axis=1)/len(ids)).tolist(), unique_triplets=len(groups),
                largest_collision_group=int(groups.max()), excess_collision_fraction=1-len(groups)/len(ids))
