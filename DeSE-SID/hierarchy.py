"""Fit one bottom-up DeSE hierarchy on the Beauty training graph."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
import torch
from torch.nn import functional as F

from beauty import TRAIN_HOLDOUT
from dese import DeSE, assignment_regularization, direct_assignments, edge_cross_entropy, structural_entropy
from export_sid import encode_prefixes


# Alternative structural losses return the SE, an extra scalar loss, and diagnostics.
StructureObjective = Callable[
    [torch.Tensor, list[torch.Tensor]], tuple[torch.Tensor, torch.Tensor | float, dict]
]


@dataclass(frozen=True)
class TrainConfig:
    seed: int = 42
    epochs: int = 600
    lr: float = 0.001
    hidden_dim: int = 64
    widths: tuple[int, ...] = (1224, 216, 36, 6)
    neighbors: int = 3
    semantic_weight: float = 0.4
    se_weight: float = 0.2
    link_weight: float = 0.5
    dropout: float = 0.05
    init_steps: int = 12
    temperature: float = 0.025
    final_temperature: float = 0.004
    balance_weight: float = 0.35
    entropy_weight: float = 0.08

    def __post_init__(self):
        if len(self.widths) != 4 or any(x < 1 for x in self.widths):
            raise ValueError("Supply four positive cluster counts, finest first")
        if any(coarse > fine for fine, coarse in zip(self.widths, self.widths[1:])):
            raise ValueError("Bottom-up cluster counts must be non-increasing")
        if min(self.epochs, self.hidden_dim) < 1 or self.neighbors < 0:
            raise ValueError("Epochs and dimension must be positive, neighbors nonnegative")
        if not math.isfinite(self.lr) or self.lr <= 0 or not 0 <= self.dropout < 1:
            raise ValueError("Expected a positive learning rate and dropout in [0, 1)")
        if self.init_steps < 0:
            raise ValueError("Prototype initialization steps must be nonnegative")
        if not all(math.isfinite(t) and t > 0 for t in (self.temperature, self.final_temperature)):
            raise ValueError("Assignment temperatures must be finite and positive")
        weights = (self.semantic_weight, self.se_weight, self.link_weight, self.balance_weight, self.entropy_weight)
        if any(not math.isfinite(x) or x < 0 for x in weights) or self.se_weight == 0:
            raise ValueError("SE weight must be positive. Other weights must be finite and nonnegative")


def build_text_graph(text: np.ndarray, neighbors: int) -> tuple[sp.csr_matrix, np.ndarray]:
    """Exact cosine neighbors of the original, uncentered catalog embeddings."""
    n = len(text)
    if not 0 < neighbors < n:
        raise ValueError("Text graph requires 1 <= neighbors < catalog size")
    unit = text.astype(np.float64)
    norms = np.linalg.norm(unit, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or (norms == 0).any():
        raise ValueError("Cosine neighbors require finite, nonzero text vectors")
    unit /= norms
    indices = np.empty((n, neighbors), dtype=np.int64)
    for start in range(0, n, 256):
        stop = min(start + 256, n)
        scores = unit[start:stop] @ unit.T
        rows = np.arange(stop - start)
        scores[rows, start + rows] = -np.inf
        # argmax resolves ties by the lowest catalog index, also at the cutoff.
        for rank in range(neighbors):
            chosen = scores.argmax(axis=1)
            indices[start:stop, rank] = chosen
            scores[rows, chosen] = -np.inf
    directed = sp.csr_matrix((np.ones(indices.size, dtype=np.float32), indices.ravel(),
                              np.arange(n + 1) * neighbors), shape=(n, n))
    graph = (directed + directed.T) * 0.5
    graph.sort_indices()
    return graph, indices


def build_training_graph(
    sequences: dict[str, list[int]], n_items: int, *, return_directed: bool = False,
) -> tuple[sp.csr_matrix, dict] | tuple[sp.csr_matrix, dict, sp.csr_matrix]:
    """Keep only adjacent pairs within each user's training prefix, with multiplicity."""
    seen = np.zeros(n_items, dtype=bool)
    sources, targets = [], []
    n_train = 0
    for sequence in sequences.values():
        train = sequence[:-TRAIN_HOLDOUT]
        seen[train] = True
        n_train += len(train)
        sources.extend(train[:-1])
        targets.extend(train[1:])

    weights = np.ones(len(sources), dtype=np.float32)
    directed = sp.csr_matrix((weights, (sources, targets)), shape=(n_items, n_items))
    graph = directed + directed.T
    graph.setdiag(0)
    graph.eliminate_zeros()
    graph.sort_indices()
    stats = {
        "users": len(sequences),
        "items": n_items,
        "interactions": sum(map(len, sequences.values())),
        "train_interactions": n_train,
        "validation_targets": len(sequences),
        "test_targets": len(sequences),
        "train_catalog_size": int(seen.sum()),
        "train_adjacent_pairs": len(sources),
        "undirected_edges": graph.nnz // 2,
        "undirected_weight": int(graph.sum() / 2),
        "holdout_per_user": TRAIN_HOLDOUT,
    }
    if return_directed:
        return graph, stats, directed
    return graph, stats


def _to_sparse_tensor(adjacency: sp.csr_matrix, device: torch.device) -> torch.Tensor:
    coo = adjacency.tocoo()
    indices = torch.as_tensor(np.stack((coo.row, coo.col)), dtype=torch.long)
    return torch.sparse_coo_tensor(indices, torch.from_numpy(coo.data), adjacency.shape).coalesce().to(device)


def _route_cold_items(text: np.ndarray, levels: list[np.ndarray], warm: np.ndarray) -> None:
    """Route items absent from the training graph through frozen warm-item centroids."""
    cold = np.flatnonzero(~warm)
    if not len(cold):
        return
    parents = np.zeros(len(text), dtype=np.int64)
    for labels in levels:
        for parent in np.unique(parents[cold]):
            queries = cold[parents[cold] == parent]
            members = np.flatnonzero(warm & (parents == parent))
            children = np.unique(labels[members])
            centers = np.stack([text[members[labels[members] == child]].mean(axis=0) for child in children])
            centers /= np.linalg.norm(centers, axis=1, keepdims=True).clip(min=1e-12)
            labels[queries] = children[(text[queries] @ centers.T).argmax(axis=1)]
        parents = labels


def _level_gain(edges: sp.coo_matrix, degrees: np.ndarray, parents: np.ndarray, labels: np.ndarray) -> float:
    """Exact hard-tree gain on the fixed training graph, in bits."""
    within = labels[edges.row] == labels[edges.col]
    source = edges.row[within]
    parent_volume = np.bincount(parents, weights=degrees)
    volume = np.bincount(labels, weights=degrees)
    gains = np.log2(parent_volume[parents[source]] / volume[labels[source]])
    return float(np.dot(edges.data[within], gains) / degrees.sum())


def _train(
    model: DeSE, features: torch.Tensor, graph: torch.Tensor, repeats: torch.Tensor | None, config: TrainConfig,
    objective: StructureObjective | None = None,
) -> list[dict]:
    if config.init_steps:
        # Initialize bottom-up on the same warm graph, with dropout disabled.
        model.eval()
        with torch.no_grad():
            model(features, graph, repeats, temperature=config.temperature, init_steps=config.init_steps)
    model.train()
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(parameters, lr=config.lr)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.epochs)
    generator = torch.Generator(device=features.device).manual_seed(config.seed)
    history = []
    for epoch in range(1, config.epochs + 1):
        progress = (epoch - 1) / (config.epochs - 1) if config.epochs > 1 else 1.0
        temperature = config.temperature + (config.final_temperature - config.temperature) * progress
        optimizer.zero_grad(set_to_none=True)
        assignments, enhanced, leaf_embedding = model(features, graph, repeats, temperature=temperature)
        if objective is None:
            se, extra_loss, details = structural_entropy(enhanced, assignments), 0.0, {}
        else:
            se, extra_loss, details = objective(enhanced, assignments)
        ce = edge_cross_entropy(enhanced, leaf_embedding, generator) if config.link_weight else se.new_zeros(())
        regularizer = assignment_regularization(assignments, config.balance_weight, config.entropy_weight)
        loss = config.se_weight * se + config.link_weight * ce + regularizer
        if objective is not None:
            loss = loss + extra_loss
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite DeSE objective at epoch {epoch}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, max_norm=10.0, error_if_nonfinite=True)
        optimizer.step()
        record = {
            "epoch": epoch, "loss": loss.item(), "se_bits": se.item(), "ce": ce.item(),
            "assignment_regularization": regularizer.item(), "temperature": temperature,
            "lr": optimizer.param_groups[0]["lr"], **details,
        }
        schedule.step()
        history.append(record)
        if epoch == 1 or epoch % 25 == 0 or epoch == config.epochs:
            print(
                f"Epoch {epoch}/{config.epochs}: loss={loss.item():.6f}, "
                f"soft SE={se.item():.6f} bits, CE={ce.item():.6f}", flush=True,
            )
    return history


@torch.no_grad()
def _decode(
    assignments: list[torch.Tensor], enhanced: torch.Tensor, behavior: sp.csr_matrix,
    *, retention_key: str = "transition_retention",
) -> tuple[list[np.ndarray], list[np.ndarray], dict]:
    # Algorithm 1, lines 23–28: maximize each *cumulative* item-to-level distribution.
    direct = direct_assignments(assignments)
    for probability in direct:
        if not torch.isfinite(probability).all() or not torch.allclose(
            probability.sum(dim=1), probability.new_ones(len(probability)), atol=1e-5,
        ):
            raise FloatingPointError("Invalid cumulative assignment matrix")
    raw = [probability.argmax(dim=1).cpu().numpy() for probability in direct]
    levels, occupancy = encode_prefixes(raw)
    # Evaluate each hard prefix on the experiment's fixed input graph.
    edges = behavior.tocoo()
    degree = np.asarray(behavior.sum(axis=1), dtype=np.float64).ravel()
    distribution = degree / degree.sum()
    entropy = float(-distribution @ np.log2(distribution))
    stats = {
        "soft_tree_entropy_bits": structural_entropy(enhanced, assignments).item(),
        "enhanced_leaf_edges_directed": enhanced._nnz(),
        "one_level_entropy_bits": entropy,
        "levels": [],
    }
    parents = np.zeros(len(degree), dtype=np.int64)
    per_level = zip(levels, occupancy, reversed(direct), reversed(assignments))
    for depth, (labels, counts, probability, assignment) in enumerate(per_level, 1):
        gain = _level_gain(edges, degree, parents, labels)
        entropy -= gain
        row_bits = -(probability * probability.clamp_min(1e-30).log2()).sum(dim=1)
        top = probability.topk(min(2, probability.size(1)), dim=1).values
        margin = top[:, 0] - top[:, 1] if top.size(1) == 2 else top[:, 0]
        within = labels[edges.row] == labels[edges.col]
        stats["levels"].append({
            "depth": depth, "configured_clusters": probability.shape[1], **counts,
            "mean_item_entropy_bits": row_bits.mean().item(),
            "mean_max_probability": top[:, 0].mean().item(),
            "mean_top2_margin": margin.mean().item(),
            "tied_max_items": int((margin == 0).sum().item()),
            "adjacent_used_clusters": int(assignment.argmax(dim=1).unique().numel()),
            retention_key: float(edges.data[within].sum() / degree.sum()),
            "gain_bits": gain, "tree_entropy_bits": entropy,
        })
        parents = labels
    return levels, raw, stats


def fit_hierarchy(
    text: np.ndarray, graph: sp.csr_matrix, config: TrainConfig, device: torch.device,
    *, objective: StructureObjective | None = None, text_only: bool = False,
) -> tuple[list[np.ndarray], list[np.ndarray], dict]:
    warm = np.asarray(graph.sum(axis=1)).ravel() > 0
    if text_only and (len(warm) != len(text) or not warm.all()):
        raise ValueError("The text graph must cover the entire catalog")
    active = np.flatnonzero(warm)
    if not len(active):
        raise ValueError("No training edges. Check the input and leave-last-two split.")
    if config.widths[0] > len(active):
        raise ValueError("The finest cluster count exceeds the number of training graph items")
    features = torch.as_tensor(text[active], device=device, dtype=torch.float32)
    features = F.normalize(features - features.mean(dim=0), dim=1) * math.sqrt(features.size(1))
    base = graph[active][:, active]
    if text_only:
        # Keep the same 0.5/1 graph for propagation, attention, SE and link reconstruction.
        adjacency = _to_sparse_tensor(base, device).to(dtype=features.dtype)
        repeats = None
        graph_stats = {
            "training_graph": "text_cosine_knn", "hard_entropy_graph": "text_cosine_knn",
            "attention_graph": "text_cosine_knn", "dynamic_sll": False,
        }
    else:
        # Only attention sees the extra multiplicities of behavioral edges.
        binary = base.copy()
        binary.data.fill(1.0)
        adjacency = _to_sparse_tensor(binary, device).to(dtype=features.dtype)
        repeats = _to_sparse_tensor(base - binary, device).to(dtype=features.dtype)
        graph_stats = {
            "training_graph": "binary", "hard_entropy_graph": "transition_counts",
            "attention_graph": "transition_counts_plus_weighted_semantic",
            "repeat_transitions": int((base.sum() - base.nnz) / 2),
        }
    torch.manual_seed(config.seed)
    model = DeSE(
        features.size(1), config.widths, hidden_dim=config.hidden_dim,
        neighbors=0 if text_only else config.neighbors, beta=config.semantic_weight, dropout=config.dropout,
    ).to(device)
    history = _train(model, features, adjacency, repeats, config, objective)
    model.eval()
    with torch.no_grad():
        assignments, enhanced, _ = model(features, adjacency, repeats, temperature=config.final_temperature)
        retention_key = "text_edge_retention" if text_only else "transition_retention"
        warm_levels, raw, stats = _decode(assignments, enhanced, base, retention_key=retention_key)
        if objective is not None:
            se, extra_loss, details = objective(enhanced, assignments)
            stats["structural_objective"] = {"se_bits": se.item(), "extra_loss": float(extra_loss), **details}
    levels = warm_levels
    if not warm.all():
        levels = []
        for labels in warm_levels:
            full = np.full(len(text), -1, dtype=np.int64)
            full[active] = labels
            levels.append(full)
        _route_cold_items(text, levels, warm)
    stats.update({
        **graph_stats, "method": "bottom_up_dese_text_only" if text_only else "bottom_up_dese",
        "graph_items": len(active), "text_routed_items": int((~warm).sum()),
        "attention_normalization": "neighbor_softmax_score_plus_log_weight",
        "assignment": "centered_cosine_prototypes", "residual_weight": 0.5,
        "temperature_schedule": "linear", "lr_schedule": "cosine", "max_grad_norm": 10.0,
        "decoding": "cumulative_argmax", "history": history,
    })
    return levels, raw, stats
