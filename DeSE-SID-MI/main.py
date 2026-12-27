"""Train the Beauty DeSE-SID codebook with directed next-prefix mutual information."""

import argparse
import json
import math
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent / "DeSE-SID"
sys.path.insert(0, str(BASE))

from beauty import MODEL_NAME, TRAIN_HOLDOUT, load_beauty
from dese import DeSE, assignment_regularization, edge_cross_entropy, propagate, structural_entropy
from export_sid import export_sids
from hierarchy import TrainConfig, _decode, _route_cold_items, _to_sparse_tensor, build_training_graph


def directed_counts(sequences: dict[str, list[int]], n_items: int) -> sp.csr_matrix:
    """Keep previous -> target multiplicities, excluding both held-out interactions."""
    sources, targets = [], []
    for sequence in sequences.values():
        train = sequence[:-TRAIN_HOLDOUT]
        sources.extend(train[:-1])
        targets.extend(train[1:])
    counts = np.ones(len(sources), dtype=np.float32)
    return sp.csr_matrix((counts, (sources, targets)), shape=(n_items, n_items))


def transition_probabilities(counts: sp.csr_matrix, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Return sparse P(target | previous) and empirical p(previous) for the warm nodes."""
    counts = counts.asfptype()
    outgoing = np.asarray(counts.sum(axis=1)).ravel()
    total = outgoing.sum()
    if total <= 0:
        raise ValueError("No training transitions for the prefix objective")
    inverse = np.divide(1.0, outgoing, out=np.zeros_like(outgoing), where=outgoing > 0)
    transition = counts.multiply(inverse[:, None]).tocsr()
    return _to_sparse_tensor(transition, device), torch.as_tensor(outgoing / total, device=device)


def entropy_bits(probability: torch.Tensor) -> torch.Tensor:
    return -(probability * probability.clamp_min(1e-30).log2()).sum(dim=-1)


def prefix_information(
    assignments: list[torch.Tensor], transition: torch.Tensor, source_mass: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return H(prefix) and H(prefix | previous item) in exported coarse-to-fine order."""
    marginal, conditional = [], []
    # P @ (S1 ... Sl) = (P @ S1) ... Sl. Only the first multiply needs sparse edges.
    # Each ancestor depends only on its child in this soft chain, so the MI of
    # a prefix equals the MI of its finest cluster with the previous item.
    q = transition
    for assignment in assignments:
        q = propagate(q, assignment)
        marginal.append(entropy_bits(source_mass @ q))
        conditional.append(source_mass @ entropy_bits(q))
    return torch.stack(marginal[::-1]), torch.stack(conditional[::-1])


def train(
    model: DeSE, features: torch.Tensor, graph: torch.Tensor, repeats: torch.Tensor,
    transition: torch.Tensor, source_mass: torch.Tensor, config: TrainConfig, mi_weight: float,
) -> list[dict]:
    if config.init_steps:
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
        se = structural_entropy(enhanced, assignments)
        ce = edge_cross_entropy(enhanced, leaf_embedding, generator) if config.link_weight else se.new_zeros(())
        regularizer = assignment_regularization(assignments, config.balance_weight, config.entropy_weight)
        loss = config.se_weight * se + config.link_weight * ce + regularizer
        with torch.set_grad_enabled(mi_weight > 0):
            marginal, conditional = prefix_information(assignments, transition, source_mass)
            mi = marginal - conditional
            mi_loss = -mi_weight * mi.sum()
        if mi_weight:
            loss = loss + mi_loss
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite objective at epoch {epoch}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, max_norm=10.0, error_if_nonfinite=True)
        optimizer.step()
        history.append({
            "epoch": epoch, "loss": loss.item(), "se_bits": se.item(), "ce": ce.item(),
            "assignment_regularization": regularizer.item(), "temperature": temperature,
            "lr": optimizer.param_groups[0]["lr"], "mi_bits": mi.tolist(), "mi_loss": mi_loss.item(),
        })
        schedule.step()
        if epoch == 1 or epoch % 25 == 0 or epoch == config.epochs:
            print(f"Epoch {epoch}/{config.epochs} loss={loss.item():.6f} SE={se.item():.6f} "
                  f"sum MI={mi.sum().item():.6f} bits", flush=True)
    return history


def fit(
    text: np.ndarray, graph: sp.csr_matrix, directed: sp.csr_matrix, config: TrainConfig,
    device: torch.device, mi_weight: float,
) -> tuple[list[np.ndarray], list[np.ndarray], np.ndarray, dict]:
    warm = graph.getnnz(axis=1) > 0
    active = np.flatnonzero(warm)
    if len(active) < config.widths[0]:
        raise ValueError("Too few warm products for the configured hierarchy")
    features = torch.as_tensor(text[active], device=device, dtype=torch.float32)
    features = F.normalize(features - features.mean(dim=0), dim=1) * math.sqrt(features.size(1))
    behavior = graph[active][:, active]
    counts = directed[active][:, active]
    if counts.sum() != directed.sum():
        raise ValueError("The warm item mapping dropped training transitions")
    transition, source_mass = transition_probabilities(counts, device)
    binary = behavior.copy()
    binary.data.fill(1.0)
    adjacency = _to_sparse_tensor(binary, device)
    repeats = _to_sparse_tensor(behavior - binary, device)
    torch.manual_seed(config.seed)
    model = DeSE(
        features.size(1), config.widths, hidden_dim=config.hidden_dim,
        neighbors=config.neighbors, beta=config.semantic_weight, dropout=config.dropout,
    ).to(device)
    history = train(model, features, adjacency, repeats, transition, source_mass, config, mi_weight)
    model.eval()
    with torch.no_grad():
        assignments, enhanced, _ = model(features, adjacency, repeats, temperature=config.final_temperature)
        warm_levels, raw, stats = _decode(assignments, enhanced, behavior)
        marginal, conditional = prefix_information(assignments, transition, source_mass)
    levels = []
    for depth, labels in enumerate(warm_levels):
        full = np.full(len(text), -1, dtype=np.int64)
        full[active] = labels
        levels.append(full)
        stats["levels"][depth].update(
            soft_marginal_bits=marginal[depth].item(), soft_conditional_bits=conditional[depth].item(),
            soft_mi_bits=(marginal[depth] - conditional[depth]).item(),
        )
    _route_cold_items(text, levels, warm)
    stats.update(
        method="bottom_up_dese_prefix_mi", graph_items=len(active), text_routed_items=int((~warm).sum()),
        directed_edges=counts.nnz, directed_weight=int(counts.sum()), mi_context="previous_item",
        mi_order="coarse_to_fine", history=history,
    )
    return levels, raw, active, stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/Beauty/seed-42")
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--mi-weight", type=float, default=0.05, help="Weight on the sum of four prefix MIs in bits")
    args = parser.parse_args()
    if not math.isfinite(args.mi_weight) or args.mi_weight < 0:
        parser.error("--mi-weight must be finite and nonnegative")
    if (args.output_dir / "tiger").exists() or (args.output_dir / "training.json").exists():
        parser.error("Choose a fresh --output-dir for this codebook")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    device = torch.device(args.device)
    start = time.monotonic()
    baseline = BASE / "outputs/Beauty/bottom_up/balanced_k3/training.json"
    reference = json.loads(baseline.read_text())
    config = TrainConfig(**reference["train_config"])
    items, sequences, text = load_beauty(BASE / "cache/Beauty", device=str(device))
    graph, split = build_training_graph(sequences, len(items))
    if (split != reference["split"] or list(text.shape) != reference["embedding_shape"]
            or MODEL_NAME != reference["encoder"]):
        raise ValueError("Beauty split or T5 features differ from the baseline")
    directed = directed_counts(sequences, len(items))
    undirected = directed + directed.T
    undirected.setdiag(0)
    if (undirected != graph).nnz or directed.sum() != split["train_adjacent_pairs"]:
        raise ValueError("The directed training counts disagree with the baseline graph")
    print(f"Beauty: {split}, MI weight={args.mi_weight}, device={device}", flush=True)
    levels, raw, active, stats = fit(text, graph, directed, config, device, args.mi_weight)
    report = {
        "dataset": reference["dataset"], "encoder": MODEL_NAME, "embedding_shape": list(text.shape), "split": split,
        "train_config": {**asdict(config), "mi_weight": args.mi_weight}, "device": str(device),
        "torch_version": torch.__version__, "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "elapsed_seconds": round(time.monotonic() - start, 2), **stats,
    }
    sid = export_sids(args.output_dir, items, levels, active, report, raw_fine_to_coarse=raw)
    print(f"Exported {len(items)} unique IDs to {args.output_dir}, widths={sid['codebook_sizes']}")


if __name__ == "__main__":
    main()
