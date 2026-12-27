"""Generate the two Beauty Swing codebooks with the balanced_k3 DeSE settings."""

import argparse
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np
import scipy.sparse as sp
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent / "DeSE-SID"
sys.path.insert(0, str(BASE))

from beauty import MODEL_NAME, load_beauty
from dese import DeSE
from experiment import REFERENCE
from export_sid import export_sids
from hierarchy import (
    TrainConfig, _decode, _level_gain, _route_cold_items, _to_sparse_tensor, _train, build_training_graph,
)
from swing_graph import build_swing_graph


RUNS = {
    3: ("scheme3_k30_alpha0.01", 0.01, 1.0),
    4: ("scheme4_k30_weight0.8", 0.0, 0.8),
}


def hard_metrics(stats, levels, counts, swing):
    """Evaluate the final prefixes on all original transitions, including text-routed items."""
    degree = np.asarray(counts.sum(axis=1), dtype=np.float64).ravel()
    prob = degree[degree > 0] / degree.sum()
    entropy = float(-prob @ np.log2(prob))
    stats["one_level_entropy_bits"] = entropy
    edges = counts.tocoo()
    links = swing.astype(np.float64).tocoo()
    parents = np.zeros(len(degree), dtype=np.int64)
    for labels, level in zip(levels, stats["levels"]):
        gain = _level_gain(edges, degree, parents, labels)
        entropy -= gain
        inside = labels[edges.row] == labels[edges.col]
        linked = labels[links.row] == labels[links.col]
        level.update(
            gain_bits=gain, tree_entropy_bits=entropy,
            transition_retention=float(edges.data[inside].sum() / degree.sum()),
            swing_weight_retention=float(links.data[linked].sum() / links.data.sum()),
        )
        parents = labels


def fit(text, graph, extra, config, device):
    """Feed positive floating-point edges directly into propagation, pooling and SE."""
    warm = graph.getnnz(axis=1) > 0
    active = np.flatnonzero(warm)
    if len(active) < config.widths[0]:
        raise ValueError("The graph has too few active items for the finest layer")
    features = torch.as_tensor(text[active], device=device, dtype=torch.float32)
    features = F.normalize(features - features.mean(dim=0), dim=1) * math.sqrt(features.size(1))
    behavior = graph[active][:, active]
    adjacency = _to_sparse_tensor(behavior, device)
    repeats = None if extra is None else _to_sparse_tensor(extra[active][:, active], device)
    torch.manual_seed(config.seed)
    model = DeSE(
        features.size(1), config.widths, hidden_dim=config.hidden_dim,
        neighbors=config.neighbors, beta=config.semantic_weight, dropout=config.dropout,
    ).to(device)
    history = _train(model, features, adjacency, repeats, config)
    model.eval()
    with torch.no_grad():
        assignments, enhanced, _ = model(features, adjacency, repeats, temperature=config.final_temperature)
        warm_levels, raw, stats = _decode(assignments, enhanced, behavior)
    levels = []
    for labels in warm_levels:
        full = np.full(len(text), -1, dtype=np.int64)
        full[active] = labels
        levels.append(full)
    _route_cold_items(text, levels, warm)
    stats.update(graph_items=len(active), text_routed_items=int((~warm).sum()), history=history)
    return levels, raw, active, stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scheme", type=int, choices=RUNS, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    name, threshold, weight = RUNS[args.scheme]
    out = (args.output_dir or ROOT / name).resolve()
    if (out / "training.json").exists() or (out / "tiger").exists():
        parser.error(f"Choose a fresh --output-dir for this codebook: {out}")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    start = time.monotonic()
    reference = json.loads((REFERENCE / "training.json").read_text())
    config = TrainConfig(**reference["train_config"])
    device = torch.device(args.device)
    items, sequences, text = load_beauty(BASE / "cache/Beauty", device=str(device))
    counts, split = build_training_graph(sequences, len(items))
    if (split != reference["split"] or list(text.shape) != reference["embedding_shape"]
            or MODEL_NAME != reference["encoder"]):
        raise ValueError("Beauty split or Sentence-T5 features differ from balanced_k3")
    swing, settings = build_swing_graph(
        sequences, len(items), topk=30, min_score=threshold, reference_mass=counts.nnz,
    )
    binary = counts.sign()
    overlap = swing.multiply(binary).nnz // 2
    if args.scheme == 3:
        graph = swing
        extra = None
        propagation = "swing"
        attention = "swing_plus_weighted_semantic"
    else:
        graph = binary + weight * swing
        extra = counts - binary
        propagation = "binary_plus_weighted_swing"
        attention = "transition_counts_plus_weighted_swing_plus_weighted_semantic"
    settings.update(swing_weight=weight, overlap_edges=overlap, new_edges=swing.nnz // 2 - overlap)
    print(f"{name} on {device}: {split}, Swing: {settings}", flush=True)
    levels, raw, active, stats = fit(text, graph, extra, config, device)
    hard_metrics(stats, levels, counts, swing)
    report = {
        **stats, "method": name, "scheme": args.scheme, "dataset": reference["dataset"],
        "encoder": MODEL_NAME, "embedding_shape": list(text.shape), "split": split,
        "train_config": reference["train_config"], "swing_config": settings,
        "training_graph": propagation, "behavior_undirected_edges": graph.nnz // 2,
        "behavior_undirected_weight": float(graph.sum(dtype=np.float64)) / 2,
        "hard_entropy_graph": "transition_counts", "attention_graph": attention,
        "attention_normalization": reference["attention_normalization"],
        "repeat_transitions": 0 if extra is None else int(extra.sum() / 2),
        "device": str(device), "torch_version": torch.__version__,
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "elapsed_seconds": round(time.monotonic() - start, 2),
    }
    out.mkdir(parents=True, exist_ok=True)
    sp.save_npz(out / "swing_graph.npz", swing)
    result = export_sids(out, items, levels, active, report, raw_fine_to_coarse=raw)
    print(f"Exported {len(items)} unique SIDs to {out}, widths={result['codebook_sizes']}", flush=True)


if __name__ == "__main__":
    main()
