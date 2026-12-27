"""Shared Beauty runner for single-change DeSE-SID structural objectives."""

import argparse
import json
import os
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from beauty import MODEL_NAME, load_beauty
from export_sid import export_sids
from hierarchy import TrainConfig, build_training_graph, fit_hierarchy


BASE = Path(__file__).resolve().parent
REFERENCE = BASE / "outputs/Beauty/bottom_up/balanced_k3"


def experiment_parser(description: str, directory: Path) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--output-dir", type=Path, default=directory / "outputs/Beauty/seed-42")
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    return parser


def run_experiment(args: argparse.Namespace, method: str, make_objective) -> None:
    output_dir = args.output_dir.resolve()
    if (output_dir / "training.json").exists() or (output_dir / "tiger").exists():
        raise FileExistsError(f"Choose a fresh --output-dir for this codebook: {output_dir}")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    device = torch.device(args.device)
    start = time.monotonic()
    reference = json.loads((REFERENCE / "training.json").read_text())
    config = TrainConfig(**reference["train_config"])
    items, sequences, text = load_beauty(BASE / "cache/Beauty", device=str(device))
    graph, split, directed = build_training_graph(sequences, len(items), return_directed=True)
    if (split != reference["split"] or list(text.shape) != reference["embedding_shape"]
            or MODEL_NAME != reference["encoder"]):
        raise ValueError("Expected the same Beauty split and Sentence-T5 features as the reference")
    active = np.flatnonzero(graph.getnnz(axis=1))
    print(f"{method} on {device}: {split}", flush=True)
    objective, settings = make_objective(args, graph, directed, sequences, active, device)
    levels, raw, stats = fit_hierarchy(text, graph, config, device, objective=objective)
    report = {
        **stats, "method": method, "dataset": reference["dataset"], "encoder": MODEL_NAME,
        "embedding_shape": list(text.shape), "split": split, "train_config": asdict(config),
        "objective_config": settings, "device": str(device), "torch_version": torch.__version__,
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "elapsed_seconds": round(time.monotonic() - start, 2),
    }
    result = export_sids(output_dir, items, levels, active, report, raw_fine_to_coarse=raw)
    widths = result["codebook_sizes"]
    print(f"Exported {len(items)} unique SIDs to {output_dir}, widths={widths}", flush=True)
    baseline = json.loads((REFERENCE / "tiger/seed-42/effective-config.json").read_text())
    budget = sum(baseline["rq_codebook_size"])
    if sum(widths) > budget:
        raise ValueError(f"The actual SID vocabulary requires {sum(widths)} slots, reference budget is {budget}")
