"""Generate Beauty semantic IDs using global bottom-up DeSE."""

import argparse
import hashlib
import os
import shlex
import time
from dataclasses import asdict, fields
from pathlib import Path

import numpy as np
import torch

from beauty import EMBEDDINGS_FILE, MODEL_NAME, load_beauty, load_text_catalog
from export_sid import export_sids
from hierarchy import TrainConfig, build_text_graph, build_training_graph, fit_hierarchy

ROOT = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--gris-cache", type=Path, help="GrIS cache root containing gensid/Beauty")
    source.add_argument("--raw-dir", type=Path, help="Directory with the two original Beauty gzip files")
    parser.add_argument("--cache-dir", type=Path, default=ROOT / "cache/Beauty", help="Local prepared data")
    parser.add_argument("--output-dir", type=Path, help="Override the experiment directory under outputs/Beauty")
    parser.add_argument("--text-only", action="store_true",
                        help="Fixed cosine kNN on all cached item embeddings, without interactions or SLL augmentation")
    encoder = parser.add_mutually_exclusive_group()
    encoder.add_argument("--model-path", help=f"Local snapshot for {MODEL_NAME}. Otherwise use cached T5 or Hub.")
    encoder.add_argument(
        "--embedding-path",
        type=Path,
        help="Precomputed [num_items, dim] .npy vectors in the same item order as the Beauty cache",
    )
    parser.add_argument("--embedding-name", help="Name recorded for a precomputed embedding source")
    parser.add_argument("--batch-size", type=int, default=48, help="Sentence-T5-base encoding batch size")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:N")
    defaults = TrainConfig()
    parser.add_argument("--seed", type=int, default=defaults.seed, help="DeSE initialization and negative sampling")
    parser.add_argument("--epochs", type=int, default=defaults.epochs, help="Global Adam steps for the whole tree")
    parser.add_argument("--lr", type=float, default=defaults.lr, help="Initial Adam learning rate before cosine decay")
    parser.add_argument("--hidden-dim", type=int, default=defaults.hidden_dim, help="DeSE embedding dimension")
    parser.add_argument(
        "--widths", type=int, nargs=4, default=defaults.widths,
        metavar=("FINE", "MIDDLE_FINE", "MIDDLE_COARSE", "COARSE"),
        help="Global ASS widths, fine to coarse",
    )
    parser.add_argument("--neighbors", type=int, default=defaults.neighbors, help="Non-self neighbors for SLL or text kNN")
    parser.add_argument("--semantic-weight", type=float, default=defaults.semantic_weight, help="Eq. 9 beta_f")
    parser.add_argument("--se-weight", type=float, default=defaults.se_weight, help="Full-tree SE coefficient")
    parser.add_argument("--link-weight", type=float, default=defaults.link_weight, help="Edge CE coefficient")
    parser.add_argument("--dropout", type=float, default=defaults.dropout, help="SLL projection dropout")
    parser.add_argument("--init-steps", type=int, default=defaults.init_steps, help="Spherical k-means warm-up steps")
    parser.add_argument("--temperature", type=float, default=defaults.temperature, help="Initial assignment temperature")
    parser.add_argument(
        "--final-temperature", type=float, default=defaults.final_temperature, help="Final assignment temperature",
    )
    parser.add_argument("--balance-weight", type=float, default=defaults.balance_weight, help="Item mass KL coefficient")
    parser.add_argument("--entropy-weight", type=float, default=defaults.entropy_weight, help="Row entropy coefficient")
    args = parser.parse_args()
    args.widths = tuple(args.widths)
    if args.batch_size < 1:
        parser.error("Batch size must be positive")
    if args.text_only:
        if args.raw_dir or args.gris_cache or args.model_path:
            parser.error("--text-only uses --cache-dir/items.json and a cached or explicit --embedding-path")
        if args.neighbors < 1:
            parser.error("--text-only requires at least one neighbor")
        # No extra projected semantic edges are mixed into the fixed text graph.
        args.semantic_weight = 0.0
        args.dropout = 0.0
    try:
        args.config = TrainConfig(**{field.name: getattr(args, field.name) for field in fields(TrainConfig)})
    except ValueError as exc:
        parser.error(str(exc))
    if args.output_dir is None and args.text_only:
        encoder_dir = args.embedding_path.stem if args.embedding_path else "t5"
        args.output_dir = ROOT / "outputs/Beauty" / f"text_only_k{args.neighbors}" / encoder_dir
    elif args.output_dir is None:
        args.output_dir = ROOT / "outputs/Beauty/bottom_up" / f"balanced_k{args.neighbors}"
        if args.embedding_path is not None:
            args.output_dir /= args.embedding_path.stem
    if (args.output_dir / "tiger").is_dir():
        parser.error("This directory contains a codebook used by TIGER. Select a new --output-dir.")
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    return args


def main() -> None:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    args = parse_args()
    start = time.monotonic()
    device = torch.device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), 4))
    config = args.config
    embedding_path = args.embedding_path.expanduser().resolve() if args.embedding_path is not None else None
    embedding_source = args.model_path or MODEL_NAME
    if embedding_path is not None:
        embedding_source = args.embedding_name or embedding_path.name
    text_neighbors = None
    if args.text_only:
        embedding_path = embedding_path or (args.cache_dir / EMBEDDINGS_FILE).resolve()
        items, text = load_text_catalog(args.cache_dir, embedding_path)
        graph, text_neighbors = build_text_graph(text, config.neighbors)
        data_stats = {"text_graph": {
            "metric": "cosine", "neighbors": config.neighbors, "exclude_self": True,
            "tie_break": "ascending_item_id", "symmetrization": "(B+B.T)/2",
            "directed_choices": text_neighbors.size, "undirected_edges": graph.nnz // 2,
            "mutual_edges": int((graph.data == 1).sum() // 2), "total_weight": float(graph.sum() / 2),
            "embedding_sha256": hashlib.sha256(embedding_path.read_bytes()).hexdigest(),
            "catalog_sha256": hashlib.sha256((args.cache_dir / "items.json").read_bytes()).hexdigest(),
        }}
    else:
        items, sequences, text = load_beauty(
            args.cache_dir, raw_dir=args.raw_dir, gris_cache=args.gris_cache,
            model_path=args.model_path, device=str(device), batch_size=args.batch_size,
            embedding_path=embedding_path,
        )
        graph, split_stats = build_training_graph(sequences, len(items))
        data_stats = {"split": split_stats}
    print(f"Beauty: {data_stats}", flush=True)
    print(f"{embedding_source}: {text.shape}. Training on {device}.", flush=True)
    levels, raw, training = fit_hierarchy(text, graph, config, device, text_only=args.text_only)
    report = {
        "dataset": "Amazon Reviews 2014 Beauty 5-core",
        "encoder": embedding_source,
        "embedding_shape": list(text.shape),
        **data_stats,
        "train_config": asdict(config),
        "device": str(device),
        "torch_version": torch.__version__,
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "elapsed_seconds": round(time.monotonic() - start, 2),
        **training,
    }
    if embedding_path is not None:
        report["embedding_path"] = str(embedding_path)
    output_dir = args.output_dir
    graph_items = np.flatnonzero(graph.getnnz(axis=1))
    stats = export_sids(output_dir, items, levels, graph_items, report, raw_fine_to_coarse=raw,
                        text_neighbors=text_neighbors)
    occupied = [level["raw_used_clusters"] for level in report["levels"]]
    print("Occupied paper clusters (coarse to fine):", occupied)
    constant = [level["depth"] for level in report["levels"] if level["clusters"] == 1]
    if constant:
        print(f"Constant SID positions: {constant}. Only one prefix is active at these depths.")
    print("Actual SID codebook sizes:", stats["codebook_sizes"])
    print(f"Exported {stats['n_items']} unique SIDs to {output_dir / 'Beauty.sem_ids'}")
    sizes = ",".join(map(str, stats["codebook_sizes"]))
    sid_file = shlex.quote(str((output_dir / "Beauty.sem_ids").resolve()))
    print(
        f"TIGER: --sem_ids_path={sid_file} --rq_n_codebooks={stats['sid_length']} "
        f"--rq_codebook_size={sizes} --deduplicate_on_creation=False --deduplicate_on_load=False"
    )


if __name__ == "__main__":
    main()
