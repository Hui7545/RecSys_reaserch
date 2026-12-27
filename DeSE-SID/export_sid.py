"""Export hierarchical Beauty SIDs for the GrIS generator and TIGER."""

from __future__ import annotations

import csv
import fcntl
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


def _write_json(path: Path, payload: dict, *, indent: int | None = None) -> None:
    with path.open("w", encoding="utf-8") as output:
        json.dump(payload, output, ensure_ascii=False, indent=indent, allow_nan=False)
        output.write("\n")


def _bucket_stats(counts: np.ndarray) -> dict:
    sizes = np.sort(counts)
    n_buckets = len(sizes)
    ranks = np.arange(1, n_buckets + 1, dtype=np.float64)
    gini = np.dot(2 * ranks - n_buckets - 1, sizes) / (n_buckets * sizes.sum())
    return {
        "n_buckets": n_buckets,
        "mean_bucket_size": float(sizes.mean()),
        "p95_bucket_size": float(np.percentile(sizes, 95)),
        "max_bucket_size": int(sizes[-1]),
        "gini": float(gini),
    }


def _collision_stats(counts: np.ndarray) -> dict:
    n_items = int(counts.sum())
    return {
        "num_unique_sids": len(counts),
        "num_colliding_items": int(counts[counts > 1].sum()),
        "collision_rate": (n_items - len(counts)) / n_items,
        "max_collision_group_size": int(counts.max()),
    }


def encode_prefixes(raw_fine_to_coarse: list[np.ndarray]) -> tuple[list[np.ndarray], list[dict]]:
    """Number the distinct coarse-to-fine prefixes of the paper's hard labels."""
    if len(raw_fine_to_coarse) != 4:
        raise ValueError("Expected four levels of paper graph labels")
    first = np.asarray(raw_fine_to_coarse[-1])
    if first.ndim != 1 or first.size == 0:
        raise ValueError("Expected one paper graph label per training node at each level")

    parent = np.zeros(first.size, dtype=np.intp)
    levels = []
    stats = []
    for depth, raw in enumerate(reversed(raw_fine_to_coarse), start=1):
        raw = np.asarray(raw)
        if raw.shape != first.shape or not np.issubdtype(raw.dtype, np.integer):
            raise ValueError(f"Paper graph labels at SID depth {depth} must be one integer per training node")
        if (raw < 0).any():
            raise ValueError(f"Paper graph labels at SID depth {depth} contain negative cluster labels")
        # Compact the raw IDs before pairing to preserve exact integer IDs even
        # when the two arrays use different signed or unsigned integer dtypes.
        raw_ids, raw_codes = np.unique(raw, return_inverse=True)
        prefixes, labels = np.unique(np.column_stack((parent, raw_codes)), axis=0, return_inverse=True)
        prefix_counts = np.bincount(prefixes[:, 1], minlength=len(raw_ids))
        levels.append(labels)
        stats.append({
            "raw_used_clusters": len(raw_ids),
            "clusters": len(prefixes),
            "split_raw_clusters": int(np.count_nonzero(prefix_counts > 1)),
            "extra_prefixes": len(prefixes) - len(raw_ids),
        })
        parent = labels
    return levels, stats


def _write_sids(
    output_dir: Path, item_ids: list[str], levels: list[np.ndarray], graph_items: np.ndarray,
    *, raw_fine_to_coarse: list[np.ndarray] | None = None, leaf_ranks: np.ndarray | None = None,
) -> dict:
    """Write four cluster codes and a fifth, unique rank within each final bucket.

    Rows use GrIS's zero-based item order. Cluster codes are global within each
    level, so any code at the next level must map to exactly one parent code.
    """
    if not item_ids or any(not isinstance(item, str) or not item for item in item_ids):
        raise ValueError("Expected a nonempty catalog of ASIN strings")
    n_items = len(item_ids)
    if len(set(item_ids)) != n_items:
        raise ValueError("Catalog contains duplicate ASINs")
    if len(levels) != 4:
        raise ValueError("Expected four levels of cluster labels")
    graph_items = np.asarray(graph_items)
    if (
        graph_items.ndim != 1
        or not np.issubdtype(graph_items.dtype, np.integer)
        or graph_items.size == 0
        or graph_items.min() < 0
        or graph_items.max() >= n_items
        or np.unique(graph_items).size != graph_items.size
    ):
        raise ValueError("Training graph contains invalid catalog indices")

    label_vectors = []
    level_stats = {}
    codebook_sizes = []
    for depth, labels in enumerate(levels, start=1):
        column = np.asarray(labels)
        if column.shape != (n_items,) or not np.issubdtype(column.dtype, np.integer):
            raise ValueError(f"Level {depth} must have one integer label per ASIN")
        if (column < 0).any():
            raise ValueError(f"Level {depth} contains negative cluster labels")
        if label_vectors:
            order = np.argsort(column)
            child = column[order]
            parent = label_vectors[-1][order]
            if ((child[1:] == child[:-1]) & (parent[1:] != parent[:-1])).any():
                raise ValueError(f"A level {depth} cluster has more than one parent")
        cluster_ids, counts = np.unique(column, return_counts=True)
        width = int(cluster_ids[-1]) + 1
        label_vectors.append(column)
        codebook_sizes.append(width)
        level_stats[f"level_{depth}"] = {
            **_bucket_stats(counts),
            "codebook_size": width,
            "used_codes": len(cluster_ids),
            "utilization": len(cluster_ids) / width,
        }

    graph_levels = [column[graph_items] for column in label_vectors]
    if raw_fine_to_coarse is not None:
        expected_levels, _ = encode_prefixes(raw_fine_to_coarse)
        for depth, (actual, expected) in enumerate(zip(graph_levels, expected_levels), start=1):
            if not np.array_equal(actual, expected):
                raise ValueError(f"SID depth {depth} does not match the encoded paper graph labels")

    if leaf_ranks is not None:
        leaf_ranks = np.asarray(leaf_ranks)
        if (leaf_ranks.shape != (n_items,) or not np.issubdtype(leaf_ranks.dtype, np.integer)
                or (leaf_ranks < 0).any() or (leaf_ranks >= np.bincount(column)[column]).any()):
            raise ValueError("Leaf ranks must be valid zero-based offsets within their own buckets")
    ranks_by_bucket: Counter[int] = Counter()
    by_item_index = {}
    by_asin = {}
    for item_index, (asin, path) in enumerate(zip(item_ids, zip(*label_vectors))):
        prefix = [int(code) for code in path]
        bucket = prefix[-1]
        rank = ranks_by_bucket[bucket] if leaf_ranks is None else int(leaf_ranks[item_index])
        ranks_by_bucket[bucket] += 1
        sid = [*prefix, rank]
        by_item_index[str(item_index)] = [f"<{letter}_{code}>" for letter, code in zip("abcdz", sid)]
        by_asin[asin] = sid

    bucket_counts = np.array(list(ranks_by_bucket.values()), dtype=np.int64)
    final_counts = np.array(list(Counter(map(tuple, by_asin.values())).values()), dtype=np.int64)
    if len(final_counts) != n_items:
        raise RuntimeError("Export produced duplicate five-token SIDs")
    codebook_sizes.append(int(bucket_counts.max()))
    stats = {
        "n_items": n_items,
        "sid_length": len(codebook_sizes),
        "codebook_sizes": codebook_sizes,
        "level_stats": level_stats,
        "before_leaf": _collision_stats(bucket_counts),
        "after_leaf": _collision_stats(final_counts),
    }
    coarse_to_fine = {f"level_{i}": col.tolist() for i, col in enumerate(label_vectors, start=1)}
    fine_to_coarse = {f"level_{i}": col for i, col in enumerate(reversed(coarse_to_fine.values()), start=1)}
    labels_json = {
        "coarse_to_fine_item_labels": coarse_to_fine,
        "fine_to_coarse_item_labels": fine_to_coarse,
        "coarse_to_fine_graph_labels": {
            f"level_{i}": col.tolist() for i, col in enumerate(graph_levels, start=1)
        },
    }
    if raw_fine_to_coarse is not None:
        labels_json["paper_fine_to_coarse_graph_labels"] = {
            f"level_{i}": np.asarray(col).tolist() for i, col in enumerate(raw_fine_to_coarse, start=1)
        }

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "graph_hierarchy_node_map.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("node_id", "item_id"))
        writer.writerows(enumerate(graph_items))
    _write_json(output_dir / "graph_hierarchy_labels.json", labels_json)
    _write_json(output_dir / "Beauty.index.json", by_item_index)
    _write_json(output_dir / "Beauty.sem_ids", by_asin)
    _write_json(output_dir / "sid_stats.json", stats, indent=2)
    return stats


def export_sids(
    output_dir: Path,
    item_ids: list[str],
    levels: list[np.ndarray],
    graph_items: np.ndarray,
    training: dict,
    *,
    raw_fine_to_coarse: list[np.ndarray] | None = None,
    text_neighbors: np.ndarray | None = None,
    leaf_ranks: np.ndarray | None = None,
) -> dict:
    """Stage a consistent export and publish the run manifest last."""
    output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir) as staging_dir:
        staging = Path(staging_dir)
        stats = _write_sids(staging, item_ids, levels, graph_items,
                            raw_fine_to_coarse=raw_fine_to_coarse, leaf_ranks=leaf_ranks)
        if text_neighbors is not None:
            np.save(staging / "text_knn_neighbors.npy", text_neighbors, allow_pickle=False)
        manifest = staging / "training.json"
        _write_json(manifest, training, indent=2)
        with (output_dir / ".export.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            (output_dir / manifest.name).unlink(missing_ok=True)
            if text_neighbors is None:
                (output_dir / "text_knn_neighbors.npy").unlink(missing_ok=True)
            for file in staging.iterdir():
                if file != manifest:
                    file.replace(output_dir / file.name)
            manifest.replace(output_dir / manifest.name)
    return stats
