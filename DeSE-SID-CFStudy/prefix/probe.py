"""Compare Beauty codebooks with a fixed SID-only sequential recommender."""

import argparse
import hashlib
import json
import os
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

ROOT = Path(__file__).resolve().parent
WORKSPACE = ROOT.parents[1]
sys.path.insert(0, str(WORKSPACE / "DeSE-SID-Rank"))
from beauty_data import CACHE, REFERENCE, digest, load_data, read

WIDTHS = (6, 36, 216, 1222, 46)
N_ITEMS = 12101
N_USERS = 22363
N_TRAIN = 131413
MAX_HISTORY = 20
SEEDS = (42, 43, 44)
BATCH_SIZE = 512
LENGTH_BINS = (4, 8, 12, 16, 20)
EPOCHS = 5
EMBEDDING = 16
HIDDEN = 64
LR = 0.003
WEIGHT_DECAY = 0.01
GRAD_CLIP = 2.0
METRICS = ("ndcg10", "hit10", "prefix_hit10", "leaf_hit1",
           "joint_nll_bits", "prefix_nll_bits", "leaf_nll_bits")


@dataclass
class Examples:
    history: torch.Tensor
    length: torch.Tensor
    target: torch.Tensor

    def __len__(self):
        return len(self.target)


def examples(sequences, device):
    """The train split uses every nonempty prefix-target pair before the two holdouts."""
    positions = (
        [(row, step) for row in sequences for step in range(1, len(row) - 2)],
        [(row, len(row) - 2) for row in sequences],
        [(row, len(row) - 1) for row in sequences],
    )
    splits = []
    for pairs in positions:
        history = np.full((len(pairs), MAX_HISTORY), N_ITEMS, dtype=np.int32)
        lengths = np.empty(len(pairs), dtype=np.int64)
        target = np.empty(len(pairs), dtype=np.int64)
        for index, (row, step) in enumerate(pairs):
            length = min(step, MAX_HISTORY)
            history[index, :length] = row[step - length:step]
            lengths[index] = length
            target[index] = row[step]
        splits.append(Examples(*(torch.as_tensor(a, device=device) for a in (history, lengths, target))))
    if tuple(map(len, splits)) != (N_TRAIN, N_USERS, N_USERS) or any(
        torch.any(part.length < 1).item() for part in splits
    ):
        raise ValueError("Unexpected Beauty leave-two-out split")
    return splits


@dataclass
class Catalog:
    tokens: torch.Tensor
    allowed: torch.Tensor

    @property
    def bucket(self):
        return self.tokens[:-1, 3]

    @property
    def leaf(self):
        return self.tokens[:-1, 4]


def read_catalog(path, items, device):
    table = read(path)
    if set(table) != set(items) or len(items) != N_ITEMS:
        raise ValueError(f"Codebook must cover the exact Beauty catalog: {path}")
    codes = np.asarray([table[item] for item in items])
    if (codes.shape != (N_ITEMS, 5) or codes.dtype.kind not in "iu" or (codes < 0).any()
            or tuple(codes.max(axis=0) + 1) != WIDTHS or len(np.unique(codes, axis=0)) != N_ITEMS):
        raise ValueError(f"Invalid SID widths or repeated five-token codes: {path}")
    for depth in range(1, 4):
        parents = np.unique(codes[:, depth - 1:depth + 1], axis=0)
        if len(np.unique(parents[:, 1])) != len(parents):
            raise ValueError(f"SID level {depth + 1} has a child with multiple parents: {path}")
    allowed = np.zeros((WIDTHS[3], WIDTHS[4]), dtype=bool)
    allowed[codes[:, 3], codes[:, 4]] = True
    return Catalog(torch.as_tensor(np.vstack((codes, WIDTHS)), device=device),
                   torch.as_tensor(allowed, device=device))


class SIDGRU(nn.Module):
    def __init__(self):
        super().__init__()
        self.embeddings = nn.ModuleList(nn.Embedding(width + 1, EMBEDDING, padding_idx=width)
                                        for width in WIDTHS)
        self.encoder = nn.GRU(EMBEDDING * len(WIDTHS), HIDDEN, batch_first=True)
        self.prefix = nn.Linear(HIDDEN, WIDTHS[3])
        self.leaf = nn.Linear(HIDDEN, WIDTHS[4])
        self.bucket_bias = nn.Embedding(WIDTHS[3], WIDTHS[4])
        nn.init.zeros_(self.bucket_bias.weight)

    def forward(self, tokens, lengths):
        parts = [embedding(tokens[:, :, depth]) for depth, embedding in enumerate(self.embeddings)]
        encoded, _ = self.encoder(torch.cat(parts, dim=-1))
        history = encoded[torch.arange(len(encoded), device=encoded.device), lengths - 1]
        return self.prefix(history), self.leaf(history)


def batches(lengths, rng):
    """Group similar sequence lengths so trailing padding consumes fewer GRU steps."""
    groups = []
    lower = 0
    for bound in LENGTH_BINS:
        order = rng.permutation(np.flatnonzero((lengths > lower) & (lengths <= bound)))
        groups.extend((order[start:start + BATCH_SIZE], bound) for start in range(0, len(order), BATCH_SIZE))
        lower = bound
    return [groups[index] for index in rng.permutation(len(groups))]


def fit(train, catalog, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    device = catalog.tokens.device
    model = SIDGRU().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    length_cpu = train.length.cpu().numpy()
    valid_bucket = catalog.allowed.any(dim=1)
    trace = []
    for epoch in range(1, EPOCHS + 1):
        start_time = time.monotonic()
        totals = torch.zeros(2, device=device)
        groups = batches(length_cpu, rng)
        for rows, bound in groups:
            optimizer.zero_grad(set_to_none=True)
            tokens = catalog.tokens[train.history[rows, :bound]]
            labels = catalog.tokens[train.target[rows]]
            bucket, leaf = labels[:, 3], labels[:, 4]
            pref_logits, leaf_logits = model(tokens, train.length[rows])
            pref_logits = pref_logits.masked_fill(~valid_bucket, -torch.inf)
            cond_logits = (leaf_logits + model.bucket_bias(bucket)).masked_fill(~catalog.allowed[bucket], -torch.inf)
            prefix_loss = F.cross_entropy(pref_logits, bucket)
            leaf_loss = F.cross_entropy(cond_logits, leaf)
            (prefix_loss + leaf_loss).backward()
            nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            optimizer.step()
            totals += torch.stack((prefix_loss.detach(), leaf_loss.detach())) * len(rows)
        prefix_nats, leaf_nats = (totals / len(train)).tolist()
        trace.append({"epoch": epoch, "steps": len(groups), "prefix_nats": prefix_nats,
                      "leaf_nats": leaf_nats, "seconds": time.monotonic() - start_time})
        print(f"  seed {seed}, epoch {epoch}/{EPOCHS}: train NLL {prefix_nats + leaf_nats:.5f}, "
              f"{trace[-1]['seconds']:.1f}s", flush=True)
    return model, trace


def catalog_log_scores(prefix, leaf, catalog, bias):
    """Score all legal leaves under the normalized bucket and conditional distributions."""
    masked_bias = bias.masked_fill(~catalog.allowed, -torch.inf)
    bias_max = masked_bias.max(dim=1).values
    bias_max = torch.where(torch.isfinite(bias_max), bias_max, 0.0)
    leaf_max = leaf.max(dim=1, keepdim=True).values
    # Sum exp(leaf[h,k] + bias[b,k]) over the legal k by a matrix product.
    partition = (leaf - leaf_max).exp() @ (masked_bias - bias_max[:, None]).exp().T
    cond_norm = partition.log() + leaf_max + bias_max
    prefix_logp = F.log_softmax(prefix.masked_fill(~catalog.allowed.any(dim=1), -torch.inf), dim=1)
    bucket, rank = catalog.bucket, catalog.leaf
    conditional = leaf[:, rank] + bias[bucket, rank] - cond_norm[:, bucket]
    return prefix_logp, conditional + prefix_logp[:, bucket], cond_norm


def stable_rank(scores, target):
    columns = torch.arange(scores.shape[1], device=scores.device)
    true = scores.gather(1, target[:, None])
    rank = 1 + ((scores > true) | ((scores == true) & (columns < target[:, None]))).sum(dim=1)
    return torch.where(torch.isfinite(true[:, 0]), rank, scores.shape[1] + 1)


@torch.inference_mode()
def evaluate(model, part, catalog, users):
    model.eval()
    records = []
    for start in range(0, len(part), BATCH_SIZE):
        batch = slice(start, start + BATCH_SIZE)
        history, length, target = part.history[batch], part.length[batch], part.target[batch]
        prefix, leaf = model(catalog.tokens[history], length)
        bias = model.bucket_bias.weight
        pref_logp, scores, cond_norm = catalog_log_scores(prefix, leaf, catalog, bias)
        batch_rows = torch.arange(len(target), device=history.device)
        labels = catalog.tokens[target]
        bucket, rank = labels[:, 3], labels[:, 4]
        pref_nll = -pref_logp[batch_rows, bucket]
        leaf_nll = cond_norm[batch_rows, bucket] - leaf[batch_rows, rank] - bias[bucket, rank]
        bucket_rank = stable_rank(pref_logp, bucket)
        true_cond_logits = (leaf + bias[bucket]).masked_fill(~catalog.allowed[bucket], -torch.inf)
        leaf_rank = stable_rank(true_cond_logits, rank)
        # The last column absorbs padding. It is never a catalog candidate.
        include_pad = F.pad(scores, (0, 1), value=-torch.inf)
        include_pad.scatter_(1, history.long(), -torch.inf)
        item_rank = stable_rank(include_pad[:, :-1], target)
        records.append(torch.stack((item_rank, bucket_rank, leaf_rank, pref_nll, leaf_nll), dim=1).cpu().numpy())
    item_rank, bucket_rank, leaf_rank, pref_nll, leaf_nll = np.concatenate(records).T
    if not np.isfinite(pref_nll).all() or not np.isfinite(leaf_nll).all():
        raise RuntimeError("Nonfinite probability on a legal test item")
    hit = item_rank <= 10
    return {"user": np.asarray(users), "target_item": part.target.cpu().numpy(),
            "rank": item_rank.astype(np.int32), "bucket_rank": bucket_rank.astype(np.int32),
            "leaf_rank": leaf_rank.astype(np.int32), "hit10": hit,
            "ndcg10": np.where(hit, 1 / np.log2(item_rank.astype(np.float64) + 1), 0),
            "prefix_hit10": bucket_rank <= 10, "leaf_hit1": leaf_rank == 1,
            "prefix_nll_bits": pref_nll / np.log(2), "leaf_nll_bits": leaf_nll / np.log(2),
            "joint_nll_bits": (pref_nll + leaf_nll) / np.log(2)}


def save(path, values):
    """Stage then publish each per-seed artifact."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        temporary = Path(tmp.name)
        if path.suffix == ".npz":
            np.savez_compressed(tmp, **values)
        else:
            tmp.write((json.dumps(values, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode())
    temporary.replace(path)


def run_codebook(name, catalog_path, data, settings, out, device):
    items, users, parts = data
    key = {"codebook_sha256": digest(catalog_path), "protocol": settings}
    catalog = read_catalog(catalog_path, items, device)
    by_seed = {}
    for seed in SEEDS:
        directory = out / name / f"seed-{seed}"
        manifest = directory / "run.json"
        paths = {split: directory / f"{split}.npz" for split in ("validation", "test")}
        if manifest.is_file() and read(manifest)["cache_key"] == key and all(p.is_file() for p in paths.values()):
            print(f"{name}, seed {seed}: using cached user metrics", flush=True)
            for path in paths.values():
                with np.load(path, allow_pickle=False) as arrays:
                    if not np.array_equal(arrays["user"], users):
                        raise ValueError(f"Cache user order differs from Beauty: {path}")
        else:
            print(f"{name}, seed {seed}", flush=True)
            model, trace = fit(parts[0], catalog, seed)
            for (split, path), part in zip(paths.items(), parts[1:], strict=True):
                values = evaluate(model, part, catalog, users)
                save(path, values)
                print(f"  {split}: NDCG@10 {100 * values['ndcg10'].mean():.4f}%", flush=True)
            save(manifest, {"cache_key": key, "codebook": str(catalog_path), "seed": seed, "trace": trace,
                            "training_steps": sum(epoch["steps"] for epoch in trace)})
        by_seed[str(seed)] = {split: str(path.relative_to(out)) for split, path in paths.items()}
    return {"source": str(catalog_path), "sha256": key["codebook_sha256"], "user_results": by_seed}


def collect(name, results, split, out):
    rows = []
    for seed in SEEDS:
        path = out / results[name]["user_results"][str(seed)][split]
        with np.load(path, allow_pickle=False) as arrays:
            rows.append(np.stack([arrays[metric] for metric in METRICS]))
    return np.stack(rows)


def summaries(results, reference, out):
    summary = {}
    for split in ("validation", "test"):
        reference_rows = collect(reference, results, split, out)
        report = {}
        for name in results:
            rows = reference_rows if name == reference else collect(name, results, split, out)
            row_means = rows.mean(axis=-1)
            report[name] = {
                "mean": dict(zip(METRICS, row_means.mean(axis=0).tolist())),
                "by_seed": {str(seed): dict(zip(METRICS, mean.tolist()))
                            for seed, mean in zip(SEEDS, row_means, strict=True)},
            }
            if name == reference:
                continue
            paired = rows - reference_rows
            mean_by_user = paired.mean(axis=0)
            difference = mean_by_user.mean(axis=-1)
            interval = 1.96 * mean_by_user.std(axis=-1, ddof=1) / np.sqrt(rows.shape[-1])
            report[name]["paired_vs_reference"] = {
                key: {"delta": float(value), "ci95_users": [float(value - margin), float(value + margin)],
                      "delta_by_seed": dict(zip(map(str, SEEDS), paired[:, j, :].mean(axis=1).tolist()))}
                for j, (key, value, margin) in enumerate(zip(METRICS, difference, interval, strict=True))
            }
            # Store the paired per-user values for later subgroup analysis.
            save(out / name / f"{split}-paired-vs-{reference}.npz",
                 {"seeds": np.asarray(SEEDS), "metric": np.asarray(METRICS), "difference": paired})
        summary[split] = report
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--codebook", action="append", default=[], metavar="NAME=PATH",
                        help="Repeat to train several books. PATH can be Beauty.sem_ids or its directory.")
    parser.add_argument("--reference", default="original", help="Name of the paired reference codebook")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "probe")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    codebooks = {}
    for argument in args.codebook:
        name, separator, path = argument.partition("=")
        if not separator or not path or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name) or name in codebooks:
            parser.error("Each codebook must use a unique NAME=PATH")
        path = Path(path).resolve()
        codebooks[name] = path / "Beauty.sem_ids" if path.is_dir() else path
    if args.reference == "original":
        codebooks.setdefault("original", REFERENCE / "Beauty.sem_ids")
    if args.reference not in codebooks or any(not path.is_file() for path in codebooks.values()):
        parser.error("Supply existing codebook paths, including a codebook with the reference name")

    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Use --device cpu or expose one CUDA device.")
    device = torch.device(args.device)
    hardware = torch.cuda.get_device_name(device) if args.device == "cuda" else "cpu"
    items, users, sequences, _ = load_data()
    parts = examples(sequences, device)
    settings = {"code_sha256": digest(Path(__file__)), "torch_version": str(torch.__version__),
                "numpy_version": np.__version__, "device": args.device, "hardware": hardware,
                "deterministic_algorithms": True, "seeds": list(SEEDS), "widths": list(WIDTHS),
                "max_history": MAX_HISTORY, "train_examples": len(parts[0]), "validation_queries": len(parts[1]),
                "test_queries": len(parts[2]), "items": len(items), "epochs": EPOCHS,
                "batch_size": BATCH_SIZE, "length_bins": list(LENGTH_BINS), "hidden": HIDDEN,
                "embedding_per_digit": EMBEDDING, "lr": LR, "weight_decay": WEIGHT_DECAY,
                "grad_clip": GRAD_CLIP, "data_sha256": {name: digest(CACHE / name)
                                                       for name in ("items.json", "Beauty.inter.json")},
                "user_order_sha256": hashlib.sha256(json.dumps(users).encode()).hexdigest()}
    out = args.output.resolve()
    data = items, users, parts
    results = {name: run_codebook(name, path, data, settings, out, device) for name, path in codebooks.items()}
    summary = {"protocol": settings, "reference": args.reference, "codebooks": results,
               "ci95_users": "Paired-user normal approximation after averaging the fixed student seeds",
               **summaries(results, args.reference, out)}
    save(out / "metrics.json", summary)
    print(out / "metrics.json", flush=True)


if __name__ == "__main__":
    main()
