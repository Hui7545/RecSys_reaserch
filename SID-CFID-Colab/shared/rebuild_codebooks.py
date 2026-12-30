"""Rebuild the SID and residual CFID codebooks from frozen inputs."""

import argparse
from dataclasses import asdict
import os
from pathlib import Path
import shutil

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")

import numpy as np
import torch

from .data import DATASETS, ROOT, SEED, archive_for, dataset_name, digest, load_tiger_data, read_json, run_lock, save
from .rq_recipe import MODEL, STABILIZED
from .rq_training import KMEANS_ITERATIONS, export_codes, fit_stabilized, quantized_ids, save_checkpoint
from .rq_vae.modules.rqvae import RqVae
from .train_sasrec import train as train_teacher


FEATURES = "inputs/sentence-t5-base-calendar.npy"


def centered(x):
    unit = unit_rows(x.astype(np.float64))
    return unit - unit.mean(axis=0)


def unit_rows(x):
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or (norms < 1e-12).any():
        raise ValueError("Expected a finite nonzero vector per item")
    return x / norms


def residual(text, collaborative, alpha):
    x = centered(text)
    weights = np.linalg.solve(x.T @ x + alpha * np.eye(x.shape[1]), x.T @ collaborative)
    remaining = collaborative - x @ weights
    np.testing.assert_allclose(x.T @ remaining, alpha * weights, atol=1e-8)
    return remaining, float(1 - np.square(remaining).sum() / np.square(collaborative).sum())


def copy_inputs(source, target):
    for name in ("design.json", "split.json", "split.npz", "inputs/manifest.json", "inputs/items.json", FEATURES):
        destination = target / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            if digest(destination) != digest(source / name):
                raise ValueError(f"Existing rebuild directory uses different inputs: {destination}")
            continue
        temporary = destination.with_suffix(destination.suffix + ".part")
        shutil.copyfile(source / name, temporary)
        temporary.replace(destination)


def fit_book(archive, dataset, variant, vectors, device, args, manifest, items, *, train_r2=None):
    output = archive / ("calendar_rq" if variant == "sid" else "cfid/residual")
    output.mkdir(parents=True, exist_ok=True)
    path = output / "training.json"
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    torch.set_float32_matmul_precision("highest")
    config = MODEL.copy()
    if variant != "sid":
        config.update(input_dim=vectors.shape[1], hidden_dims=[256, 128])
    settings = dict(
        dataset=dataset, variant=variant, seed=SEED, steps=args.steps, catalog_items=len(items),
        cutoff_utc=manifest["cutoff_utc"], items_sha256=manifest["items_sha256"],
        input_manifest_sha256=digest(archive / "inputs/manifest.json"),
        codebook_design_sha256=manifest["codebook_design_sha256"],
        model_config={**config, "codebook_mode": config["codebook_mode"].name},
        recipe=asdict(STABILIZED), kmeans_iterations=KMEANS_ITERATIONS, torch_version=str(torch.__version__),
        device_name=torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        source_sha256=digest(Path(__file__)),
        training_source_sha256=digest(Path(__file__).with_name("rq_training.py")),
    )
    if variant != "sid":
        teacher = archive / "cfid/sasrec/training.json"
        settings.update(alpha=1.0, train_r2=train_r2, teacher_sha256=digest(teacher))
    book = output / (f"{dataset}.sem_ids" if variant == "sid" else f"{dataset}.cfid.json")
    hash_key = "sid_sha256" if variant == "sid" else "cfid_sha256"
    checkpoint = output / "rqvae.pth"
    if path.exists():
        expected = read_json(path)
        if (any(expected.get(key) != value for key, value in settings.items())
                or expected[hash_key] != digest(book) or expected["checkpoint_sha256"] != digest(checkpoint)):
            raise ValueError(f"Existing {variant} codebook uses other settings. Choose a new rebuild directory.")
        print(f"Reusing rebuilt {variant} codebook at {output}", flush=True)
        return
    model = RqVae(**config).to(device)
    vectors = torch.as_tensor(vectors, device=device, dtype=torch.float32)
    trace = fit_stabilized(model, vectors, device, args.steps, SEED, output, settings)
    result = dict(settings, final_interval=trace[-1], protocol=manifest["protocol"])
    if variant == "sid":
        codes, _ = export_codes(model, vectors)
        if len(np.unique(codes, axis=0)) != len(items):
            raise ValueError("Text SID export must give each item a unique path")
        result["widths"] = (codes.max(axis=0) + 1).tolist()
    else:
        codes = quantized_ids(model, vectors)
    if (codes.shape != (len(items), 4 if variant == "sid" else 3)
            or codes.min() < 0 or codes[:, :3].max() >= config["codebook_size"]):
        raise ValueError("Unexpected codebook shape")
    save(book, dict(zip(items, codes.tolist(), strict=True)))
    result[hash_key] = digest(book)
    save_checkpoint(checkpoint, dict(model=model.state_dict(), iter=args.steps, model_config=result["model_config"]))
    result["checkpoint_sha256"] = digest(checkpoint)
    save(path, result)


def build(args):
    archive = args.out
    data = load_tiger_data(args.data)
    dataset = dataset_name(data.metadata)
    if args.dataset is not None and args.dataset != dataset:
        raise ValueError(f"{args.data} contains {dataset} data, expected {args.dataset}")
    copy_inputs(args.data, archive)
    manifest = read_json(archive / "inputs/manifest.json")
    path = archive / FEATURES
    if digest(path) != manifest["embeddings_sha256"] or manifest["future_events_in_interactions"] != 0:
        raise ValueError("Expected the frozen training-period text vectors")
    text = np.load(path, allow_pickle=False)
    items = data.split.items
    if text.shape != (len(items), 768) or not np.isfinite(text).all():
        raise ValueError("Text embeddings are not aligned with the training catalog")
    device = torch.device(args.device)
    fit_book(archive, dataset, "sid", text, device, args, manifest, items)
    if args.only_sid:
        return
    teacher = archive / "cfid/sasrec"
    teacher.mkdir(parents=True, exist_ok=True)
    if not (teacher / "training.json").exists():
        train_teacher(archive, teacher, device, args.sasrec_epochs)
    settings = read_json(teacher / "training.json")
    if (settings["codebook_design_sha256"] != data.metadata["codebook_design_sha256"]
            or settings["validation_design_sha256"] != data.metadata["validation_design_sha256"]
            or settings["items_sha256"] != manifest["items_sha256"]
            or settings["embeddings_sha256"] != digest(teacher / "items.npz")
            or settings["checkpoint_sha256"] != digest(teacher / "model.pth")
            or settings.get("max_epochs") != args.sasrec_epochs):
        raise ValueError("The rebuilt SASRec teacher uses different data or settings")
    with np.load(teacher / "items.npz", allow_pickle=False) as saved:
        features = centered(saved["embeddings"])
    if features.shape != (len(items), 64):
        raise ValueError("Expected one 64-dimensional SASRec vector per training item")
    cf_residual, r2 = residual(text, features, 1.0)
    print(f"Training-catalog ridge R² = {r2:.6f}", flush=True)
    fit_book(archive, dataset, "residual", unit_rows(cf_residual), device, args, manifest, items, train_r2=r2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS, help="packaged dataset (default Beauty)")
    parser.add_argument("--data", type=Path, help="override the frozen input directory")
    parser.add_argument("--out", type=Path, default=ROOT / "rebuilt-codebooks")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--steps", type=int, default=60000)
    parser.add_argument("--sasrec-epochs", type=int, default=100)
    parser.add_argument("--only-sid", action="store_true")
    args = parser.parse_args()
    args.data = args.data or archive_for(args.dataset or "Beauty")
    if args.out.resolve() == args.data.resolve() or args.steps < 1 or args.sasrec_epochs < 1:
        parser.error("Use a separate output directory and positive training limits")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        parser.error("Choose a GPU runtime in Colab")
    args.out.mkdir(parents=True, exist_ok=True)
    with run_lock(args.out):
        build(args)


if __name__ == "__main__":
    main()
