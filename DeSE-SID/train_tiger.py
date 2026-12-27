"""Train Beauty TIGER on one GPU with the GrIS hyperparameters."""

import argparse
import hashlib
import json
import os
import sys
import time
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers.optimization import get_scheduler

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "third_party"))

from genrec.pipeline import Pipeline
from genrec.utils import get_total_steps


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def file_record(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return {"path": str(path), "size": path.stat().st_size, "sha256": digest.hexdigest()}


def prepare_genrec_cache():
    """Convert the preserved Beauty cache to the GrIS reader's processed format."""
    beauty_cache = ROOT / "cache/Beauty"
    processed = ROOT / "cache/AmazonReviews2014/Beauty/processed"
    processed.mkdir(parents=True, exist_ok=True)
    items = read_json(beauty_cache / "items.json")
    interactions = read_json(beauty_cache / "Beauty.inter.json")
    texts = read_json(beauty_cache / "texts.json")
    if len(items) != 12101:
        raise ValueError("Expected 12,101 items in the preserved Beauty catalog")
    if not isinstance(texts, list) or len(texts) != len(items):
        raise ValueError("Expected one metadata text per Beauty item in catalog order")
    if len(interactions) != 22363 or list(interactions) != [str(index) for index in range(len(interactions))]:
        raise ValueError("Beauty interactions must preserve the complete contiguous user order")
    if len(set(items)) != len(items):
        raise ValueError("The Beauty item catalog contains duplicates")
    for indices in interactions.values():
        if len(indices) < 5 or any(not isinstance(index, int) or index < 0 or index >= len(items) for index in indices):
            raise ValueError("Beauty interaction sequence is outside the 5-core item catalog")
    users = [f"beauty-user-{user_index:05d}" for user_index in range(len(interactions))]
    user2id = {"[PAD]": 0, **{user: index + 1 for index, user in enumerate(users)}}
    item2id = {"[PAD]": 0, **{item: index + 1 for index, item in enumerate(items)}}
    all_sequences = {}
    for user, indices in interactions.items():
        all_sequences[f"beauty-user-{int(user):05d}"] = {
            "item": [items[index] for index in indices],
            "time": list(range(len(indices))),
            "rating": [5] * len(indices),
        }
    write_json(processed / "all_seqs.json", all_sequences)
    write_json(processed / "id_mapping.json", {
        "user2id": user2id, "item2id": item2id,
        "id2user": ["[PAD]", *users], "id2item": ["[PAD]", *items],
    })
    write_json(processed / "metadata.sentence.json", dict(zip(items, texts, strict=True)))
    return len(items), len(interactions), sum(len(sequence) for sequence in interactions.values())


def configure(sid_dir, out, seed, train_batch_size, eval_batch_size, num_workers, max_epochs, patience):
    sid_path = sid_dir / "Beauty.sem_ids"
    stats = read_json(sid_dir / "sid_stats.json")
    widths = stats["codebook_sizes"]
    codes_by_item = read_json(sid_path)
    codes = np.asarray(list(codes_by_item.values()))
    if (codes.shape != (12101, 5) or codes.dtype.kind not in "iu"
            or (codes.max(axis=0) + 1).tolist() != widths
            or codes.min() < 0 or len(np.unique(codes, axis=0)) != len(codes)):
        raise ValueError("Expected the complete, unique five-digit Beauty SID codebook")

    reference_widths = [6, 36, 216, 1219, 58]
    spare = sum(reference_widths) - sum(widths)
    if spare < 0:
        raise ValueError("Beauty SID codebook exceeds the reference TIGER embedding budget")

    return {
        "dataset": "AmazonReviews2014", "model": "TIGER", "category": "Beauty",
        "cache_dir": str((ROOT / "cache").resolve()),
        "log_dir": str(out / "logs"), "tensorboard_log_dir": str(out / "tensorboard"),
        "ckpt_dir": str(out / "checkpoints"), "final_metrics_file": str(out / "metrics.json"),
        "run_id": f"Beauty-DeSE-SID-T5-single-A100-seed{seed}", "rand_seed": seed,
        "reproducibility": True, "train_batch_size": train_batch_size, "eval_batch_size": eval_batch_size,
        "num_proc": 1, "eval_num_proc": 1,
        "num_workers": num_workers, "lr": 0.0003, "weight_decay": 0.05, "scheduler": "cosine",
        "warmup_steps": 10000, "steps": None, "epochs": max_epochs, "max_grad_norm": 1.0,
        "eval_interval": 1, "patience": patience, "val_eval_user_limit": 0.2, "val_on_test": False,
        "topk": [5, 10], "metrics": ["recall", "ndcg"], "val_metric": "ndcg@10",
        "metadata": "sentence", "split": "leave_one_out",
        "sent_emb_model": "sentence-transformers/sentence-t5-base", "sent_emb_batch_size": 512,
        "sent_emb_dim": 768, "sent_emb_pca": -1, "rq_faiss": False,
        "rq_n_codebooks": len(widths), "rq_codebook_size": [*widths[:-1], widths[-1] + spare],
        "rqvae_hidden_sizes": [512, 256, 128, 32], "rqvae_dropout": 0.0, "rqvae_lr": 0.4,
        "rqvae_batch_size": 1024, "rqvae_epoch": 20000, "rqvae_beta": 0.25,
        "rqvae_verbose": 500, "rqvae_low_usage_threshold": -1,
        "deduplicate_on_creation": False, "deduplicate_on_load": False, "n_user_tokens": 2000,
        "max_item_seq_len": 20, "num_beams": 20, "num_layers": 4, "num_decoder_layers": 4,
        "d_model": 128, "d_ff": 1024, "num_heads": 6, "d_kv": 64,
        "dropout_rate": 0.1, "activation_function": "relu", "feed_forward_proj": "relu",
        "sem_ids_path": str(sid_path.resolve()), "sid_codebook_sizes": widths,
        "sid_file": file_record(sid_path), "device": "cuda:0", "use_ddp": False,
        "mixed_precision": "no", "compile": False,
    }


def evaluate(pipeline, loader, *, save_to=None):
    accelerator = pipeline.accelerator
    model = pipeline.model
    evaluator = pipeline.trainer.evaluator
    model.eval()
    all_predictions = []
    all_targets = []
    with torch.inference_mode():
        for batch in loader:
            batch = {key: value.to(accelerator.device, non_blocking=True) for key, value in batch.items()}
            prediction = model.generate(batch, n_return_sequences=evaluator.maxk)["preds"]
            prediction = torch.nn.functional.pad(prediction, (0, pipeline.tokenizer.n_digit - prediction.size(-1)))
            all_predictions.append(prediction.cpu())
            all_targets.append(batch["labels"].cpu())
    predictions = torch.cat(all_predictions)
    targets = torch.cat(all_targets)
    scores = evaluator.calculate_metrics({"preds": predictions}, targets)
    metrics = {name: values.mean().item() for name, values in scores.items()}

    if save_to is not None:
        test = pipeline.split_datasets["test"]
        asins = [sequence[-1] for sequence in test["item_seq"]]
        expected = [pipeline.tokenizer.item2tokens[item] for item in asins]
        if not np.array_equal(targets[:, :-1].numpy(), expected):
            raise ValueError("Test labels do not match the SID of each user's last item")
        save_to.parent.mkdir(parents=True, exist_ok=True)
        temporary = save_to.with_suffix(".part.npz")
        np.savez_compressed(
            temporary, preds=predictions.numpy(), target_sid_tokens=targets.numpy(),
            user=np.asarray(list(test["user"])), target_asin=np.asarray(asins),
            target_item_id=np.asarray([pipeline.tokenizer.item2id[asin] for asin in asins]),
            collision_cnts=np.ones(predictions.shape[:2], dtype=np.int16),
            **{key: value.numpy() for key, value in scores.items()},
        )
        temporary.replace(save_to)
    return metrics


def fit(pipeline, train_loader, validation_loader, output_dir):
    config = pipeline.config
    model, optimizer, train_loader, validation_loader = pipeline.accelerator.prepare(
        pipeline.model,
        torch.optim.AdamW(pipeline.model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"]),
        train_loader,
        validation_loader,
    )
    scheduler = get_scheduler(
        config["scheduler"], optimizer=optimizer, num_warmup_steps=config["warmup_steps"],
        num_training_steps=get_total_steps(config, train_loader),
    )
    pipeline.trainer.model = model
    pipeline.model = model
    pipeline.accelerator.init_trackers(config["run_id"])
    history = []
    best_epoch = 0
    best_score = -1.0
    checkpoint = output_dir / "checkpoints/best.pth"
    checkpoint.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, config["epochs"] + 1):
        start = time.monotonic()
        model.train()
        total_loss = 0.0
        for batch in train_loader:
            batch = {key: value.to(pipeline.accelerator.device, non_blocking=True) for key, value in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            loss = model(batch).loss
            pipeline.accelerator.backward(loss)
            torch.nn.utils.clip_grad_norm_(model.parameters(), config["max_grad_norm"], error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            total_loss += loss.detach().item()

        metrics = evaluate(pipeline, validation_loader)
        score = metrics[config["val_metric"]]
        if score > best_score:
            best_epoch = epoch
            best_score = score
            temporary_checkpoint = checkpoint.with_suffix(".tmp")
            torch.save(pipeline.accelerator.unwrap_model(model).state_dict(), temporary_checkpoint)
            temporary_checkpoint.replace(checkpoint)
        record = {
            "evaluation": epoch, **metrics, "train_loss": total_loss / len(train_loader),
            "seconds": round(time.monotonic() - start, 2), "optimizer_steps": scheduler.last_epoch,
            "lr": scheduler.get_last_lr()[0], "best_epoch": best_epoch,
        }
        history.append(record)
        write_json(output_dir / "validation-curve.json", history)
        pipeline.accelerator.log({"Loss/train_loss": record["train_loss"], **{
            f"Val_Metric/{name}": value for name, value in metrics.items()
        }}, step=epoch)
        pipeline.log(
            f"Epoch {epoch}/{config['epochs']} loss={record['train_loss']:.5f} "
            f"val={metrics} best={best_epoch} steps={scheduler.last_epoch} seconds={record['seconds']}"
        )
        if epoch - best_epoch >= config["patience"]:
            break

    pipeline.accelerator.wait_for_everyone()
    return best_epoch, best_score, epoch, checkpoint


def package_version(name):
    try:
        return version(name)
    except PackageNotFoundError:
        return "not-installed"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sid-dir", type=Path, default=ROOT / "outputs/Beauty/bottom_up/balanced_k3")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-batch-size", type=int, default=512)
    parser.add_argument("--eval-batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--max-epochs", type=int, default=150)
    parser.add_argument("--patience", type=int, default=20)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("A CUDA GPU is required for the Colab A100 experiment")
    if torch.cuda.device_count() != 1:
        parser.error(f"Expose exactly one CUDA device, found {torch.cuda.device_count()}")
    if "WORLD_SIZE" in os.environ:
        parser.error("Run this entry point directly, without a distributed launcher")

    out = (args.output_dir or args.sid_dir / "tiger-single-a100" / f"seed-{args.seed}").resolve()
    if (out / "validation-curve.json").exists():
        parser.error(f"Run already exists in {out}. Choose a new --output-dir.")
    torch.cuda.set_device(0)
    requested = configure(
        args.sid_dir.resolve(), out, args.seed, args.train_batch_size, args.eval_batch_size,
        args.num_workers, args.max_epochs, args.patience,
    )
    cached_items, cached_users, cached_interactions = prepare_genrec_cache()
    pipeline = Pipeline(
        model_name="TIGER", dataset_name="AmazonReviews2014", config_dict=requested, test_nrows=None,
    )
    config = pipeline.config
    if pipeline.accelerator.mixed_precision != "no":
        raise ValueError(f"Expected full-precision training, got {pipeline.accelerator.mixed_precision}")
    split_sizes = {name: len(dataset) for name, dataset in pipeline.tokenized_datasets.items()}
    if (config["use_ddp"] or pipeline.model.maybe_duplicates
            or split_sizes != {"train": 131413, "val": 22363, "test": 22363}
            or len(pipeline.tokenizer.item2tokens) != 12101
            or pipeline.raw_dataset.id_mapping["id2item"][1:] != read_json(ROOT / "cache/Beauty/items.json")):
        raise ValueError("Unexpected device mode, SID coverage or Beauty split sizes")
    if (cached_items, cached_users, cached_interactions) != (12101, 22363, 198502):
        raise ValueError("Unexpected Beauty catalog, user count or interaction count")

    validation = pipeline._maybe_limit_validation_dataset(pipeline.tokenized_datasets["val"])
    validation_indices = getattr(validation, "indices", list(range(len(validation))))
    validation_users = [pipeline.split_datasets["val"]["user"][index] for index in validation_indices]
    write_json(out / "validation-users.json", {
        "rand_seed": config["rand_seed"], "indices": list(validation_indices), "users": validation_users,
    })
    loader_options = {
        "num_workers": config["num_workers"], "pin_memory": True,
        "persistent_workers": config["num_workers"] > 0,
    }
    generator = torch.Generator().manual_seed(config["rand_seed"])
    train_loader = DataLoader(
        pipeline.tokenized_datasets["train"], batch_size=config["train_batch_size"], shuffle=True,
        collate_fn=pipeline.tokenizer.collate_fn["train"], generator=generator, **loader_options,
    )
    validation_loader = DataLoader(
        validation, batch_size=config["eval_batch_size"], shuffle=False,
        collate_fn=pipeline.tokenizer.collate_fn["val"], **loader_options,
    )
    report = {key: value for key, value in config.items() if key != "accelerator"}
    report.update(
        device="cuda:0", gpu=torch.cuda.get_device_name(0), world_size=1, mixed_precision="no", compile=False,
        cuda_version=torch.version.cuda,
        software={name: package_version(name) for name in ("torch", "transformers", "accelerate", "datasets", "numpy", "pyarrow")},
        n_parameters=sum(parameter.numel() for parameter in pipeline.model.parameters()),
        split_sizes=split_sizes, vocab_size=pipeline.tokenizer.vocab_size,
        optimizer_steps_per_epoch=len(train_loader), planned_steps=config["epochs"] * len(train_loader),
        validation_users=len(validation),
    )
    write_json(out / "requested-config.json", requested)
    write_json(out / "effective-config.json", report)
    pipeline.log(
        f"Single-GPU ready: {report['gpu']}, {report['n_parameters']} parameters, "
        f"{len(train_loader)} steps/epoch, {len(validation)} validation users, {split_sizes['test']} test users"
    )

    best_epoch, best_score, stop_epoch, checkpoint = fit(pipeline, train_loader, validation_loader, out)
    pipeline.model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    test_loader = DataLoader(
        pipeline.tokenized_datasets["test"], batch_size=config["eval_batch_size"], shuffle=False,
        collate_fn=pipeline.tokenizer.collate_fn["test"], **loader_options,
    )
    if file_record(Path(config["sem_ids_path"])) != config["sid_file"]:
        raise ValueError("Beauty SID file changed during TIGER training")
    metrics = evaluate(pipeline, test_loader, save_to=out / "test-predictions.npz")
    pipeline.trainer.save_final_metrics_json(metrics, epoch=best_epoch, step=best_epoch * len(train_loader))
    write_json(out / "command-result.json", {
        "best_epoch": best_epoch, "best_val_score": best_score, "stop_epoch": stop_epoch,
        "test_results": metrics, "checkpoint": file_record(checkpoint),
        "peak_gpu_memory_bytes": torch.cuda.max_memory_reserved(),
    })
    pipeline.log(f"Finished at epoch {stop_epoch}, best epoch {best_epoch}, test={metrics}")
    pipeline.accelerator.end_training()


if __name__ == "__main__":
    main()
