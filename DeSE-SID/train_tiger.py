"""Train Beauty TIGER with the GrIS T5 settings and one shared global batch across GPUs."""

import argparse
import hashlib
import json
import os
import sys
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import BatchSampler, DataLoader, RandomSampler
from transformers.optimization import get_scheduler

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "graph-informed-sids"))

from genrec.pipeline import Pipeline
from genrec.utils import get_total_steps


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def file_record(path):
    return {"path": str(path), "size": path.stat().st_size, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


class GlobalBatchShard(BatchSampler):
    """All ranks draw the same permutation. Split even the short final batch without padding."""

    def __iter__(self):
        for rows in super().__iter__():
            yield rows[dist.get_rank()::dist.get_world_size()]


def configure(reference, sid_dir, out):
    requested = read_json(reference / "requested-config.json")
    gris = (sid_dir / "items.sem_ids").is_file()
    sid = sid_dir / ("items.sem_ids" if gris else "Beauty.sem_ids")
    stats = read_json(sid_dir / ("sid.json" if gris else "sid_stats.json"))
    widths = stats["codebook_sizes"]
    codes = np.asarray(list(read_json(sid).values()))
    if (codes.shape != (12101, 5) or codes.dtype.kind not in "iu"
            or (codes.max(axis=0) + 1).tolist() != widths or len(np.unique(codes, axis=0)) != len(codes)):
        raise ValueError("Invalid Beauty codebook or inconsistent SID statistics")
    if gris:
        if file_record(sid)["sha256"] != stats["table"]["sha256"]:
            raise ValueError("GrIS codebook differs from its archived checksum")
        # GrIS encodes cold items as [-1, -1, -1, -1, rank]. Keep its tokenizer offsets.
        cold = codes[(codes < 0).any(axis=1)]
        if len(cold) != stats["unclustered"] or (cold[:, :-1] != -1).any() or (cold[:, -1] < 0).any():
            raise ValueError("Unexpected GrIS cold-item codes")
        method, encoder = "GrIS", stats["embedder"]
    else:
        if codes.min() < 0:
            raise ValueError("DeSE-SID codes must be nonnegative")
        training = read_json(sid_dir / "training.json")
        encoder = training["encoder"]
        method = "DeSE-SID-text-only" if training.get("training_graph") == "text_cosine_knn" else "DeSE-SID"
    encoder_name = "Qwen" if "qwen" in encoder.lower() else "T5"
    # Reserve spare slots after the last SID digit to match the GrIS embedding table exactly.
    spare = sum(requested["rq_codebook_size"]) - sum(widths)
    if spare < 0:
        raise ValueError("Codebook exceeds the reference embedding budget")
    requested.update(
        rq_codebook_size=[*widths[:-1], widths[-1] + spare], sem_ids_path=str(sid),
        run_id=f"Beauty-{method}-{encoder_name}-DDP-seed{requested['rand_seed']}",
        log_dir=str(out / "logs"), ckpt_dir=str(out / "checkpoints"),
        tensorboard_log_dir=str(out / "tensorboard"), final_metrics_file=str(out / "metrics.json"),
    )
    return requested, widths


def create_loaders(pipeline, reference, out):
    config, acc = pipeline.config, pipeline.accelerator
    data = pipeline.tokenized_datasets
    val = pipeline._maybe_limit_validation_dataset(data["val"])
    users = list(pipeline.split_datasets["val"]["user"])
    selection = {"rand_seed": config["rand_seed"], "indices": val.indices, "users": [users[i] for i in val.indices]}
    if selection != read_json(reference / "validation-users.json"):
        raise ValueError("Validation cohort differs from the GrIS T5 baseline")
    if acc.is_main_process:
        write_json(out / "validation-users.json", selection)

    generator = torch.Generator().manual_seed(config["rand_seed"])
    sampler = RandomSampler(data["train"], generator=generator)
    batches = GlobalBatchShard(sampler, config["train_batch_size"], drop_last=False)
    workers = config["num_workers"]
    train = DataLoader(data["train"], batch_sampler=batches, num_workers=workers,
                       pin_memory=True, persistent_workers=workers > 0)
    # Accelerate splits evaluation batches and removes any tail padding in gather_for_metrics.
    acc.dataloader_config.split_batches = True
    def evaluation_loader(dataset):
        loader = DataLoader(dataset, batch_size=config["eval_batch_size"], num_workers=workers,
                            pin_memory=True, persistent_workers=workers > 0)
        return acc.prepare_data_loader(loader)

    return train, evaluation_loader(val), evaluation_loader(data["test"]), val.indices


@torch.no_grad()
def evaluate(pipeline, loader, expected_indices, *, save_to=None):
    acc, model = pipeline.accelerator, pipeline.model
    evaluator = pipeline.trainer.evaluator
    model.eval()
    predictions, targets, indices = [], [], []
    for batch in loader:
        pred = model.generate(batch, n_return_sequences=evaluator.maxk)["preds"]
        # A rank can finish all its beams early. Keep the same shape for the collective.
        pred = torch.nn.functional.pad(pred, (0, pipeline.tokenizer.n_digit - pred.size(-1)))
        pred, labels, ids = acc.gather_for_metrics((pred, batch["labels"], batch["idx"]))
        predictions.append(pred.cpu())
        targets.append(labels.cpu())
        indices.append(ids.cpu())
    if torch.cat(indices).tolist() != list(expected_indices):
        raise ValueError("Distributed evaluation lost, duplicated or reordered rows")
    pred, labels = torch.cat(predictions), torch.cat(targets)
    scores = evaluator.calculate_metrics({"preds": pred}, labels)
    if save_to is not None and acc.is_main_process:
        test = pipeline.split_datasets["test"]
        asins = [seq[-1] for seq in test["item_seq"]]
        expected = [pipeline.tokenizer.item2tokens[item] for item in asins]
        if not np.array_equal(labels[:, :-1].numpy(), expected):
            raise ValueError("Test labels do not match the SID of each user's last item")
        tmp = save_to.with_suffix(".part.npz")
        np.savez_compressed(
            tmp, preds=pred.numpy(), target_sid_tokens=labels.numpy(), user=np.array(list(test["user"])),
            target_asin=np.array(asins), target_item_id=np.array([pipeline.tokenizer.item2id[a] for a in asins]),
            collision_cnts=np.ones(pred.shape[:2], dtype=np.int16), **{k: v.numpy() for k, v in scores.items()},
        )
        tmp.replace(save_to)
    return {name: values.mean().item() for name, values in scores.items()}


def fit(pipeline, train, val, val_indices, checkpoint, out):
    config, acc = pipeline.config, pipeline.accelerator
    model = acc.prepare_model(pipeline.model)
    if not isinstance(model, torch.nn.parallel.DistributedDataParallel):
        raise RuntimeError("Expected a distributed T5 model")
    # Common initialization and shuffle, independent per-rank dropout streams.
    torch.cuda.manual_seed(config["rand_seed"] + acc.process_index)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"])
    scheduler = get_scheduler(config["scheduler"], optimizer=optimizer, num_warmup_steps=config["warmup_steps"],
                              num_training_steps=get_total_steps(config, train))
    acc.init_trackers(config["run_id"])
    history = []
    best_epoch, best_score = 0, -1.0
    n_train = len(train.dataset)
    for epoch in range(1, config["epochs"] + 1):
        start = time.monotonic()
        model.train()
        epoch_loss = torch.zeros((), device=acc.device)
        seen = 0
        for step, batch in enumerate(train):
            batch = {key: value.to(acc.device, non_blocking=True) for key, value in batch.items()}
            local_count = len(batch["labels"])
            seen += local_count
            global_count = min(config["train_batch_size"], n_train - step * config["train_batch_size"])
            optimizer.zero_grad(set_to_none=True)
            # TIGER uses exactly five SID labels and EOS per example. Compensate for
            # DDP's mean across ranks when the last batch is split 86/85/85/85.
            loss = model(batch).loss * (acc.num_processes * local_count / global_count)
            acc.backward(loss)
            torch.nn.utils.clip_grad_norm_(model.parameters(), config["max_grad_norm"], error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            epoch_loss += loss.detach()
        total_seen = acc.reduce(torch.tensor(seen, device=acc.device), reduction="sum").item()
        if total_seen != n_train or scheduler.last_epoch != epoch * len(train):
            raise RuntimeError("Training sample count or scheduler step mismatch")
        mean_loss = acc.reduce(epoch_loss, reduction="mean").item() / len(train)
        metrics = evaluate(pipeline, val, val_indices)
        score = metrics[config["val_metric"]]
        if score > best_score:
            best_epoch, best_score = epoch, score
            if acc.is_main_process:
                temp = checkpoint.with_suffix(".tmp")
                torch.save(pipeline.model.state_dict(), temp)
                temp.replace(checkpoint)
        if acc.is_main_process:
            seconds = round(time.monotonic() - start, 2)
            history.append({"evaluation": epoch, **metrics, "train_loss": mean_loss, "seconds": seconds,
                            "optimizer_steps": scheduler.last_epoch, "lr": scheduler.get_last_lr()[0],
                            "train_examples": total_seen, "best_epoch": best_epoch})
            write_json(out / "validation-curve.json", history)
            acc.log({"Loss/train_loss": mean_loss, **{f"Val_Metric/{k}": v for k, v in metrics.items()}}, step=epoch)
            pipeline.log(f"Epoch {epoch}/{config['epochs']} loss={mean_loss:.5f} val={metrics} "
                         f"best={best_epoch} steps={scheduler.last_epoch} seconds={seconds}")
        if epoch - best_epoch >= config["patience"]:
            break
    acc.wait_for_everyone()
    return best_epoch, best_score, epoch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-dir", type=Path, required=True, help="GrIS Beauty recdmon-t5/seed-42 run")
    parser.add_argument("--sid-dir", type=Path, default=ROOT / "outputs/Beauty/bottom_up/balanced_k3",
                        help="DeSE-SID output or archived GrIS run containing items.sem_ids")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    reference = args.reference_dir.resolve()
    sid_dir = args.sid_dir.resolve()
    if (sid_dir / "items.sem_ids").is_file() and not args.output_dir:
        parser.error("Specify a separate --output-dir for a GrIS codebook")
    out = (args.output_dir or sid_dir / "tiger/seed-42").resolve()
    if (out / "validation-curve.json").exists():
        raise FileExistsError(f"Run already exists in {out}. Choose a new --output-dir.")
    if int(os.environ.get("WORLD_SIZE", "1")) < 2:
        parser.error("Launch with torchrun --standalone --nproc-per-node=4")
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    baseline = read_json(reference / "effective-config.json")
    requested, widths = configure(reference, sid_dir, out)
    pipeline = Pipeline(model_name="TIGER", dataset_name="AmazonReviews2014", config_dict=requested, test_nrows=None)
    config, acc = pipeline.config, pipeline.accelerator
    n_params = sum(p.numel() for p in pipeline.model.parameters())
    split_sizes = {key: len(dataset) for key, dataset in pipeline.tokenized_datasets.items()}
    if (not config["use_ddp"] or acc.mixed_precision != "no" or pipeline.model.maybe_duplicates
            or n_params != baseline["n_parameters"] or split_sizes != baseline["split_sizes"]
            or set(pipeline.tokenizer.item2tokens) != set(pipeline.raw_dataset.id_mapping["id2item"][1:])):
        raise ValueError("Unexpected DDP, precision, SID coverage, model size or split sizes")
    ignore = {"run_local_time", "use_ddp", "device", "accelerator", "run_id", "sem_ids_path", "rq_codebook_size",
              "log_dir", "ckpt_dir", "tensorboard_log_dir", "final_metrics_file"}
    for key in config.keys() - ignore:
        if config[key] != baseline[key]:
            raise ValueError(f"GrIS config mismatch for {key}: {config[key]} vs {baseline[key]}")
    world = acc.num_processes
    if config["train_batch_size"] % world or config["eval_batch_size"] % world:
        raise ValueError("World size must divide both global batches")
    train, val, test, indices = create_loaders(pipeline, reference, out)
    checkpoint = out / "checkpoints/best.pth"
    if acc.is_main_process:
        report = {k: v for k, v in config.items() if k != "accelerator"}
        report.update(device=str(config["device"]), mixed_precision=acc.mixed_precision, compile=False,
                      cuda_version=torch.version.cuda, gpu=torch.cuda.get_device_name(), world_size=world,
                      backend=dist.get_backend(), software={p: version(p) for p in baseline["software"]},
                      n_parameters=n_params, split_sizes=split_sizes, vocab_size=pipeline.tokenizer.vocab_size,
                      local_train_batch_size=config["train_batch_size"] // world,
                      local_eval_batch_size=config["eval_batch_size"] // world,
                      optimizer_steps_per_epoch=len(train), planned_steps=get_total_steps(config, train),
                      sid_codebook_sizes=widths, sid_file=file_record(Path(config["sem_ids_path"])),
                      reference_dir=str(reference), validation_users=len(indices))
        write_json(out / "requested-config.json", requested)
        write_json(out / "effective-config.json", report)
        pipeline.log(f"DDP ready: {world} GPUs, {n_params} parameters, {len(train)} steps/epoch, "
                     f"{len(indices)} validation users, {split_sizes['test']} test users")
    best_epoch, best_score, stop_epoch = fit(pipeline, train, val, indices, checkpoint, out)
    pipeline.model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    metrics = evaluate(pipeline, test, range(split_sizes["test"]), save_to=out / "test-predictions.npz")
    peak = acc.gather(torch.tensor([torch.cuda.max_memory_reserved()], device=acc.device)).tolist()
    if acc.is_main_process:
        pipeline.trainer.save_final_metrics_json(metrics, epoch=best_epoch, step=best_epoch * len(train))
        write_json(out / "command-result.json", {
            "best_epoch": best_epoch, "best_val_score": best_score, "stop_epoch": stop_epoch,
            "test_results": metrics, "checkpoint": file_record(checkpoint), "peak_gpu_memory_bytes": peak,
        })
        pipeline.log(f"Finished at epoch {stop_epoch}, best epoch {best_epoch}, test={metrics}")
    acc.wait_for_everyone()
    acc.end_training()


if __name__ == "__main__":
    main()
