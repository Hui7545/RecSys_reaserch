"""Train and evaluate the SID baseline or residual CFID TIGER experiment.

The training loop and epoch selection are adapted from chrono/train_tiger.py.
"""

import argparse
from hashlib import sha256
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import shutil
import time

import numpy as np
import torch
from transformers.optimization import get_scheduler

from .data import (BATCH_SIZE, DATASETS, ROOT, SEED, archive_for, batches, dataset_name, digest,
                   load_tiger_data, read_json, run_lock, save)
from .models import TIGER, init_seed
from .tiger_data import basket_inputs, catalog_tokens, load_tokenizer, make_batch, user_tokens
from .tiger_eval import evaluate


CONFIG_PATH = Path(__file__).with_name("tiger_config.json")
VARIANTS = ("sid", "residual")


def state_digest(model):
    digest = sha256()
    for key, tensor in model.state_dict().items():
        digest.update(key.encode())
        digest.update(tensor.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def save_state(path, state):
    temporary = path.with_suffix(".part")
    torch.save(state, temporary)
    temporary.replace(path)


def evaluate_cohort(tiger, cohort, split, tokens, device, *, catalog):
    users = user_tokens(tiger.tokenizer, cohort.users)

    def encode(start, stop):
        rows = slice(start, stop)
        batch = make_batch(cohort.history[rows], cohort.length[rows], users[rows], split, tokens, device)
        inputs, mask = basket_inputs(tiger.t5.get_input_embeddings(), batch, tiger.tokenizer.eos_token)
        return tiger.t5.encoder(inputs_embeds=inputs, attention_mask=mask).last_hidden_state, mask

    return evaluate(tiger, cohort, encode, split.items, batch_size=tiger.config["eval_batch_size"], catalog=catalog)


def fit(tiger, data, tokens, device, out, protocol, *, cfid_labels=None):
    config = tiger.config
    split, train_rows = data.split, data.train_rows
    lengths = split.train.length[train_rows]
    users = user_tokens(tiger.tokenizer, data.train_users)
    labels = torch.nn.functional.pad(tokens[split.train.target], (0, 1), value=tiger.tokenizer.eos_token)
    steps = protocol["steps_per_epoch"]
    branch = None
    parameters = list(tiger.parameters())
    if cfid_labels is not None:
        from .calendar_cfid import CFIDBranch

        branch = CFIDBranch(tiger.t5, protocol["cfid"]["size"]).to(device)
        parameters.extend(branch.parameters())
        cfid_labels = cfid_labels[split.train.target].to(device)
    optimizer = torch.optim.AdamW(parameters, lr=config["lr"], weight_decay=config["weight_decay"])
    scheduler = get_scheduler(config["scheduler"], optimizer, num_warmup_steps=config["warmup_steps"],
                              num_training_steps=steps * config["epochs"])

    folder = out / "checkpoints"
    folder.mkdir(exist_ok=True)
    latest = folder / "last-training.pth"
    trace = []
    if latest.is_file():
        state = torch.load(latest, map_location="cpu", weights_only=True)
        if state["protocol"] != protocol or state["codebook_sha256"] != digest(Path(config["sem_ids_path"])):
            raise ValueError("The saved training state uses different data or settings")
        tiger.load_state_dict(state["model"])
        if branch is not None:
            branch.load_state_dict(state["cfid"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        torch.set_rng_state(state["cpu_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(state["cuda_rng"], device=device)
        trace = state["trace"]
        del state
    if trace:
        save(out / "validation-curve.json", trace)
        print(f"Restored training through epoch {len(trace)}.", flush=True)
    best_epoch = trace[-1]["best_epoch"] if trace else 0
    best_score = trace[best_epoch - 1]["ndcg10"] if trace else -math.inf
    codebook_hash = digest(Path(config["sem_ids_path"]))
    for epoch in range(len(trace) + 1, config["epochs"] + 1):
        if best_epoch and epoch - 1 - best_epoch >= config["patience"]:
            break
        start = time.monotonic()
        tiger.train()
        rng = np.random.default_rng(np.random.SeedSequence([SEED, epoch]))
        epoch_batches = batches(lengths, rng)
        train_loss = torch.zeros((), device=device)
        cf_loss = torch.zeros((), device=device)
        seen = 0
        for step, (take, _) in enumerate(epoch_batches, 1):
            rows = train_rows[take]
            optimizer.zero_grad(set_to_none=True)
            for offset in range(0, len(rows), protocol["microbatch_size"]):
                part = rows[offset:offset + protocol["microbatch_size"]]
                batch = make_batch(split.train.history[part], split.train.length[part],
                                   users[part], split, tokens, device)
                inputs, mask = basket_inputs(tiger.t5.get_input_embeddings(), batch, tiger.tokenizer.eos_token)
                result = tiger(dict(inputs_embeds=inputs, attention_mask=mask, labels=labels[part].to(device),
                                    use_cache=False, output_hidden_states=branch is not None))
                loss = result.loss
                if branch is not None:
                    seed = SEED + epoch * len(train_rows) + seen
                    auxiliary = branch.loss(tiger.t5, result, mask, cfid_labels[part], seed)
                    loss = loss + protocol["cfid"]["weight"] * auxiliary
                    cf_loss += auxiliary.detach() * len(part)
                (loss * (len(part) / len(rows))).backward()
                train_loss += loss.detach() * len(part)
                seen += len(part)
                del result
            torch.nn.utils.clip_grad_norm_(parameters, config["max_grad_norm"], error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            if epoch == 1 and (step == 1 or step % 50 == 0):
                print(f"Epoch 1 training step {step}/{steps} in {time.monotonic() - start:.1f}s.", flush=True)
        if seen != len(train_rows) or scheduler.last_epoch != epoch * steps:
            raise RuntimeError("Training row count or scheduler step mismatch")

        metrics, _ = evaluate_cohort(tiger, data.validation, split, tokens, device, catalog=False)
        native = metrics["native"]
        previous_best = best_epoch
        if native["ndcg10"] > best_score:
            best_epoch, best_score = epoch, native["ndcg10"]
            save_state(folder / f"epoch-{epoch}.pth", tiger.state_dict())
        row = dict(epoch=epoch, best_epoch=best_epoch, **native, train_loss=train_loss.item() / seen,
                   lr=scheduler.get_last_lr()[0], seconds=round(time.monotonic() - start, 2),
                   optimizer_steps=scheduler.last_epoch)
        if branch is not None:
            row["cfid_loss"] = cf_loss.item() / seen
            row["sid_loss"] = row["train_loss"] - protocol["cfid"]["weight"] * row["cfid_loss"]
        trace.append(row)
        state = dict(model=tiger.state_dict(), optimizer=optimizer.state_dict(),
                     scheduler=scheduler.state_dict(), trace=trace, protocol=protocol,
                     codebook_sha256=codebook_hash, cpu_rng=torch.get_rng_state(),
                     cuda_rng=torch.cuda.get_rng_state(device) if device.type == "cuda" else None)
        if branch is not None:
            state["cfid"] = branch.state_dict()
        save_state(latest, state)
        del state
        save(out / "validation-curve.json", trace)
        if previous_best and previous_best != best_epoch:
            (folder / f"epoch-{previous_best}.pth").unlink(missing_ok=True)
        print(f"Epoch {epoch} in {row['seconds']:.1f}s, loss {row['train_loss']:.4f}, "
              f"validation NDCG@10 {100 * native['ndcg10']:.4f}%, "
              f"Recall@10 {100 * native['recall10']:.4f}%, best epoch {best_epoch}.", flush=True)

    checkpoint = folder / "best.pth"
    temporary = checkpoint.with_suffix(".part")
    shutil.copyfile(folder / f"epoch-{best_epoch}.pth", temporary)
    temporary.replace(checkpoint)
    return checkpoint, trace[best_epoch - 1], trace[-1]["epoch"]


def run(args, data, out):
    config = read_json(CONFIG_PATH)
    if args.smoke:
        data.train_rows = data.train_rows[:64]
        data.validation = data.validation.first(8)
        data.split.test = data.split.test.first(8)
        config.update(epochs=1, warmup_steps=1)
    tokenizer, config, widths = load_tokenizer(data, config, args.data)
    device = torch.device(args.device)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable. Choose the A100 GPU runtime in Google Colab.")
        torch.cuda.set_device(device)
        device = torch.device("cuda", torch.cuda.current_device())
    elif device.type != "cpu" or not args.smoke:
        raise ValueError("Use a CUDA device for the full run. CPU is available with --smoke.")
    if version("transformers") != "4.57.3":
        raise RuntimeError("Install requirements-colab.txt before running TIGER and its auxiliary T5 block.")
    init_seed(SEED, config["reproducibility"])
    tiger = TIGER(config, None, tokenizer)
    before = state_digest(tiger)
    lengths = data.split.train.length[data.train_rows]
    source_dir = Path(__file__).parent
    sources = ("data.py", "models.py", "tiger_data.py", "tiger_eval.py", "decode.py", "metrics.py",
               "train_tiger.py", "calendar_cfid.py")
    protocol = dict(
        data=data.metadata, initial_weights_sha256=before, microbatch_size=args.microbatch,
        steps_per_epoch=len(batches(lengths, np.random.default_rng(SEED))),
        parameters=sum(p.numel() for p in tiger.parameters()), tokenizer_vocab_size=tokenizer.vocab_size,
        actual_codebook_sizes=widths, config={k: v for k, v in config.items() if k != "sem_ids_path"},
        history_encoding="mean per SID position within each of the last 20 active days",
        training_objective="4 SID digits and EOS with ordinary token cross-entropy",
        checkpoint_selection="maximum raw Beam-20 NDCG@10 in the global validation window",
        test_decoding=["raw Beam-20", "catalog Beam-20 excluding complete pre-cutoff user history"],
        torch_version=str(torch.__version__), transformers_version=version("transformers"),
        numpy_version=np.__version__,
        deterministic_algorithms=True, smoke=args.smoke,
        device_name=torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        source_sha256={name: digest(source_dir / name) for name in sources},
    )
    cfid_labels = None
    if args.variant == "residual":
        from .calendar_cfid import load_cfid

        cfid_labels, protocol["cfid"] = load_cfid(args.data, data, args.cf_weight)
        protocol["training_objective"] += " plus weighted CFID cross-entropy on steps 1-3"
    protocol_path = out / "protocol.json"
    if protocol_path.is_file() and read_json(protocol_path) != protocol:
        raise ValueError("Existing output uses different settings or runtime. Choose a new output directory.")
    result_path = out / "test-result.json"
    if result_path.is_file():
        result = read_json(result_path)
        if (result["variant"] != args.variant or result["seed"] != SEED or result["protocol"] != protocol
                or result["codebook_sha256"] != digest(Path(config["sem_ids_path"]))):
            raise ValueError("Existing result uses a different experiment or protocol. Choose a new output directory.")
        print(f"This run is complete: {result_path}", flush=True)
        return
    save(protocol_path, protocol)
    tiger.to(device)
    tokens = catalog_tokens(data, tokenizer)
    print(f"{args.variant}: {len(data.train_rows)} training rows, {len(data.validation.users)} validation users, "
          f"{len(data.split.test.users)} test users, {protocol['device_name']}.", flush=True)
    checkpoint, validation, stopped = fit(tiger, data, tokens, device, out, protocol, cfid_labels=cfid_labels)
    tiger.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    validation_path = out / "validation-predictions.npz"
    validation_metrics, validation_arrays = evaluate_cohort(tiger, data.validation, data.split, tokens, device,
                                                           catalog=True)
    if any(validation[key] != value for key, value in validation_metrics["native"].items()):
        raise ValueError("Reloading the checkpoint changed its validation metrics")
    save(validation_path, validation_arrays)
    path = out / "test-predictions.npz"
    metrics, predictions = evaluate_cohort(tiger, data.split.test, data.split, tokens, device, catalog=True)
    save(path, predictions)
    result = dict(variant=args.variant, seed=SEED, protocol=protocol, metrics=metrics,
                  selected_epoch=validation["epoch"], stopped_epoch=stopped, validation=validation,
                  codebook_sha256=digest(Path(config["sem_ids_path"])), checkpoint_sha256=digest(checkpoint),
                  validation_metrics=validation_metrics, validation_predictions_sha256=digest(validation_path),
                  predictions_sha256=digest(path))
    save(result_path, result)
    print(json.dumps({"validation": validation_metrics, "test": metrics}, indent=2), flush=True)


def main(variant=None):
    parser = argparse.ArgumentParser(description=__doc__)
    if variant is None:
        parser.add_argument("variant", choices=VARIANTS)
    parser.add_argument("--dataset", choices=DATASETS, help="packaged dataset (default Beauty)")
    parser.add_argument("--data", type=Path, help="override the frozen data and codebook directory")
    parser.add_argument("--out", type=Path, help="directory for this experiment's checkpoints and metrics")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--microbatch", type=int, default=256)
    parser.add_argument("--cf-weight", type=float, default=0.1)
    parser.add_argument("--smoke", action="store_true", help="check one short epoch and both decoders")
    args = parser.parse_args()
    if variant is not None:
        args.variant = variant
    if not 1 <= args.microbatch <= BATCH_SIZE or not math.isfinite(args.cf_weight) or args.cf_weight <= 0:
        parser.error("Use a microbatch of 1–512 and a positive finite CFID weight")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    if args.device.startswith("cuda"):
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    args.data = args.data or archive_for(args.dataset or "Beauty")
    data = load_tiger_data(args.data)
    dataset = dataset_name(data.metadata)
    if args.dataset is not None and args.dataset != dataset:
        parser.error(f"{args.data} contains {dataset} data, expected {args.dataset}")
    out = args.out or ROOT / "runs" / dataset / ("smoke" if args.smoke else "seed-42") / args.variant
    out.mkdir(parents=True, exist_ok=True)
    with run_lock(out):
        run(args, data, out)


if __name__ == "__main__":
    main()


