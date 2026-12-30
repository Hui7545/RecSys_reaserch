"""Calendar RQ-VAE training adapted from chrono/build_calendar_rq.py."""

import numpy as np
import torch

from .data import save as save_json
from .rq_recipe import STABILIZED, batches as item_batches, id_stats, initialize_codebooks, refresh_codes
from .train_tiger import save_state as save_checkpoint


CHECKPOINT_EVERY = 1000
KMEANS_ITERATIONS = 50


def warm_start(model, features, device, seed, generator):
    recipe = STABILIZED

    def dense_loss(rows):
        items = features[rows]
        return model.reconstruction_loss(model.decode(model.encode(items)), items).mean()

    parameters = list(model.encoder.parameters()) + list(model.decoder.parameters())
    warm = torch.optim.AdamW(parameters, lr=recipe.warm_lr, weight_decay=recipe.weight_decay)
    sampler = item_batches(len(features), recipe.batch_size, seed + 12, device)
    for step in range(1, recipe.warm_steps + 1):
        warm.zero_grad(set_to_none=True)
        dense_loss(next(sampler)).backward()
        warm.step()
        if step % 500 == 0 or step == recipe.warm_steps:
            print(f"RQ-VAE AE warmup {step}/{recipe.warm_steps}", flush=True)
    initialize_codebooks(model, features, generator, iterations=KMEANS_ITERATIONS)


@torch.inference_mode()
def quantized_ids(model, features):
    previous_mode = model.training
    model.eval()
    ids = [model.get_semantic_ids(batch).sem_ids.cpu().numpy() for batch in features.split(1024)]
    model.train(previous_mode)
    codes = np.concatenate(ids).astype(np.int64)
    if codes.shape != (len(features), model.n_layers):
        raise ValueError("Unexpected RQ-VAE SID matrix shape")
    return codes


def fit_stabilized(model, features, device, steps, seed, output, run_config):
    recipe = STABILIZED
    optimizer = torch.optim.AdamW(model.parameters(), lr=recipe.learning_rate, weight_decay=recipe.weight_decay)
    generator = torch.Generator(device=device).manual_seed(seed + 1)
    sampler = item_batches(len(features), recipe.batch_size, seed + 40_000, device)
    latest = output / "last-training.pth"

    def record(step, counts, mean_losses=None):
        usage = id_stats(quantized_ids(model, features), model.codebook_size)
        row = dict(step=step, refreshed=counts, **usage)
        if mean_losses is not None:
            total, reconstruction, quantization = mean_losses.tolist()
            if not np.isfinite([total, reconstruction, quantization]).all():
                raise ValueError(f"Nonfinite RQ-VAE loss at step {step}")
            row.update(loss=total, reconstruction_loss=reconstruction, quantization_loss=quantization)
        trace.append(row)
        save_checkpoint(latest, dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                        step=step, trace=trace, run_config=run_config, codebook_rng=generator.get_state(),
                        cpu_rng=torch.get_rng_state(),
                        cuda_rng=torch.cuda.get_rng_state(device) if device.type == "cuda" else None))
        save_json(output / "training-curve.json", trace)
        print(f"RQ-VAE {step}/{steps}: active={usage['active']} "
              f"triples={usage['unique_triplets']} largest_group={usage['largest_collision_group']}", flush=True)

    if latest.is_file():
        state = torch.load(latest, map_location="cpu", weights_only=True)
        if state["run_config"] != run_config:
            raise ValueError("The saved RQ-VAE state uses different inputs or settings")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        generator.set_state(state["codebook_rng"])
        torch.set_rng_state(state["cpu_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(state["cuda_rng"], device=device)
        trace, previous = state["trace"], state["step"]
        for _ in range(previous):
            next(sampler)
        print(f"Resuming RQ-VAE from step {previous}/{steps}.", flush=True)
    else:
        previous, trace = 0, []
        warm_start(model, features, device, seed, generator)
        record(0, [0] * model.n_layers)

    ramp = recipe.lr_ramp
    ramp_steps = {1: 0.15, ramp // 4 + 1: 0.35, ramp // 2 + 1: 0.65, ramp + 1: 1.0}
    model.train()
    losses = torch.zeros(3, device=device)
    refreshed = [0] * model.n_layers
    for step in range(previous + 1, steps + 1):
        if step in ramp_steps:
            optimizer.param_groups[0]["lr"] = recipe.learning_rate * ramp_steps[step]
        reconstruction, quantization, _ = model.item_losses(features[next(sampler)], 0.2)
        loss = (reconstruction + quantization).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        losses += torch.stack((loss.detach(), reconstruction.detach().mean(), quantization.detach().mean()))
        if step % recipe.refresh_every == 0:
            counts = refresh_codes(model, features, optimizer, generator, recipe.min_train_hits, recipe.max_refresh)
            refreshed = [a + b for a, b in zip(refreshed, counts, strict=True)]
        if step % CHECKPOINT_EVERY == 0 or step == steps:
            record(step, refreshed, losses / (step - previous))
            previous = step
            refreshed = [0] * model.n_layers
            losses.zero_()
    return trace


def export_codes(model, features):
    codes = quantized_ids(model, features)
    suffix = np.zeros(len(codes), dtype=np.int64)
    counts = {}
    for index, prefix in enumerate(map(tuple, codes.tolist())):
        suffix[index] = counts.get(prefix, 0)
        counts[prefix] = int(suffix[index]) + 1
    return np.column_stack((codes, suffix)), counts
