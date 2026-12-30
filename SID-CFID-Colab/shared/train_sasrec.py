"""SASRec teachers for the frozen day baskets, adapted from chrono/train_calendar_sasrec.py."""

from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn import functional as F

from .data import BATCH_SIZE, MAX_HISTORY, SEED, batches, digest, load_tiger_data, save
from .metrics import measure, top_items
from .models import SASRec, init_seed
from .train_tiger import save_state


def batch_baskets(history, lengths, split, catalog):
    ids, inverse = np.unique(history, return_inverse=True)
    starts = split.basket_ptr[ids]
    sizes = split.basket_ptr[ids + 1] - starts
    group = np.repeat(np.arange(len(ids)), sizes)
    offsets = np.r_[0, sizes.cumsum()[:-1]]
    occurrence = np.arange(len(group)) + (starts - offsets)[group]
    tokens = catalog.tokens[split.baskets[occurrence]]
    return tokens, *(torch.from_numpy(x) for x in (group, sizes, inverse.reshape(history.shape), lengths))


def scores(model, split, cohort, rows, catalog):
    """Pool simultaneous items before causal attention so their order carries no signal."""
    lengths = cohort.length[rows]
    history = cohort.history[rows, :lengths.max()]
    items, group, sizes, indices, lengths = batch_baskets(history, lengths, split, catalog)
    embedding = model.gpt2.get_input_embeddings()
    device = embedding.weight.device
    vectors = embedding(items.to(device))
    sums = vectors.new_zeros((len(sizes), vectors.shape[-1])).index_add_(0, group.to(device), vectors)
    days = sums / sizes.to(device).clamp_min(1)[:, None]
    lengths = lengths.to(device)
    mask = torch.arange(history.shape[1], device=device)[None, :] < lengths[:, None]
    hidden = model.gpt2.transformer(inputs_embeds=days[indices.to(device)], attention_mask=mask,
                                    use_cache=False).last_hidden_state
    return model.gpt2.lm_head(hidden[torch.arange(len(lengths), device=device), lengths - 1])


@torch.inference_mode()
def validate(model, split, validation, catalog):
    model.eval()
    rankings = []
    for start in range(0, len(validation.users), BATCH_SIZE):
        stop = min(start + BATCH_SIZE, len(validation.users))
        logits = scores(model, split, validation, slice(start, stop), catalog)
        ptr = validation.seen_ptr[start:stop + 1]
        row = np.repeat(np.arange(stop - start), np.diff(ptr))
        logits[row, validation.seen[ptr[0]:ptr[-1]]] = -torch.inf
        rankings.append(top_items(logits).cpu().numpy())
    metrics = measure(np.concatenate(rankings), validation)
    return {key: float(metrics[key].mean()) for key in ("recall10", "ndcg10")}


def train(archive, output, device, epochs=100):
    data = load_tiger_data(archive)
    split, train = data.split, data.split.train
    output.mkdir(parents=True, exist_ok=True)
    items_path = archive / "inputs/items.json"
    if split.items != json.loads(items_path.read_text()):
        raise ValueError("SASRec requires the shared training catalog in SID order")
    init_seed(SEED, True)
    config = dict(n_embd=64, n_layer=2, n_head=2, n_inner=256, activation_function="gelu_new",
                  embd_pdrop=0.5, attn_pdrop=0.5, layer_norm_epsilon=1e-12,
                  initializer_range=0.02, loss_type="ce")
    config.update(max_item_seq_len=MAX_HISTORY, train_batch_size=BATCH_SIZE,
                  eval_batch_size=BATCH_SIZE, resid_pdrop=0.5, lr=0.001,
                  layer_norm_epsilon=float(config["layer_norm_epsilon"]))
    catalog = SimpleNamespace(vocab_size=len(split.items), max_token_seq_len=MAX_HISTORY, eos_token=None,
                              ignored_label=-100, tokens=torch.arange(len(split.items)))
    model = SASRec(config, catalog).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["lr"], weight_decay=0.01)
    targets = torch.as_tensor(train.target, device=device)
    trace = []
    best_score, best_epoch = -1.0, 0
    for epoch in range(1, epochs + 1):
        model.train()
        total = torch.zeros((), device=device)
        rng = np.random.default_rng(np.random.SeedSequence([SEED, epoch]))
        for rows, _ in batches(train.length, rng):
            optimizer.zero_grad(set_to_none=True)
            logits = scores(model, split, train, rows, catalog)
            loss = F.cross_entropy(logits, targets[rows])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            total += loss.detach() * len(rows)
        metrics = validate(model, split, data.validation, catalog)
        if metrics["recall10"] > best_score:
            best_score, best_epoch = metrics["recall10"], epoch
            best_state = deepcopy(model.state_dict())
        row = dict(epoch=epoch, loss=total.item() / len(targets), best_epoch=best_epoch, **metrics)
        trace.append(row)
        save(output / "validation-curve.json", trace)
        print(json.dumps(row), flush=True)
        if epoch - best_epoch >= 10:
            break

    model.load_state_dict(best_state)
    vectors = model.gpt2.get_input_embeddings().weight.detach().cpu().numpy()
    if vectors.shape != (len(split.items), config["n_embd"]) or not np.isfinite(vectors).all():
        raise ValueError("Invalid SASRec item vectors")
    path = output / "items.npz"
    save(path, dict(embeddings=vectors))
    checkpoint = output / "model.pth"
    save_state(checkpoint, dict(model=best_state, config=config, epoch=best_epoch))
    save(output / "training.json", dict(config=config, seed=SEED, catalog_items=len(split.items),
         train_rows=len(targets), cutoff_utc=split.coverage["train_end_exclusive_utc"],
         selection="validation Recall@10 on unseen training-catalog items", best=trace[best_epoch - 1],
         stopped_epoch=epoch, max_epochs=epochs, items_sha256=digest(items_path), embeddings_sha256=digest(path),
         checkpoint_sha256=digest(checkpoint), torch_version=str(torch.__version__),
         device_name=torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
         codebook_design_sha256=data.metadata["codebook_design_sha256"],
         validation_design_sha256=data.metadata["validation_design_sha256"],
         source_sha256={name: digest(Path(__file__).with_name(name))
                        for name in ("train_sasrec.py", "models.py", "data.py")}))
