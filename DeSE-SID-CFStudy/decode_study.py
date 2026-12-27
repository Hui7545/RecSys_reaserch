"""Replay frozen Beauty TIGERs with a common decoding policy and trace pruning."""

import argparse
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "DeSE-SID-Rank"))
from beauty_data import CACHE, digest, load_data, processed_dir, read
from compare import FOLDERS, RQ
from decode import PRIOR_ARGS, T5_WEIGHT, TrieLevel, next_log_p
from prior import MAX_HISTORY, build_prior
from rank import summarize, write_arrays, write_json
from ranking import profile
from rescore import CatalogTokenizer, TIGER, history_inputs, load_model, score_paths


OUTPUT = HERE / "outputs"


def experiment(name):
    folder = FOLDERS[name]
    if name == "rq":
        return folder, folder / "items.sem_ids"
    return folder / "tiger/seed-42", folder / "Beauty.sem_ids"


def rq_model(device):
    config = read(RQ / "effective-config.json")
    config.update(accelerator=None, sem_ids_path=str(RQ / "items.sem_ids"))
    mapping = read(processed_dir() / "id_mapping.json")
    data = SimpleNamespace(id_mapping=mapping, user2id=mapping["user2id"], item2id=mapping["item2id"])
    tokenizer = CatalogTokenizer(config, data)
    model = TIGER(config, data, tokenizer)
    selected = read(RQ / "command-result.json")["checkpoint"]
    metadata = read(RQ / "sid.json")
    if digest(RQ / "items.sem_ids") != metadata["table"]["sha256"]:
        raise ValueError("RQ codebook checksum differs from the archived run")
    for path in (CACHE / "Beauty.inter.json", CACHE / "Beauty.emb-sentence-t5-base-td.npy",
                 processed_dir() / "id_mapping.json"):
        if digest(path) != metadata["inputs_sha256"][path.name]:
            raise ValueError(f"Mismatched input {path.name}")
    if digest(Path(selected["path"])) != selected["sha256"]:
        raise ValueError("RQ T5 checkpoint checksum differs from the archived run")
    model.load_state_dict(torch.load(selected["path"], map_location="cpu", weights_only=True))
    return model.eval().to(device)


def levels_for_items(tokens, device):
    """Use one terminal state per item, including items with a shared last token."""
    previous = np.zeros(len(tokens), dtype=np.int64)
    levels = []
    for depth in range(1, tokens.shape[1]):
        level = TrieLevel(tokens[:, :depth], previous, device)
        levels.append(level)
        previous = level.groups
    _, group, counts = np.unique(tokens, axis=0, return_inverse=True, return_counts=True)
    # The extra catalog index disambiguates rows only. It is never a T5 input.
    terminal = TrieLevel(np.column_stack((tokens, np.arange(len(tokens)))), previous, device)
    terminal.paths = terminal.paths[:, :-1].contiguous()
    levels.append(terminal)
    multiplicity = torch.as_tensor(counts[group], device=device)[terminal.first]
    return levels, multiplicity.float().log()


@torch.inference_mode()
def trace(model, trie, log_count, encoded, mask, probability, targets, guided):
    """Follow the Rank decoding rule, retaining all 20 candidates before top-10."""
    width = model.config["num_beams"]
    weight = T5_WEIGHT if guided else 1.0
    batch = len(mask)
    active = mask.new_zeros((batch, 1))
    paths = mask.new_empty((batch, 1, 0))
    path_score = encoded.new_zeros((batch, 1))
    alive = []
    for level in trie:
        children = level.children[active]
        token = level.paths[children, -1]
        log_p = next_log_p(model, encoded, mask, paths)
        expanded = path_score.unsqueeze(-1) + log_p.gather(2, token)
        if level is trie[-1]:
            expanded = expanded - log_count[children]
        flat = children.flatten(1)
        # Both policies mask exactly the same seen items. Only the guided one
        # uses the magnitude of the remaining prefix probability mass.
        log_mass = level.log_mass(probability).gather(1, flat.clamp_min(0))
        if not guided:
            log_mass.masked_fill_(log_mass.isfinite(), 0.0)
        score = weight * expanded.flatten(1) + log_mass
        score.masked_fill_(flat < 0, -torch.inf)
        value, keep = score.topk(min(width, len(level.paths)), dim=1)
        active = flat.gather(1, keep).clamp_min(0)
        path_score = expanded.flatten(1).gather(1, keep).masked_fill(value.isneginf(), -torch.inf)
        paths = level.paths[active]
        gold_node = torch.as_tensor(level.groups[targets], device=mask.device)
        alive.append(((active == gold_node[:, None]) & value.isfinite()).any(dim=1))
    eos = next_log_p(model, encoded, mask, paths)[:, :, model.tokenizer.eos_token]
    if not torch.isfinite(path_score).all():
        raise ValueError("Expected 20 complete, eligible item paths")
    items = trie[-1].first[active]
    final = value + weight * eos
    return items, path_score + eos, final, torch.stack(alive, dim=1)


@torch.inference_mode()
def predict(model, items, users, histories, probabilities, target, tokens, device):
    trie, log_count = levels_for_items(tokens, device)
    catalog = torch.as_tensor(tokens, device=device)
    ids, masks = history_inputs(model, items, users, histories, device)
    results = []
    for start in range(0, len(users), 32):
        batch = slice(start, start + 32)
        mass = probabilities.score(histories[batch])
        mass[profile(histories[batch], len(items)).nonzero()] = 0
        length = int(masks[batch].sum(dim=1).max())
        x, mask = ids[batch, :length], masks[batch, :length]
        encoded = model.t5.encoder(input_ids=x, attention_mask=mask).last_hidden_state
        row = {}
        for guided in (False, True):
            name = "flat" if guided else "none"
            candidates, lm, final, alive = trace(model, trie, log_count, encoded, mask, mass, target[batch], guided)
            prior_log = torch.as_tensor(mass, device=device).gather(1, candidates).log()
            if start == 0:
                counts = log_count[torch.as_tensor(trie[-1].groups, device=device)]
                independent = score_paths(model, x, mask, catalog[candidates]) - counts[candidates]
                torch.testing.assert_close(lm, independent, rtol=1e-5, atol=3e-5)
                expected = T5_WEIGHT * independent + prior_log if guided else independent
                torch.testing.assert_close(final, expected, rtol=1e-5, atol=3e-5)
            ranking = final.topk(10, dim=1).indices
            row[name] = candidates.gather(1, ranking)
            row[name + "_alive"] = alive
            # Rearrange the same completed candidates, changing the last sort only.
            alternative = lm if guided else T5_WEIGHT * lm + prior_log
            row["guided_then_t5" if guided else "rerank"] = candidates.gather(1, alternative.topk(10, dim=1).indices)
        results.append({key: value.cpu().numpy() for key, value in row.items()})
        if start % 4000 == 0:
            print(f"Decoded {start}/{len(users)}", flush=True)
    return {key: np.concatenate([row[key] for row in results]) for key in results[0]}


def run(name, device, split):
    run_dir, sid = experiment(name)
    model = rq_model(device) if name == "rq" else load_model(device, FOLDERS[name])
    items, users, sequences, _ = load_data()
    config = model.config
    if config["num_beams"] != 20 or config["max_item_seq_len"] != MAX_HISTORY or config["rand_seed"] != 42:
        raise ValueError("Mismatched decoding configuration")
    if config["n_parameters"] != sum(p.numel() for p in model.parameters()):
        raise ValueError("Mismatched model size")
    end = -2 if split == "val" else -1
    histories = [s[:end][-MAX_HISTORY:] for s in sequences]
    target = np.array([s[end] for s in sequences])
    tokens = np.array([model.tokenizer.item2tokens[item] for item in items], dtype=np.int64)
    with np.load(run_dir / "test-predictions.npz") as ref:
        np.testing.assert_array_equal(ref["user"], users)
        truth = np.array([s[-1] for s in sequences])
        np.testing.assert_array_equal(ref["target_item_id"], truth + 1)
        np.testing.assert_array_equal(ref["target_sid_tokens"][:, :-1], tokens[truth])
    # Depth zero ignores all codebook columns. Only the shape fixes the catalog size.
    prior = build_prior([s[:-2] for s in sequences], np.zeros((len(items), 5), dtype=int), depth=0, **PRIOR_ARGS)
    arrays = predict(model, items, users, histories, prior, target, tokens, device)
    metrics = {}
    for key, values in arrays.items():
        if key.endswith("_alive"):
            if (values[:, 1:] & ~values[:, :-1]).any():
                raise ValueError("A pruned item re-entered the beam")
            metrics[key] = values.sum(axis=0).tolist()
            continue
        if any(np.isin(row, history).any() for row, history in zip(values, histories)):
            raise ValueError("Generated an item already in the visible history")
        metrics[key] = summarize(values, target)
        if name == "rank" and key in ("flat", "none"):
            archive = FOLDERS[name] / "ranking" / f"beam-{key}-{split}.npz"
            with np.load(archive) as old:
                np.testing.assert_array_equal(values, old["preds"])
    out = OUTPUT / f"{name}-{split}"
    OUTPUT.mkdir(exist_ok=True)
    write_arrays(out.with_suffix(".npz"), **arrays, target=target, users=users)
    write_json(out.with_suffix(".json"), {"name": name, "split": split, "prior": PRIOR_ARGS,
               "weight": T5_WEIGHT, "history": MAX_HISTORY, "beam_width": config["num_beams"],
               "checkpoint": read(run_dir / "command-result.json")["checkpoint"]["sha256"],
               "codebook": digest(sid), "items": len(items), "users": len(users), "metrics": metrics})
    print(name, split, metrics, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", choices=FOLDERS, nargs="+")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--split", choices=("val", "test"), default="test")
    args = parser.parse_args()
    for model_name in args.models:
        run(model_name, args.device, args.split)
