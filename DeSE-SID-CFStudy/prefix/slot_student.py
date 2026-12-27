"""Write out-of-fold Beauty GRU logits for the hard-SE SID codebook."""

import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np
import torch


HERE = Path(__file__).resolve().parent
CODEBOOK = HERE / "outputs/Beauty/se/Beauty.sem_ids"
OUTPUT = HERE / "outputs/slots"
SEED = 42
N_FOLDS = 3
CPU_THREADS = 3

# Load the probe beside this script. Other experiments also have a probe.py.
spec = importlib.util.spec_from_file_location("slot_student_probe", HERE / "probe.py")
probe = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = probe
spec.loader.exec_module(probe)
from beauty_data import processed_dir


def training_rows(sequences, train):
    """Match train.teacher_folds, including the within-fold query order."""
    queries = np.array([(user, step) for user, sequence in enumerate(sequences)
                        for step in range(1, len(sequence) - 2)], dtype=np.int64)
    targets = np.array([sequences[user][step] for user, step in queries], dtype=np.int64)
    np.testing.assert_array_equal(train.target.numpy(), targets)
    user_folds = np.empty(len(sequences), dtype=np.int64)
    permutation = np.random.default_rng(SEED).permutation(len(sequences))
    user_folds[permutation] = np.arange(len(sequences)) % N_FOLDS
    row_folds = user_folds[queries[:, 0]]
    held = [np.flatnonzero(row_folds == fold) for fold in range(N_FOLDS)]
    order = np.concatenate(held)
    np.testing.assert_array_equal(np.sort(order), np.arange(probe.N_TRAIN))
    return queries, row_folds, held, order


def select(part, rows):
    return probe.Examples(part.history[rows], part.length[rows], part.target[rows])


@torch.inference_mode()
def predict(model: probe.SIDGRU, held, catalog, bucket_logits, leaf_logits):
    model.eval()
    bias = model.bucket_bias.weight
    valid_buckets = catalog.allowed.any(dim=1)
    bucket_hits, leaf_hits = 0, 0
    for start in range(0, len(held), probe.BATCH_SIZE):
        batch = slice(start, start + probe.BATCH_SIZE)
        prefix, leaf = model(catalog.tokens[held.history[batch]], held.length[batch])
        bucket_logits[batch] = prefix.numpy()
        leaf_logits[batch] = leaf.numpy()

        labels = catalog.tokens[held.target[batch]]
        bucket, slot = labels[:, 3], labels[:, 4]
        bucket_rank = probe.stable_rank(prefix.masked_fill(~valid_buckets, -torch.inf), bucket)
        conditional = (leaf + bias[bucket]).masked_fill(~catalog.allowed[bucket], -torch.inf)
        leaf_rank = probe.stable_rank(conditional, slot)
        bucket_hits += int((bucket_rank <= 20).sum())
        leaf_hits += int((leaf_rank == 1).sum())
    return bias.numpy(), bucket_hits / len(held), leaf_hits / len(held)


def run(output):
    torch.set_num_threads(CPU_THREADS)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    device = torch.device("cpu")
    items, users, sequences, _ = probe.load_data()
    train, _, _ = probe.examples(sequences, device)
    catalog = probe.read_catalog(CODEBOOK, items, device)
    queries, row_folds, held_rows, order = training_rows(sequences, train)
    users_by_row, steps_by_row = queries.T
    n_buckets, n_slots = probe.WIDTHS[-2:]
    shapes = {"bucket_logits": (len(train), n_buckets), "leaf_logits": (len(train), n_slots),
              "bucket_bias": (N_FOLDS, n_buckets, n_slots)}
    arrays = {key: np.empty(shape, dtype=np.float32) for key, shape in shapes.items()}
    arrays.update(target=train.target.numpy()[order], fold=row_folds[order],
                  user_index=users_by_row[order], step=steps_by_row[order])

    dataset = processed_dir()
    input_files = (probe.CACHE / "items.json", probe.CACHE / "Beauty.inter.json",
                   dataset / "all_seqs.json", dataset / "id_mapping.json")
    recorded_folds = probe.read(CODEBOOK.with_name("training.json"))["crossfit"]
    training = []
    start = 0
    for fold, rows in enumerate(held_rows):
        fit_rows = np.flatnonzero(row_folds != fold)
        fit_users = np.unique(users_by_row[fit_rows])
        test_users = np.unique(users_by_row[rows])
        if np.intersect1d(fit_users, test_users).size or len(fit_users) + len(test_users) != len(users):
            raise ValueError(f"Training and evaluation users do not partition fold {fold}")
        if (recorded_folds[fold]["queries"] != len(rows)
                or recorded_folds[fold]["fit_users"] != len(fit_users)):
            raise ValueError(f"Student and teacher fold {fold} disagree")
        print(f"Fold {fold}: {len(fit_rows)} fit rows, {len(rows)} held-out rows", flush=True)
        model, trace = probe.fit(select(train, fit_rows), catalog, SEED)
        span = slice(start, start + len(rows))
        bias, bucket_top20, leaf_top1 = predict(model, select(train, rows), catalog,
                                               arrays["bucket_logits"][span], arrays["leaf_logits"][span])
        arrays["bucket_bias"][fold] = bias
        training.append({"fold": fold, "fit_rows": len(fit_rows), "fit_users": len(fit_users),
                         "held_rows": len(rows), "held_users": len(test_users),
                         "bucket_top20": bucket_top20, "leaf_top1_given_bucket": leaf_top1, "trace": trace})
        print(f"  Bucket Top-20 {bucket_top20:.4%}, leaf Top-1 given bucket {leaf_top1:.4%}", flush=True)
        start = span.stop

    for key, shape in shapes.items():
        values = arrays[key]
        if values.shape != shape or values.dtype != np.float32 or not np.isfinite(values).all():
            raise ValueError(f"Invalid {key} in student artifact")
    for key in ("target", "fold", "user_index", "step"):
        if arrays[key].shape != (probe.N_TRAIN,) or arrays[key].dtype != np.int64:
            raise ValueError(f"Invalid {key} in student artifact")
    np.testing.assert_array_equal(np.lexsort((arrays["step"], arrays["user_index"], arrays["fold"])),
                                  np.arange(probe.N_TRAIN))

    prediction = output / "student.npz"
    probe.save(prediction, arrays)
    manifest = {"codebook": str(CODEBOOK.relative_to(probe.WORKSPACE)), "codebook_sha256": probe.digest(CODEBOOK),
                "inputs_sha256": {path.name: probe.digest(path) for path in input_files},
                "predictions_sha256": probe.digest(prediction),
                "code_sha256": {path.name: probe.digest(path) for path in
                                (Path(__file__), HERE / "probe.py", HERE / "train.py",
                                 probe.WORKSPACE / "DeSE-SID-Rank/beauty_data.py")},
                "protocol": {"seed": SEED, "n_folds": N_FOLDS, "rows": len(train), "order": ["fold", "user_index", "step"],
                             "device": str(device), "cpu_threads": CPU_THREADS, "deterministic_algorithms": True,
                             "epochs": probe.EPOCHS, "batch_size": probe.BATCH_SIZE, "max_history": probe.MAX_HISTORY,
                             "widths": list(probe.WIDTHS), "torch": str(torch.__version__), "numpy": np.__version__},
                "folds": training}
    probe.save(output / "student.json", manifest)
    print(prediction, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    run(parser.parse_args().output)


if __name__ == "__main__":
    main()
