"""Train the four fixed SID-GRU arms for the Beauty calendar experiment."""

import json
from pathlib import Path

import numpy as np
import torch

import codebooks
from data import MAX_HISTORY, RELATIONS, digest, prepare
import model

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "outputs/Beauty"
THREADS = 4


def main():
    torch.set_num_threads(THREADS)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    split = prepare()
    print(f"Beauty split {split.coverage}", flush=True)
    books, design = codebooks.fit(split)
    print(f"Codebook fit {design}", flush=True)
    settings = dict(seeds=list(model.SEEDS), max_history_days=MAX_HISTORY, batch_size=model.BATCH_SIZE,
                    epochs=model.EPOCHS, embedding_per_token=model.EMBEDDING, hidden_dim=model.HIDDEN,
                    learning_rate=model.LR, weight_decay=model.WEIGHT_DECAY, grad_clip=model.GRAD_CLIP,
                    device="cpu", torch_threads=THREADS, torch_version=str(torch.__version__),
                    numpy_version=np.__version__,
                    sources={path.name: digest(path) for path in (ROOT / "data.py", ROOT / "model.py", model.PROBE_PATH)})
    for name, codes in books.items():
        file = OUTPUT / name / "Beauty.sem_ids"
        model.save(file, dict(zip(split.items, codes.tolist(), strict=True)))
        design["books"][name]["sha256"] = digest(file)
    model.save(OUTPUT / "design.json", dict(
        **design, coverage=split.coverage, data_sha256=split.sources, settings=settings, relations=RELATIONS,
        optimizer_source_sha256={str(path.relative_to(ROOT.parents[1])): digest(path) for path in (
            ROOT / "codebooks.py", ROOT.parent / "chains/build.py", ROOT.parent / "roles/build.py",
            ROOT.parent / "prefix/slot_exchange.py", ROOT.parents[1] / "DeSE-SID-Rank/hard_tree.py",
            ROOT.parents[1] / "DeSE-SID-Predictive/objective.py")},
    ))
    test = split.test
    model.save(OUTPUT / "test_design.npz", dict(
        user=test.users, first_future_day=test.days, target_item=test.targets, target_user_row=test.owner,
        target_relation=test.target_relation, user_relation=test.user_relation, all_targets=test.all_target_count,
        **{f"{name}_{rule}": match for name, codes in books.items()
           for rule, match in codebooks.test_rule(codes, test).items()},
    ))
    for name, codes in books.items():
        catalog = model.make_catalog(codes, design["widths"])
        for seed in model.SEEDS:
            directory = OUTPUT / name / f"seed-{seed}"
            record = directory / "run.json"
            metrics = directory / "test.npz"
            key = dict(data_sha256=split.sources, coverage=split.coverage, settings=settings,
                       codebook_sha256=design["books"][name]["sha256"], seed=seed)
            if record.is_file() and metrics.is_file():
                document = json.loads(record.read_text())
                if document["key"] == key and document.get("metrics_sha256") == digest(metrics):
                    print(f"{name} seed {seed}: using verified cached metrics", flush=True)
                    continue
            print(f"{name} seed {seed}", flush=True)
            net, trace = model.fit(split, catalog, seed)
            values = model.evaluate(net, split, catalog)
            model.save(metrics, values)
            model.save(record, dict(key=key, trace=trace, metrics_sha256=digest(metrics)))
            print(f"  NDCG@10 {100 * values['ndcg10'].mean():.5f}%", flush=True)
    print(f"Completed {len(books) * len(model.SEEDS)} model fits. {OUTPUT}", flush=True)


if __name__ == "__main__":
    main()
