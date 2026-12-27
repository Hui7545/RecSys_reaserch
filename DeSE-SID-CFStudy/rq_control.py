"""Prepare the archived Beauty RQ-VAE SIDs for the shared five-digit T5 setup."""

from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from compare import PREFIX, REFERENCE, RQ, ROOT
from beauty_data import CACHE, digest, load_data, processed_dir, read
from provenance import write_json
from train_tiger import configure
from genrec.models.TIGER.model import TIGER
from genrec.models.TIGER.tokenizer import TIGERTokenizer


OUTPUT = PREFIX / "rq_control"
DESE_RUN = REFERENCE / "tiger/seed-42"
FILES = ("Beauty.sem_ids", "sid_stats.json", "training.json")


def verify_sources(items, users, sequences):
    rq_sid = RQ / "items.sem_ids"
    rq_manifest = read(RQ / "sid.json")
    rq_config = read(RQ / "effective-config.json")
    dese_sid = REFERENCE / "Beauty.sem_ids"
    dese_training = read(REFERENCE / "training.json")
    dese_config = read(DESE_RUN / "effective-config.json")
    if digest(rq_sid) != rq_manifest["table"]["sha256"] or digest(dese_sid) != dese_config["sid_file"]["sha256"]:
        raise ValueError("An archived SID table differs from its recorded SHA-256")
    rq_table = read(rq_sid)
    if list(rq_table) != items or list(read(dese_sid)) != items:
        raise ValueError("RQ-VAE, DeSE, and Beauty catalog orders differ")
    if read(RQ / "validation-users.json") != read(DESE_RUN / "validation-users.json"):
        raise ValueError("RQ-VAE and DeSE use different validation cohorts")

    gris = RQ.parents[4]
    raw = Path(rq_config["cache_dir"]) / "gensid/Beauty"
    processed = processed_dir()
    embedding_name = f"Beauty.emb-{rq_manifest['embedder']}-td.npy"
    data_receipt = gris / "manifests/data/Beauty.json"
    embedding_receipt = gris / f"manifests/embeddings/Beauty/{rq_manifest['embedder']}.json"
    # Compare the same RQ inputs against its recorded receipts and the DeSE cache.
    rq_inputs = (data_receipt, embedding_receipt, gris / "configs/protocol.json",
                 raw / embedding_name, raw / "Beauty.inter.json", processed / "id_mapping.json")
    if {p.name: digest(p) for p in rq_inputs} != rq_manifest["inputs_sha256"]:
        raise ValueError("The RQ-VAE inputs differ from their archived checksums")
    for name in (embedding_name, "Beauty.inter.json"):
        if digest(CACHE / name) != rq_manifest["inputs_sha256"][name]:
            raise ValueError(f"The RQ-VAE and DeSE caches differ for {name}")
    if read(raw / "item_raw2id.mapping.json") != {item: index for index, item in enumerate(items)}:
        raise ValueError("The RQ-VAE text vectors use a different item order")
    text = processed / "metadata.sentence.json"
    rows = read(text)
    embedding = read(embedding_receipt)
    text_hashes = {p.name: digest(p) for p in (text, processed / "id_mapping.json")}
    if (text_hashes != embedding["inputs_sha256"] or [rows[item] for item in items] != read(CACHE / "texts.json")
            or embedding["model"] != dese_training["encoder"] or embedding["shape"] != dese_training["embedding_shape"]
            or embedding["numpy"]["sha256"] != rq_manifest["inputs_sha256"][embedding_name]):
        raise ValueError("RQ-VAE and DeSE text sources or vectors differ")

    data = read(data_receipt)
    files = {p.name: p for p in (processed / "all_seqs.json", processed / "id_mapping.json", text,
                                  raw / "Beauty.inter.json", raw / "item_raw2id.mapping.json")}
    known = {Path(entry["path"]).name: entry["sha256"] for entry in data["processed_files"]}
    if {name: digest(path) for name, path in files.items()} != known:
        raise ValueError("Beauty histories or catalog differ from the GrIS preprocessing receipt")
    split = dese_training["split"]
    train_sizes = [len(sequence) - 2 for sequence in sequences]
    if (split["holdout_per_user"] != 2 or sum(train_sizes) != split["train_interactions"]
            or sum(train_sizes) - len(users) != data["train_prefix_target_pairs"]
            or data["train_prefix_target_pairs"] != split["train_adjacent_pairs"]
            or len({int(item) for sequence in sequences for item in sequence[:-2]}) != data["train_catalog_size"]
            or data["train_catalog_size"] != split["train_catalog_size"]
            or rq_config["split_sizes"] != dese_config["split_sizes"]):
        raise ValueError("RQ-VAE and DeSE do not use the same Beauty training split")

    rq_checkpoint = rq_manifest["rqvae_checkpoint"]
    if digest(Path(rq_checkpoint["path"])) != rq_checkpoint["sha256"]:
        raise ValueError("The RQ-VAE quantizer checkpoint differs from its archived checksum")
    codes = np.asarray(list(rq_table.values()))
    widths = [256] * 4
    if (rq_manifest["codebook_sizes"] != widths or rq_config["rq_codebook_size"] != widths
            or codes.shape != (len(items), 4) or codes.dtype.kind not in "iu" or codes.min() < 0
            or (codes.max(axis=0) + 1).tolist() != widths or not rq_manifest["rqvae"]["fully_trained"]):
        raise ValueError("Expected the archived four-digit 256-entry RQ-VAE codebooks")
    provenance = {"method": "rqvae_archived_five_digit_control", "dataset": dese_training["dataset"],
                  "encoder": embedding["model"], "embedding_shape": embedding["shape"],
                  "embedding_revision": embedding["revision"], "split": split,
                  "rq_source": {"table": rq_manifest["table"], "manifest_sha256": digest(RQ / "sid.json"),
                                "quantizer_checkpoint": rq_checkpoint, "quantizer": rq_manifest["rqvae_settings"],
                                "full_catalog_kmeans": rq_manifest["full_catalog_kmeans"], "seed": rq_manifest["seed"],
                                "inputs_sha256": rq_manifest["inputs_sha256"]},
                  "dese_reference_sid_sha256": dese_config["sid_file"]["sha256"],
                  "dese_reference_config_sha256": digest(DESE_RUN / "effective-config.json"),
                  "preprocessing_sha256": known,
                  "dese_input_sha256": {name: digest(CACHE / name) for name in
                                        ("items.json", "texts.json", "Beauty.inter.json", embedding_name)},
                  "training_graph": "none", "cf_objective": False,
                  "leaf_order": "zero-based catalog index order within each full four-digit prefix",
                  "level_tokens_shared_across_parents": True}
    return codes, provenance, dese_config


def append_leaf(items, codes):
    """Give each item a distinct path without renumbering residual codewords."""
    table, counts = {}, Counter()
    for item, values in zip(items, codes, strict=True):
        prefix = tuple(values.tolist())
        table[item] = [*prefix, counts[prefix]]
        counts[prefix] += 1
    disambiguated = np.asarray(list(table.values()))
    np.testing.assert_array_equal(disambiguated[:, :4], codes)
    if (Counter(counts.values()) != {1: len(items) - 4, 2: 2}
            or Counter(disambiguated[:, 4]) != {0: len(items) - 2, 1: 2}
            or len(np.unique(disambiguated, axis=0)) != len(items)):
        raise ValueError("The four-digit collisions or five-digit uniqueness differ from the archived run")
    stats = {"n_items": len(items), "sid_length": 5, "codebook_sizes": [256, 256, 256, 256, 2],
             "distinct_prefixes": [len(np.unique(disambiguated[:, :d], axis=0)) for d in range(1, 6)],
             "before_leaf": {"num_unique_sids": len(counts), "num_colliding_items": 4,
                             "collision_rate": (len(items) - len(counts)) / len(items), "max_collision_group_size": 2},
             "after_leaf": {"num_unique_sids": len(items), "num_colliding_items": 0,
                            "collision_rate": 0.0, "max_collision_group_size": 1}}
    return table, stats


def verify_tiger(directory, table, reference):
    requested, actual = configure(DESE_RUN, directory, OUTPUT / "tiger/seed-42")
    widths = requested["rq_codebook_size"]
    original = read(DESE_RUN / "requested-config.json")
    varying = {"rq_codebook_size", "sem_ids_path", "run_id", "log_dir", "tensorboard_log_dir", "ckpt_dir", "final_metrics_file"}
    if any(requested.get(key) != original.get(key) for key in (requested.keys() | original.keys()) - varying):
        raise ValueError("Shared trainer changed settings apart from the SID slot allocation and local run paths")
    if widths != [256, 256, 256, 256, 511] or actual != [256, 256, 256, 256, 2]:
        raise ValueError("The RQ-VAE control has an unexpected SID token budget")
    config = {**reference, **requested, "device": "cpu", "accelerator": None}
    mapping = read(processed_dir() / "id_mapping.json")
    dataset = SimpleNamespace(id_mapping=mapping, item2id=mapping["item2id"], user2id=mapping["user2id"])
    tokenizer = TIGERTokenizer(config, dataset)
    model = TIGER(config, dataset, tokenizer)
    offsets = 1 + np.r_[0, np.cumsum(widths[:-1])]
    np.testing.assert_array_equal([tokenizer.item2tokens[item] for item in table], np.asarray(list(table.values())) + offsets)
    parameters = sum(p.numel() for p in model.parameters())
    if (tokenizer.n_digit != 5 or tokenizer.vocab_size != reference["vocab_size"] or tokenizer.vocab_size != 3537
            or model.maybe_duplicates or parameters != reference["n_parameters"]):
        raise ValueError("The RQ-VAE input did not produce unique paths with the original T5 budget")
    return {"allocated_sid_widths": widths, "actual_sid_widths": actual, "vocab_size": tokenizer.vocab_size,
            "parameters": parameters, "world_size_for_training": reference["world_size"],
            "validation_users": reference["validation_users"], "verification_device": "cpu"}


def main():
    items, users, sequences, _ = load_data()
    original, training, reference = verify_sources(items, users, sequences)
    table, stats = append_leaf(items, original)
    OUTPUT.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=OUTPUT) as staging:
        stage = Path(staging)
        write_json(stage / FILES[0], table)
        write_json(stage / FILES[1], stats)
        write_json(stage / FILES[2], training)
        training["tiger"] = verify_tiger(stage, table, reference)
        training["exported_sid_sha256"] = digest(stage / FILES[0])
        training["export_code_sha256"] = digest(Path(__file__))
        training["trainer_code_sha256"] = digest(ROOT / "DeSE-SID/train_tiger.py")
        write_json(stage / FILES[2], training)
        for filename in FILES:
            path = OUTPUT / filename
            if path.exists() and digest(path) != digest(stage / filename):
                raise FileExistsError(f"Preserving different archived data at {path}")
        for filename in FILES:
            path = OUTPUT / filename
            if not path.exists():
                (stage / filename).replace(path)
    print(f"Prepared {len(table)} unique SIDs in {OUTPUT}", flush=True)
    print(training["tiger"], flush=True)


if __name__ == "__main__":
    main()
