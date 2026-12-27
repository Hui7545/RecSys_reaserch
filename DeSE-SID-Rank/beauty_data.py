"""Aligned Beauty item features and the original GrIS leave-two-out histories."""

import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent / "DeSE-SID"
CACHE = BASE / "cache/Beauty"
REFERENCE = BASE / "outputs/Beauty/bottom_up/balanced_k3"
OUTPUT = Path(os.environ.get("BEAUTY_RANK_OUTPUT", ROOT / "outputs/Beauty/seed-42")).resolve()
sys.path.insert(1, str(BASE))


def read(path):
    return json.loads(path.read_text())


def digest(path):
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def processed_dir():
    config = read(REFERENCE / "tiger/seed-42/effective-config.json")
    return Path(config["cache_dir"]) / "AmazonReviews2014/Beauty/processed"


def source_hashes():
    directory = processed_dir()
    return {path.name: digest(path) for path in (
        CACHE / "Beauty.inter.json", CACHE / "items.json", CACHE / "Beauty.emb-sentence-t5-base-td.npy",
        directory / "all_seqs.json", directory / "id_mapping.json", OUTPUT / "Beauty.sem_ids",
    )}


def load_data():
    processed = processed_dir()
    items = read(CACHE / "items.json")
    raw = read(CACHE / "Beauty.inter.json")
    sequences = [np.asarray(raw[str(i)], dtype=np.int32) for i in range(len(raw))]
    records = read(processed / "all_seqs.json")
    mapping = read(processed / "id_mapping.json")
    users = list(records)
    if mapping["id2item"][1:] != items or users != mapping["id2user"][1:]:
        raise ValueError("GrIS catalog or user order differs from the DeSE cache")
    days = []
    for seq, user in zip(sequences, users, strict=True):
        record = records[user]
        times = np.asarray(record["time"], dtype=np.int64)
        if record["item"] != [items[i] for i in seq] or len(times) != len(seq) or np.any(np.diff(times) < 0):
            raise ValueError("Inconsistent user history or timestamps")
        days.append((times // 86400).astype(np.int32))
    return items, users, sequences, days


def features():
    return np.load(CACHE / "Beauty.emb-sentence-t5-base-td.npy", allow_pickle=False)
