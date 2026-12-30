"""Load the frozen global-time split with the original numeric user mapping."""

from contextlib import contextmanager
from dataclasses import dataclass, fields
import fcntl
from hashlib import sha256
import json
from pathlib import Path
from tempfile import NamedTemporaryFile, gettempdir

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "data"
DATASET_ARCHIVES = {"Beauty": ARCHIVE, "Toys_and_Games": ARCHIVE / "Toys_and_Games"}
DATASETS = tuple(DATASET_ARCHIVES)
SEED = 42
MAX_HISTORY = 20
BATCH_SIZE = 512
LENGTH_BINS = (4, 8, 12, 16, 20)


@dataclass
class Examples:
    history: np.ndarray
    length: np.ndarray
    target: np.ndarray


@dataclass
class Cohort:
    history: np.ndarray
    length: np.ndarray
    users: np.ndarray
    days: np.ndarray
    seen: np.ndarray
    seen_ptr: np.ndarray
    targets: np.ndarray
    owner: np.ndarray
    all_target_count: np.ndarray
    target_relation: np.ndarray
    user_relation: np.ndarray
    pair: np.ndarray
    pair_owner: np.ndarray

    def first(self, count):
        """Keep a small contiguous set of users and their complete targets."""
        end = int(np.searchsorted(self.owner, count))
        pair_end = int(np.searchsorted(self.pair_owner, end))
        return Cohort(self.history[:count], self.length[:count], self.users[:count], self.days[:count],
                      self.seen[:self.seen_ptr[count]], self.seen_ptr[:count + 1], self.targets[:end],
                      self.owner[:end], self.all_target_count[:count], self.target_relation[:end],
                      self.user_relation[:count], self.pair[:, :pair_end], self.pair_owner[:pair_end])


@dataclass
class Split:
    items: list[str]
    baskets: np.ndarray
    basket_ptr: np.ndarray
    train: Examples
    test: Cohort
    coverage: dict


@dataclass
class TigerData:
    split: Split
    train_rows: np.ndarray
    train_users: np.ndarray
    validation: Cohort
    metadata: dict


def archive_for(dataset):
    return DATASET_ARCHIVES[dataset]


def dataset_name(metadata):
    dataset = metadata.get("dataset", "Beauty")
    if dataset not in DATASETS:
        raise ValueError(f"Unknown packaged dataset: {dataset}")
    return dataset


def digest(path):
    with path.open("rb") as stream:
        value = sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, values):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        if path.suffix == ".npz":
            np.savez_compressed(stream, **values)
        else:
            stream.write((json.dumps(values, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode())
    temporary.replace(path)


@contextmanager
def run_lock(output):
    # Google Drive hosts the outputs. Keep the process lock on the Colab VM's local filesystem.
    name = sha256(str(output.resolve()).encode()).hexdigest()
    lock_path = Path(gettempdir()) / f"sid-cfid-{name}.lock"
    with lock_path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def load_tiger_data(archive=ARCHIVE):
    index = read_json(archive / "split.json")
    design_path = archive / "design.json"
    inputs = read_json(archive / "inputs/manifest.json")
    metadata = index["metadata"]
    dataset = dataset_name(metadata)
    design_hash = digest(design_path)
    path = archive / "split.npz"
    items_path = archive / "inputs/items.json"
    if (index["format_version"] != 1 or digest(path) != index["arrays_sha256"]
            or digest(items_path) != inputs["items_sha256"]
            or design_hash != inputs["codebook_design_sha256"]
            or design_hash != metadata["codebook_design_sha256"]):
        raise ValueError(f"{dataset} split or catalog differs from the packaged data")
    coverage = read_json(design_path)["coverage"]
    items = read_json(items_path)
    with np.load(path, allow_pickle=False) as arrays:
        train = Examples(**{f.name: arrays[f"train_{f.name}"] for f in fields(Examples)})
        validation, test = (Cohort(**{f.name: arrays[f"{window}_{f.name}"] for f in fields(Cohort)})
                            for window in ("validation", "test"))
        split = Split(items, arrays["baskets"], arrays["basket_ptr"], train, test, coverage)
        train_users = arrays["train_users"]
    if (len(items) != coverage["catalog_train_known"]
            or len(train_users) != len(train.target) or len(train_users) != coverage["train_next_day_target_examples"]
            or any(len(cohort.users) != coverage[name]["users_eligible"]
                   or len(cohort.targets) != coverage[name]["targets_eligible"]
                   for name, cohort in (("validation", validation), ("test", test)))):
        raise ValueError(f"Packaged dataset counts differ from the {dataset} design")
    metadata = dict(metadata, dataset=dataset, portable_split_sha256=index["arrays_sha256"])
    return TigerData(split, np.arange(len(train.target)), train_users, validation, metadata)


def batches(lengths, rng):
    """Use the original length buckets, optimizer batch size, and shuffling order."""
    groups = []
    lower = 0
    for bound in LENGTH_BINS:
        order = rng.permutation(np.flatnonzero((lengths > lower) & (lengths <= bound)))
        groups.extend((order[start:start + BATCH_SIZE], bound) for start in range(0, len(order), BATCH_SIZE))
        lower = bound
    return [groups[index] for index in rng.permutation(len(groups))]
