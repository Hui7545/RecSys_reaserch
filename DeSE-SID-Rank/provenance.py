"""Record and verify the inputs used to build Beauty candidate caches."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from beauty_data import BASE, ROOT, digest, read, source_hashes


VERSION = 1
FEATURE_CODE = (
    ROOT / "beauty_data.py", ROOT / "prepare.py", ROOT / "ranking.py", ROOT / "prior.py",
    ROOT / "main.py", ROOT / "hard_tree.py", ROOT / "provenance.py", BASE / "hierarchy.py",
)


def feature_provenance():
    return {"version": VERSION, "inputs": source_hashes(),
            "feature_code": {path.name: digest(path) for path in FEATURE_CODE}}


def metadata_path(path):
    return path.with_suffix(".meta.json")


def write_json(path, data):
    with TemporaryDirectory(dir=path.parent) as directory:
        temporary = Path(directory) / path.name
        temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
        temporary.replace(path)


def write_cache(path, arrays, metadata, *, compressed=False):
    """Publish a complete array archive and record its checksum in a sidecar."""
    with TemporaryDirectory(dir=path.parent) as directory:
        temporary = Path(directory) / path.name
        save = np.savez_compressed if compressed else np.savez
        save(temporary, **arrays)
        record = {**metadata, "sha256": digest(temporary)}
        sidecar = metadata_path(temporary)
        sidecar.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
        temporary.replace(path)
        sidecar.replace(metadata_path(path))


def verify_cache(path, expected):
    sidecar = metadata_path(path)
    if not sidecar.is_file():
        raise ValueError(f"Missing cache metadata for {path}. Regenerate this cache.")
    metadata = read(sidecar)
    for key, value in expected.items():
        if metadata.get(key) != value:
            raise ValueError(f"Cache metadata mismatch for {path} ({key}). Regenerate this cache.")
    checksum = digest(path)
    if metadata.get("sha256") != checksum:
        raise ValueError(f"Cache checksum mismatch for {path}. Regenerate this cache.")
    return metadata
