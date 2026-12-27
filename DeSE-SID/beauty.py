"""Prepare Beauty in the same item order as the GrIS RecDMoN pipeline."""

import ast
import fcntl
import gzip
import html
import json
import re
import shutil
from collections import Counter, defaultdict
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

import numpy as np

MODEL_NAME = "sentence-transformers/sentence-t5-base"
EMBEDDING_SIZE = 768
TRAIN_HOLDOUT = 2
INTERACTIONS_FILE = "Beauty.inter.json"
EMBEDDINGS_FILE = "Beauty.emb-sentence-t5-base-td.npy"
DATA_STATE = "beauty_data.json"
EMBEDDING_STATE = "beauty_encoder.json"
REVIEWS_FILE = "reviews_Beauty_5.json.gz"
METADATA_FILE = "meta_Beauty.json.gz"
SNAP_FILES_URL = "https://snap.stanford.edu/data/amazon/productGraph/categoryFiles"
METADATA_FIELDS = ("title", "price", "brand", "feature", "categories", "description")


@contextmanager
def _atomic_output(path: Path):
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as handle:
        temporary_path = Path(handle.name)
    try:
        yield temporary_path
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)


def _read_json(path: Path):
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def _write_json(path: Path, data) -> None:
    with _atomic_output(path) as temporary:
        with temporary.open("w", encoding="utf-8") as handle:
            json.dump(data, handle, ensure_ascii=False)


def _file_state(path: Path) -> list[int]:
    info = path.stat()
    return [info.st_size, info.st_mtime_ns]


def _current_state(state_path: Path, directory: Path) -> dict | None:
    try:
        state = _read_json(state_path)
        files = state["files"]
        if isinstance(files, dict) and files and all(
            _file_state(directory / name) == recorded for name, recorded in files.items()
        ):
            return state
    except (FileNotFoundError, ValueError, KeyError, TypeError):
        pass
    return None


def _save_embeddings(path: Path, embeddings: np.ndarray, item_count: int) -> None:
    if embeddings.shape != (item_count, EMBEDDING_SIZE) or not np.isfinite(embeddings).all():
        raise ValueError(f"Expected {item_count} finite {EMBEDDING_SIZE}-dimensional T5 vectors")
    with _atomic_output(path) as temporary:
        with temporary.open("wb") as handle:
            np.save(handle, np.asarray(embeddings, dtype=np.float32), allow_pickle=False)


def _record_embeddings(
    cache_dir: Path, embeddings: np.ndarray, item_count: int, source, data_state: dict
) -> Path:
    path = cache_dir / EMBEDDINGS_FILE
    state_path = cache_dir / EMBEDDING_STATE
    state_path.unlink(missing_ok=True)
    _save_embeddings(path, embeddings, item_count)
    _write_json(state_path, {
        "encoder": source,
        "data": data_state,
        "files": {path.name: _file_state(path)},
    })
    return path


def _encoder_source(model_path: str | None):
    if model_path is None:
        return MODEL_NAME
    local = Path(model_path).expanduser()
    if local.is_dir():
        files = sorted(path for path in local.rglob("*") if path.is_file())
        return {
            "directory": str(local.resolve()),
            "files": {str(path.relative_to(local)): _file_state(path) for path in files},
        }
    return model_path


def _download(path: Path) -> None:
    url = f"{SNAP_FILES_URL}/{path.name}"
    print(f"Downloading {url}", flush=True)
    with _atomic_output(path) as temporary:
        with urlopen(url, timeout=90) as response, temporary.open("wb") as target:
            shutil.copyfileobj(response, target, length=1024 * 1024)
        with temporary.open("rb") as handle:
            if handle.read(2) != b"\x1f\x8b":
                raise ValueError(f"Expected a gzip file from {url}")


def _records(path: Path, *, metadata: bool = False) -> Iterator[dict]:
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            try:
                if metadata:
                    # SNAP metadata is a Python dictionary per line. Match the
                    # boolean spelling normalization of GrIS before processing text.
                    record = ast.literal_eval(line.replace("true", "True").replace("false", "False").strip())
                else:
                    record = json.loads(line)
            except (ValueError, SyntaxError):
                try:
                    record = json.loads(line) if metadata else ast.literal_eval(line.strip())
                except (ValueError, SyntaxError) as error:
                    raise ValueError(f"Invalid record in {path}:{number}") from error
            if not isinstance(record, dict):
                raise ValueError(f"Expected an object in {path}:{number}")
            yield record


def _clean_text(value: str | list[str]) -> str:
    text = ", ".join(map(str, value)) if isinstance(value, list) else str(value)
    text = html.unescape(text).strip()
    text = re.sub(r"u['\"]", "", text)
    text = re.sub(r"^['\"]|['\"]$", "", text)
    text = re.sub(r"<[^>]+>", "", text)
    text = re.sub(r"[\n\t]", " ", text)
    text = re.sub(r" +", " ", text)
    return re.sub(r"[^\x00-\x7f]", " ", text)


def _sentence_field(value) -> str:
    if isinstance(value, float):
        return f"{value}. "
    if isinstance(value, list):
        if value and isinstance(value[0], list):
            # GrIS strips the last character of each category component.
            categories = (_clean_text(category)[:-1] for path in value for category in path)
            return ", ".join(categories) + ". "
        return "".join(_clean_text(part) for part in value) + " "
    return _clean_text(value) + " "


def _ordered_texts(sentences: dict, items: list[str], source: Path) -> list[str]:
    missing = set(items).difference(sentences)
    if missing:
        raise ValueError(f"Missing metadata for {len(missing)} Beauty items in {source}")
    return [sentences[asin] for asin in items]


def _read_raw(
    raw_dir: Path, *, require_features: bool
) -> tuple[list[str], dict[str, list[int]], list[str] | None]:
    # The SNAP input is already 5-core. GrIS preserves all its reviews.
    user_reviews = defaultdict(list)
    for review in _records(raw_dir / REVIEWS_FILE):
        user_reviews[review["reviewerID"]].append((int(review["unixReviewTime"]), review["asin"]))

    item_ids = {}
    sequences = {}
    for user_id, reviews in enumerate(user_reviews.values()):
        reviews.sort(key=lambda review: review[0])
        sequence = [item_ids.setdefault(asin, len(item_ids)) for _, asin in reviews]
        sequences[str(user_id)] = sequence
    items = list(item_ids)

    metadata_path = raw_dir / METADATA_FILE
    if not require_features and not metadata_path.is_file():
        return items, sequences, None

    sentences = {}
    for meta in _records(metadata_path, metadata=True):
        asin = meta["asin"]
        if asin in item_ids:
            sentences[asin] = "".join(_sentence_field(meta[field]) for field in METADATA_FIELDS if field in meta)
    return items, sequences, _ordered_texts(sentences, items, metadata_path)


def _gr_sequences(processed: Path, mapping: dict) -> tuple[list[str], dict[str, list[int]]]:
    interactions = _read_json(processed / "all_seqs.json")
    item_ids = mapping["item2id"]
    user_ids = mapping["user2id"]
    sequences = {
        str(user_ids[user] - 1): [item_ids[asin] - 1 for asin in record["item"]]
        for user, record in interactions.items()
    }
    return mapping["id2item"][1:], sequences


def _read_gris(
    gris_cache: Path, *, reuse_embeddings: bool, require_features: bool
) -> tuple[list[str], dict[str, list[int]], list[str] | None, np.ndarray | None]:
    if (gris_cache / INTERACTIONS_FILE).is_file():
        gensid = gris_cache
        processed = gris_cache.parent.parent / "AmazonReviews2014/Beauty/processed"
    elif (gris_cache / "id_mapping.json").is_file():
        processed = gris_cache
        gensid = processed.parent.parent.parent / "gensid/Beauty"
    else:
        gensid = gris_cache / "gensid/Beauty"
        processed = gris_cache / "AmazonReviews2014/Beauty/processed"

    mapping_path = processed / "id_mapping.json"
    mapping = _read_json(mapping_path) if mapping_path.is_file() else None
    gensid_mapping = gensid / "item_raw2id.mapping.json"
    gensid_item_ids = _read_json(gensid_mapping) if gensid_mapping.is_file() else None
    if (gensid / INTERACTIONS_FILE).is_file() and gensid_item_ids is not None:
        if sorted(gensid_item_ids.values()) != list(range(len(gensid_item_ids))):
            raise ValueError(f"Beauty item IDs in {gensid} must be contiguous and start at zero")
        items = sorted(gensid_item_ids, key=gensid_item_ids.__getitem__)
        sequences = _read_json(gensid / INTERACTIONS_FILE)
    elif mapping is not None and (processed / "all_seqs.json").is_file():
        items, sequences = _gr_sequences(processed, mapping)
    else:
        raise FileNotFoundError(f"No GrIS Beauty sequence and item mapping files found in {gris_cache}")

    if mapping is not None and mapping["id2item"][1:] != items:
        raise ValueError(f"The GrIS Beauty item order differs between {processed} and {gensid}")

    texts_path = processed / "metadata.sentence.json"
    texts = None
    if mapping is not None and texts_path.is_file():
        texts = _ordered_texts(_read_json(texts_path), items, texts_path)

    embeddings = None
    npy_path = gensid / EMBEDDINGS_FILE
    sent_emb_path = processed / "sentence-t5-base.sent_emb"
    if reuse_embeddings and npy_path.is_file() and gensid_item_ids is not None:
        if gensid_item_ids != {asin: i for i, asin in enumerate(items)}:
            raise ValueError(f"The GrIS Beauty vectors in {gensid} use a different item order")
        embeddings = np.load(npy_path, allow_pickle=False)
    elif reuse_embeddings and mapping is not None and sent_emb_path.is_file():
        embeddings = np.fromfile(sent_emb_path, dtype=np.float32).reshape(-1, EMBEDDING_SIZE)
    if require_features and texts is None and embeddings is None:
        raise FileNotFoundError(f"No GrIS Beauty metadata or Sentence-T5-base vectors found in {gris_cache}")
    return items, sequences, texts, embeddings


def _prepare_beauty(
    cache_dir: Path,
    *,
    raw_dir: Path | None = None,
    gris_cache: Path | None = None,
    reuse_embeddings: bool = True,
    require_features: bool = True,
) -> None:
    """Save complete interactions and matching item order. Train on sequences[:-2]."""
    if raw_dir is not None and gris_cache is not None:
        raise ValueError("Choose either raw Beauty files or a GrIS cache")
    interactions_path = cache_dir / INTERACTIONS_FILE
    items_path = cache_dir / "items.json"
    texts_path = cache_dir / "texts.json"
    state_path = cache_dir / DATA_STATE
    previous = _current_state(state_path, cache_dir)

    if raw_dir is None and gris_cache is None:
        if previous is not None:
            if not require_features or texts_path.name in previous["files"]:
                return
            encoded = _current_state(cache_dir / EMBEDDING_STATE, cache_dir)
            if reuse_embeddings and encoded is not None and encoded["data"] == previous:
                return
        cached_inputs = (
            items_path.is_file()
            and interactions_path.is_file()
            and (not require_features or texts_path.is_file())
        )
        if cached_inputs:
            items = _read_json(items_path)
            sequences = _read_json(interactions_path)
            texts = _read_json(texts_path) if texts_path.is_file() else None
            embeddings = None
            embedding_path = cache_dir / EMBEDDINGS_FILE
            if reuse_embeddings and embedding_path.is_file():
                embeddings = np.load(embedding_path, allow_pickle=False)
        else:
            raw_dir = cache_dir / "raw"
            raw_dir.mkdir(exist_ok=True)
            filenames = (REVIEWS_FILE, METADATA_FILE) if require_features else (REVIEWS_FILE,)
            for name in filenames:
                file = raw_dir / name
                if not file.is_file():
                    _download(file)

    if raw_dir is not None or gris_cache is not None:
        if gris_cache is not None:
            items, sequences, texts, embeddings = _read_gris(
                gris_cache, reuse_embeddings=reuse_embeddings, require_features=require_features,
            )
        else:
            items, sequences, texts = _read_raw(raw_dir, require_features=require_features)
            embeddings = None

    if not items or not sequences:
        raise ValueError("Beauty input has no items or interaction sequences")
    if len(set(items)) != len(items):
        raise ValueError("Beauty item mapping contains duplicate ASINs")
    if any(len(sequence) < 5 for sequence in sequences.values()):
        raise ValueError("Beauty input must come from the SNAP 5-core review corpus")
    item_counts = Counter(item for sequence in sequences.values() for item in sequence)
    if item_counts.keys() != set(range(len(items))) or min(item_counts.values()) < 5:
        raise ValueError("Beauty item mapping is inconsistent with the 5-core interaction sequences")

    inputs = {items_path: items, interactions_path: sequences}
    if texts is not None:
        inputs[texts_path] = texts
    unchanged = (
        previous is not None
        and previous["files"].keys() == {path.name for path in inputs}
        and all(_read_json(path) == data for path, data in inputs.items())
    )
    if not unchanged:
        state_path.unlink(missing_ok=True)
        (cache_dir / EMBEDDING_STATE).unlink(missing_ok=True)
        if texts is None:
            texts_path.unlink(missing_ok=True)
        for path, data in inputs.items():
            _write_json(path, data)
    data_state = {"files": {path.name: _file_state(path) for path in inputs}}
    if embeddings is not None:
        _record_embeddings(cache_dir, embeddings, len(items), MODEL_NAME, data_state)
    _write_json(state_path, data_state)


def _encode_beauty(cache_dir: Path, *, model_path: str | None, device: str, batch_size: int) -> Path:
    """Encode GrIS metadata with Sentence-T5-base or reuse its prepared vectors."""
    output = cache_dir / EMBEDDINGS_FILE
    data_state = _current_state(cache_dir / DATA_STATE, cache_dir)
    if data_state is None:
        raise ValueError("Beauty cache is incomplete or changed. Run data preparation again.")
    items = _read_json(cache_dir / "items.json")
    encoder = _encoder_source(model_path)
    cached = _current_state(cache_dir / EMBEDDING_STATE, cache_dir)
    if cached is not None and cached["encoder"] == encoder and cached["data"] == data_state:
        embeddings = np.load(output, mmap_mode="r", allow_pickle=False)
        if embeddings.shape != (len(items), EMBEDDING_SIZE) or not np.isfinite(embeddings).all():
            raise ValueError(f"Invalid cached T5 embeddings in {output}")
        return output

    if "texts.json" not in data_state["files"]:
        raise FileNotFoundError("Beauty metadata is required to encode with the requested Sentence-T5 model")
    texts = _read_json(cache_dir / "texts.json")
    if len(texts) != len(items):
        raise ValueError("Beauty metadata count does not match the item mapping")
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(str(Path(model_path).expanduser()) if model_path else MODEL_NAME, device=device)
    embeddings = model.encode(
        texts,
        convert_to_numpy=True,
        batch_size=batch_size,
        show_progress_bar=True,
        device=device,
    )
    if _current_state(cache_dir / DATA_STATE, cache_dir) != data_state or _encoder_source(model_path) != encoder:
        raise ValueError("Beauty input or encoder files changed during encoding. Run encoding again.")
    return _record_embeddings(cache_dir, embeddings, len(items), encoder, data_state)


def _load_vectors(path: Path, item_count: int) -> np.ndarray:
    with path.open("rb") as file:
        embeddings = np.load(file, allow_pickle=False)
    if not isinstance(embeddings, np.ndarray):
        raise ValueError(f"Expected a NumPy .npy array in {path}")
    if (embeddings.ndim != 2 or embeddings.shape[0] != item_count or embeddings.shape[1] == 0
            or not np.issubdtype(embeddings.dtype, np.floating) or not np.isfinite(embeddings).all()):
        raise ValueError(
            f"Expected finite floating-point vectors of shape ({item_count}, dim) with dim > 0 in "
            f"{path}, got shape {embeddings.shape} and dtype {embeddings.dtype}"
        )
    return embeddings


def load_text_catalog(cache_dir: Path, embedding_path: Path) -> tuple[list[str], np.ndarray]:
    """Read only the catalog and frozen text features, independent of review sequences."""
    items = _read_json(cache_dir / "items.json")
    if not items or len(set(items)) != len(items):
        raise ValueError("Expected a nonempty catalog of distinct Beauty ASINs")
    mapping = embedding_path.with_name("item_raw2id.mapping.json")
    if mapping.is_file() and _read_json(mapping) != {asin: i for i, asin in enumerate(items)}:
        raise ValueError(f"Item order in {mapping} differs from the Beauty catalog")
    return items, _load_vectors(embedding_path, len(items))


def load_beauty(
    cache_dir: Path,
    *,
    device: str,
    batch_size: int = 48,
    raw_dir: Path | None = None,
    gris_cache: Path | None = None,
    model_path: str | None = None,
    embedding_path: Path | None = None,
) -> tuple[list[str], dict[str, list[int]], np.ndarray]:
    """Load a consistent catalog, interaction order and item feature matrix."""
    if embedding_path is not None and model_path is not None:
        raise ValueError("Choose either precomputed vectors or a model path")
    cache_dir.mkdir(parents=True, exist_ok=True)
    with (cache_dir / ".beauty.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        _prepare_beauty(
            cache_dir, raw_dir=raw_dir, gris_cache=gris_cache,
            reuse_embeddings=embedding_path is None and model_path is None,
            require_features=embedding_path is None,
        )
        items = _read_json(cache_dir / "items.json")
        if embedding_path is None:
            path = _encode_beauty(cache_dir, model_path=model_path, device=device, batch_size=batch_size)
            embeddings = np.load(path, allow_pickle=False)
        else:
            embeddings = _load_vectors(embedding_path, len(items))
        sequences = _read_json(cache_dir / INTERACTIONS_FILE)
        return items, sequences, embeddings
