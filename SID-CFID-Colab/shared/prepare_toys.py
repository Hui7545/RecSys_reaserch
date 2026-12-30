"""Prepare the Amazon Toys and Games 5-core calendar split and frozen review vectors."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import date, timedelta
import gzip
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np

from .data import MAX_HISTORY, ROOT, SEED, Cohort, Examples, digest, read_json, run_lock, save


DATASET = "Toys_and_Games"
REVIEW_URL = ("https://snap.stanford.edu/data/amazon/productGraph/categoryFiles/"
              "reviews_Toys_and_Games_5.json.gz")
PROTOCOL = "strict_global_calendar"
RATIO = (8, 1, 1)
SECONDS_PER_DAY = 86400
EPOCH = date(1970, 1, 1)


def read_reviews(path):
    histories = defaultdict(list)
    day_counts = Counter()
    first_reviews = {}
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            try:
                row = json.loads(line)
                user, item, timestamp = row["reviewerID"], row["asin"], row["unixReviewTime"]
                if (not all(isinstance(value, str) and value.strip() for value in (user, item))
                        or type(timestamp) is not int or timestamp <= 0):
                    raise ValueError("Invalid user, ASIN, or timestamp")
            except (ValueError, TypeError, KeyError) as error:
                raise ValueError(f"Invalid Amazon review on line {number} of {path}") from error
            day = timestamp // SECONDS_PER_DAY
            histories[user].append((day, item))
            day_counts[day] += 1
            if item not in first_reviews or timestamp < first_reviews[item][0]:
                text = " ".join(part.strip() for part in (row.get("summary"), row.get("reviewText"))
                                if isinstance(part, str) and part.strip())
                if text:
                    first_reviews[item] = (timestamp, text)
    return histories, day_counts, first_reviews


def iso_day(day):
    return (EPOCH + timedelta(days=int(day))).isoformat()


def interaction_boundaries(day_counts):
    active_days = sorted(day_counts)
    if len(active_days) < 3:
        raise ValueError("Expected at least three active UTC days")
    cumulative = np.cumsum([day_counts[day] for day in active_days])
    scaled = cumulative[:-1] * sum(RATIO)
    train_index, test_index = (1 + np.abs(scaled - cumulative[-1] * share).argmin()
                               for share in (RATIO[0], sum(RATIO[:2])))
    if train_index >= test_index:
        raise ValueError("The date boundaries do not give three nonempty windows")
    return active_days[train_index], active_days[test_index]


def history_arrays(rows):
    history = np.zeros((len(rows), MAX_HISTORY), dtype=np.int64)
    lengths = np.asarray([len(row) for row in rows], dtype=np.int64)
    if not len(rows) or (lengths < 1).any() or (lengths > MAX_HISTORY).any():
        raise ValueError("Expected nonempty, bounded basket histories")
    for destination, row in zip(history, rows, strict=True):
        destination[:len(row)] = row
    return history, lengths


def flatten(rows):
    return np.concatenate(rows), np.r_[0, np.cumsum([len(row) for row in rows])]


@dataclass
class EvaluationBaskets:
    coverage: dict = field(default_factory=lambda: dict(
        users_with_targets=0, targets_all=0, users_with_training_history=0,
        targets_with_training_history=0, targets_out_of_catalog_with_history=0,
        targets_already_seen=0))
    users: list = field(default_factory=list)
    days: list = field(default_factory=list)
    histories: list = field(default_factory=list)
    seen: list = field(default_factory=list)
    targets: list = field(default_factory=list)
    last: list = field(default_factory=list)
    all_targets: list = field(default_factory=list)

    def add(self, user, day, first, item_ids, history, past_items, last):
        self.coverage["users_with_targets"] += 1
        self.coverage["targets_all"] += len(first)
        if not len(history):
            return
        self.coverage["users_with_training_history"] += 1
        self.coverage["targets_with_training_history"] += len(first)
        warm = np.asarray([item_ids[item] for item in first if item in item_ids], dtype=np.int64)
        self.coverage["targets_out_of_catalog_with_history"] += len(first) - len(warm)
        seen = np.unique(past_items)
        eligible = warm[~np.isin(warm, seen)]
        self.coverage["targets_already_seen"] += len(warm) - len(eligible)
        if eligible.size:
            self.users.append(user)
            self.days.append(day)
            self.histories.append(history)
            self.seen.append(seen)
            self.targets.append(eligible)
            self.last.append(last)
            self.all_targets.append(len(first))

    def finish(self, edges, catalog_items):
        if not self.users:
            raise ValueError("Expected eligible users in both evaluation windows")
        targets, target_ptr = flatten(self.targets)
        seen, seen_ptr = flatten(self.seen)
        owner = np.repeat(np.arange(len(self.users)), np.diff(target_ptr))
        sizes = np.asarray([len(basket) for basket in self.last])
        pair_owner = np.repeat(np.arange(len(targets)), sizes[owner])
        source = np.concatenate([self.last[index] for index in owner])
        destination = targets[pair_owner]
        forward = np.isin(source * catalog_items + destination, edges)
        reverse = np.isin(destination * catalog_items + source, edges)
        target_relation = np.full(len(targets), 2, dtype=np.int8)
        user_relation = np.full(len(self.users), 2, dtype=np.int8)
        np.minimum.at(target_relation, pair_owner, np.where(forward, 0, np.where(reverse, 1, 2)))
        np.minimum.at(user_relation, owner, target_relation)
        self.coverage.update(
            users_eligible=len(self.users), targets_eligible=len(targets),
            users_eligible_single_target=int((np.diff(target_ptr) == 1).sum()),
            first_day_range_utc=[iso_day(min(self.days)), iso_day(max(self.days))],
            forward_seen_targets=int((target_relation == 0).sum()),
            reverse_only_targets=int((target_relation == 1).sum()),
            unseen_both_targets=int((target_relation == 2).sum()),
        )
        return Cohort(*history_arrays(self.histories), np.asarray(self.users), np.asarray(self.days),
                      seen, seen_ptr, targets, owner, np.asarray(self.all_targets), target_relation,
                      user_relation, np.stack((source, destination)), pair_owner)


def calendar_split(histories, day_counts):
    train_end, test_start = interaction_boundaries(day_counts)
    items = sorted({item for events in histories.values() for day, item in events if day < train_end})
    item_ids = {item: index for index, item in enumerate(items)}
    baskets = [np.empty(0, dtype=np.int64)]
    train_histories, train_targets, train_users = [], [], []
    transitions = []
    validation, test = EvaluationBaskets(), EvaluationBaskets()
    n_training_users = 0
    for events in histories.values():
        events.sort()
        days = np.asarray([day for day, _ in events])
        past, future = days.searchsorted([train_end, test_start])
        past_items = np.asarray([item_ids[item] for _, item in events[:past]], dtype=np.int64)
        start = len(baskets)
        last = baskets[0]
        if past:
            n_training_users += 1
            starts = np.flatnonzero(np.diff(days[:past])) + 1
            daily = [np.unique(row) for row in np.split(past_items, starts)]
            for step, (previous, following) in enumerate(zip(daily[:-1], daily[1:], strict=True), 1):
                history = np.arange(start + max(0, step - MAX_HISTORY), start + step)
                train_histories.extend([history] * len(following))
                train_targets.extend(following)
                train_users.extend([n_training_users] * len(following))
                valid = previous[:, None] != following
                transitions.append((previous[:, None] * len(items) + following)[valid])
            baskets.extend(daily)
            last = daily[-1]

        history = np.arange(max(start, len(baskets) - MAX_HISTORY), len(baskets))
        for cohort, begin, end in ((validation, past, future), (test, future, len(days))):
            if begin < end:
                day = days[begin]
                first = sorted({item for _, item in events[begin:days.searchsorted(day, side="right")]})
                cohort.add(n_training_users, day, first, item_ids, history, past_items, last)

    train = Examples(*history_arrays(train_histories), np.asarray(train_targets))
    events = np.concatenate(transitions)
    edges = np.unique(events)
    cohorts = {name: query.finish(edges, len(items)) for name, query in
               (("validation", validation), ("test", test))}
    basket_items, basket_ptr = flatten(baskets)
    arrays = dict(baskets=basket_items, basket_ptr=basket_ptr, train_users=np.asarray(train_users))
    for name, records in {"train": train, **cohorts}.items():
        arrays.update({f"{name}_{key}": arr for key, arr in vars(records).items()})
    coverage = dict(
        train_end_exclusive_utc=iso_day(train_end), test_start_inclusive_utc=iso_day(test_start),
        catalog_train_known=len(items), users_train_known=n_training_users,
        train_interactions=sum(count for day, count in day_counts.items() if day < train_end),
        train_baskets=len(baskets) - 1, train_next_day_target_examples=len(train_targets),
        train_directed_events=len(events), train_distinct_directed_edges=len(edges),
        validation=validation.coverage, test=test.coverage,
        history="Both cohorts use only the user's training-window history",
        item_features="Frozen Sentence-T5 vectors from training-period reviews",
        target_interaction_ratio=list(RATIO),
        validation_interactions=sum(count for day, count in day_counts.items() if train_end <= day < test_start),
        test_interactions=sum(count for day, count in day_counts.items() if day >= test_start),
    )
    return items, arrays, coverage, train_end


def array_digest(arrays):
    with BytesIO() as buffer:
        np.savez_compressed(buffer, **arrays)
        return sha256(buffer.getbuffer()).hexdigest()


def prepare(args):
    histories, day_counts, reviews = read_reviews(args.reviews)
    items, arrays, coverage, train_end = calendar_split(histories, day_counts)
    if any(item not in reviews or reviews[item][0] // SECONDS_PER_DAY >= train_end for item in items):
        raise ValueError("Every training item needs a nonempty review before the training cutoff")
    timestamps, texts = zip(*(reviews[item] for item in items), strict=True)
    archive = args.out
    inputs = archive / "inputs"
    items_path, design_path = inputs / "items.json", archive / "design.json"
    split_path, index_path = archive / "split.npz", archive / "split.json"
    manifest_path = inputs / "manifest.json"
    features_path = inputs / "sentence-t5-base-calendar.npy"
    sources = {args.reviews.name: digest(args.reviews)}
    design = dict(dataset=DATASET, protocol=PROTOCOL, coverage=coverage, review_source_url=REVIEW_URL,
                  data_sha256=sources, split_source_sha256=digest(Path(__file__)))
    if design_path.exists() and read_json(design_path) != design:
        raise ValueError(f"Existing split has different inputs or settings: {archive}")
    if manifest_path.exists():
        previous = read_json(manifest_path)
        if previous["encoder_snapshot"] != args.encoder.name:
            raise ValueError(f"Existing archive uses a different encoder snapshot: {archive}")
        if "embeddings_sha256" in previous and features_path.is_file():
            if digest(features_path) != previous["embeddings_sha256"]:
                raise ValueError(f"Frozen vectors failed their integrity check: {features_path}")
            print(f"Reusing prepared Toys archive at {archive}", flush=True)
            return
    save(design_path, design)
    save(items_path, items)
    save(split_path, arrays)
    metadata = dict(seed=SEED, dataset=DATASET, **coverage, source_sha256=sources,
                    codebooks_use_only_training_window=True, codebook_design_sha256=digest(design_path))
    for window in ("validation", "test"):
        metadata[f"{window}_design_sha256"] = array_digest(
            {key: arr for key, arr in arrays.items() if key.startswith(window + "_")})
    manifest = dict(
        dataset=DATASET, protocol=PROTOCOL, cutoff_utc=iso_day(train_end),
        codebook_design_sha256=digest(design_path), catalog_items=len(items),
        users_with_pre_cutoff_events=coverage["users_train_known"], pre_cutoff_events=coverage["train_interactions"],
        future_events_in_interactions=0, items_sha256=digest(items_path),
        embedding_source="Frozen Sentence-T5-base on earliest nonempty training review (summary and body) per ASIN",
        encoder_snapshot=args.encoder.name,
        review_date_range_utc=[iso_day(ts // SECONDS_PER_DAY) for ts in (min(timestamps), max(timestamps))],
        source_reviews_sha256=sources[args.reviews.name], review_source_url=REVIEW_URL,
        review_dates_sha256=array_digest(dict(review_unix_timestamp=np.asarray(timestamps))),
    )
    save(manifest_path, manifest)
    save(index_path, dict(format_version=1, metadata=metadata, arrays_sha256=digest(split_path)))
    print(f"Saved Toys split at {archive} with {len(items)} items and "
          f"{coverage['train_next_day_target_examples']} training examples.", flush=True)

    from sentence_transformers import SentenceTransformer

    print(f"Encoding training-period reviews on {args.device}.", flush=True)
    model = SentenceTransformer(str(args.encoder.resolve()), device=args.device, local_files_only=True)
    vectors = model.encode(list(texts), batch_size=args.batch_size, convert_to_numpy=True, show_progress_bar=True)
    if vectors.shape != (len(items), 768) or not np.isfinite(vectors).all():
        raise ValueError("Expected one finite 768-dimensional Sentence-T5 vector per training item")
    temporary = features_path.with_suffix(".part")
    with temporary.open("wb") as stream:
        np.save(stream, vectors.astype(np.float32), allow_pickle=False)
    temporary.replace(features_path)
    manifest.update(embedding_shape=list(vectors.shape), encoder_max_sequence_length=model.max_seq_length,
                    embeddings_sha256=digest(features_path))
    save(manifest_path, manifest)
    print(f"Saved frozen Toys text vectors at {features_path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reviews", type=Path, required=True, help="Amazon 2014 Toys and Games 5-core review archive")
    parser.add_argument("--encoder", type=Path, required=True, help="Local Sentence-T5-base snapshot")
    parser.add_argument("--out", type=Path, default=ROOT / "data" / DATASET)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    if not args.reviews.is_file() or not args.encoder.is_dir() or args.batch_size < 1:
        parser.error("Provide a review archive, a local encoder snapshot, and a positive batch size")
    with run_lock(args.out):
        prepare(args)


if __name__ == "__main__":
    main()
