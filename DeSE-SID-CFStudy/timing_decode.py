"""Fuse the original Beauty TIGER with a CF prior truncated at each target day."""

import argparse
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from unittest.mock import patch

import numpy as np
import torch
from transformers.cache_utils import DynamicCache, EncoderDecoderCache

import decode_study as study
from audit import BOOTSTRAP_SAMPLES, BOOTSTRAP_SEED, metrics
from beauty_data import CACHE, REFERENCE, digest, load_data, processed_dir, read
from compare import Evaluation, codebook, paired, read_decoders, table
from prior import MAX_HISTORY, build_prior
from provenance import write_json
from ranking import profile
from timing import dated_transitions, interval, local_prior, percent


HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "outputs"
REPORT = OUTPUT / "timing_decode.json"
MARKDOWN = HERE / "timing.md"
SECTION = "<!-- timing-decode -->"
SPLITS = {"test": -1, "val": -2}
THREADS = 5
BATCH_SIZE = 32
REPLAY_USERS = 128


class CachedScorer:
    """Reuse cross-attention projections and apply the output head to the last token."""

    @torch.inference_mode()
    def __init__(self, model, encoded):
        self.projections = []
        self.repeated = {}
        for block in model.t5.decoder.block:
            attn = block.layer[1].EncDecAttention
            shape = (len(encoded), -1, attn.n_heads, attn.key_value_proj_dim)
            self.projections.append(tuple(layer(encoded).view(shape).transpose(1, 2) for layer in (attn.k, attn.v)))

    def __call__(self, model, encoded, mask, paths):
        batch, width, depth = paths.shape
        if width not in self.repeated:
            cross = DynamicCache()
            for index, (key, value) in enumerate(self.projections):
                cross.update(key.repeat_interleave(width, 0), value.repeat_interleave(width, 0), index)
            self.repeated[width] = cross
        cache = EncoderDecoderCache(DynamicCache(), self.repeated[width])
        ids = paths.new_zeros((batch * width, depth + 1))
        ids[:, 1:] = paths.reshape(batch * width, depth)
        output = model.t5.decoder(input_ids=ids, encoder_hidden_states=encoded.repeat_interleave(width, dim=0),
                                  encoder_attention_mask=mask.repeat_interleave(width, dim=0),
                                  past_key_values=cache, use_cache=True).last_hidden_state[:, -1]
        if model.t5.config.tie_word_embeddings:
            output = output * (model.t5.model_dim ** -0.5)
        return model.t5.lm_head(output).log_softmax(-1).reshape(batch, width, -1)


@dataclass
class Queries:
    users: list
    histories: list
    target: np.ndarray
    day: np.ndarray
    same_day: np.ndarray

    def seen(self):
        mask = np.full((len(self.users), MAX_HISTORY), -1, dtype=np.int32)
        for destination, history in zip(mask, self.histories, strict=True):
            destination[:len(history)] = history
        return mask


def queries(users, sequences, days, end):
    day = np.array([row[end] for row in days], dtype=np.int32)
    checks = np.array([row[end - 1] for row in days], dtype=np.int32)
    return Queries(users, [row[:end][-MAX_HISTORY:] for row in sequences],
                   np.array([row[end] for row in sequences], dtype=np.int32), day, day == checks)


def strict_mass(out, data, dated, records, record_days, n_items, params):
    """Fill one split's temporary matrix by date, retaining catalog and query order."""
    forward, reverse = dated
    order = np.argsort(data.day, kind="stable")
    dates, starts = np.unique(data.day[order], return_index=True)
    frequency = np.zeros(n_items, dtype=np.int64)
    previous = 0
    for cutoff, rows in zip(dates, np.split(order, starts[1:]), strict=True):
        stop = np.searchsorted(record_days, cutoff)
        np.add.at(frequency, records[previous:stop], 1)
        previous = stop
        history = [data.histories[row] for row in rows]
        sources = np.unique(np.concatenate(history))
        prior = local_prior(forward, reverse, sources, cutoff, frequency, params)
        out[rows] = prior.score(history)
    out.flush()


def restrict(mass, histories):
    mass[profile(histories, mass.shape[1]).nonzero()] = 0.0
    return mass


def run_trace(model, trie, log_count, encoded, mask, mass, target, guided):
    items, lm, score, alive = study.trace(model, trie, log_count, encoded, mask, mass, target, guided)
    preds = items.gather(1, score.topk(10, dim=1).indices)
    return preds.numpy(), alive.numpy(), items, lm, score


@torch.inference_mode()
def encode(model, ids, masks, rows):
    length = int(masks[rows].sum(dim=1).max())
    x, mask = ids[rows, :length], masks[rows, :length]
    encoded = model.t5.encoder(input_ids=x, attention_mask=mask).last_hidden_state
    return x, encoded, mask


def sample_order(data):
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    rows = np.sort(rng.choice(len(data.users), REPLAY_USERS, replace=False))
    return rows[np.argsort([len(data.histories[i]) for i in rows], kind="stable")]


def archive_delta(predictions, alive, legacy, legacy_alive, target):
    rows = metrics(predictions == target[:, None])
    other = metrics(legacy == target[:, None])
    return {"top10_list_mismatches": int(np.any(predictions != legacy, axis=1).sum()),
            "top10_positions_differing": int(np.count_nonzero(predictions != legacy)),
            "survival_row_mismatches": int(np.any(alive != legacy_alive, axis=1).sum()),
            "ndcg10_delta": float((rows["ndcg@10"] - other["ndcg@10"]).mean()),
            "recall10_delta": float(rows["recall@10"].mean() - other["recall@10"].mean())}


@torch.inference_mode()
def replay(model, trie, log_count, ids, masks, prior, data, path, use_cache):
    """Check the original CPU replay against the stored full-training paths."""
    rows = sample_order(data)
    comparisons = {name: [] for name in ("none", "flat")}
    largest_error = 0.0
    original = study.next_log_p
    start = monotonic()
    for offset in range(0, len(rows), BATCH_SIZE):
        current = rows[offset:offset + BATCH_SIZE]
        history = [data.histories[i] for i in current]
        _, encoded, mask = encode(model, ids, masks, current)
        mass = restrict(prior.score(history), history)
        scorer = CachedScorer(model, encoded) if use_cache else None

        def checked_score(model, encoded, mask, paths):
            nonlocal largest_error
            baseline = original(model, encoded, mask, paths)
            actual = scorer(model, encoded, mask, paths)
            torch.testing.assert_close(actual, baseline, rtol=0, atol=3e-5)
            largest_error = max(largest_error, float((actual - baseline).abs().max()))
            return actual

        for mode, guided in (("none", False), ("flat", True)):
            common = model, trie, log_count, encoded, mask, mass, data.target[current], guided
            base = run_trace(*common)
            if use_cache:
                with patch.object(study, "next_log_p", checked_score):
                    accelerated = run_trace(*common)
                for actual, expected in zip(accelerated[:2], base[:2], strict=True):
                    np.testing.assert_array_equal(actual, expected)
            comparisons[mode].append(base[:2])

    differences = {}
    with np.load(path, allow_pickle=False) as archived:
        for mode, record in comparisons.items():
            preds, alive = (np.concatenate(part) for part in zip(*record, strict=True))
            differences[mode] = archive_delta(preds, alive, archived[mode][rows], archived[mode + "_alive"][rows], data.target[rows])
    return {"users": len(rows), "sample_seed": BOOTSTRAP_SEED, "user_indices": rows.tolist(),
            "original_cpu_minus_archive": differences, "cached_same_top10_and_survival": True if use_cache else None,
            "cached_max_absolute_token_log_probability_error": largest_error if use_cache else None,
            "seconds": monotonic() - start}


@torch.inference_mode()
def decode(model, trie, log_count, ids, masks, masses, data, tokens, use_cache, split):
    order = np.argsort(masks.sum(dim=1).numpy(), kind="stable")
    prediction = np.empty((len(order), 10), dtype=np.int64)
    start = monotonic()
    maximum_error = 0.0
    for offset in range(0, len(order), BATCH_SIZE):
        current = order[offset:offset + BATCH_SIZE]
        history = [data.histories[i] for i in current]
        mass = restrict(np.asarray(masses[current]), history)
        x, encoded, mask = encode(model, ids, masks, current)
        common = model, trie, log_count, encoded, mask, mass, data.target[current], True
        if use_cache:
            with patch.object(study, "next_log_p", CachedScorer(model, encoded)):
                preds, alive, candidates, lm, score = run_trace(*common)
        else:
            preds, alive, candidates, lm, score = run_trace(*common)
        if offset == 0:
            if use_cache:
                base = run_trace(*common)
                np.testing.assert_array_equal(preds, base[0])
                np.testing.assert_array_equal(alive, base[1])
            independent = study.score_paths(model, x, mask, torch.as_tensor(tokens)[candidates])
            torch.testing.assert_close(lm, independent, rtol=1e-5, atol=3e-5)
            graph = torch.as_tensor(mass).gather(1, candidates).log()
            torch.testing.assert_close(score, study.T5_WEIGHT * independent + graph, rtol=1e-5, atol=3e-5)
            maximum_error = float((lm - independent).abs().max())
        prediction[current] = preds
        if offset % (BATCH_SIZE * 100) == 0 or offset + BATCH_SIZE >= len(order):
            completed = min(offset + BATCH_SIZE, len(order))
            seconds = monotonic() - start
            print(f"{split} decoded {completed}/{len(order)} in {seconds:.1f}s", flush=True)
    return prediction, {"seconds": monotonic() - start, "first_batch_max_absolute_path_score_error": maximum_error}


def score(data, reference, prediction):
    seen = data.seen()
    sorted_items = np.sort(prediction, axis=1)
    if ((prediction[:, :, None] == seen[:, None, :]).any() or (np.diff(sorted_items, axis=1) == 0).any()
            or (prediction < 0).any()):
        raise ValueError("The strict fusion ranking contains an ineligible or repeated item")
    runs = {"directory_t5": Evaluation(reference["none"].rows),
            "full_train_flat": Evaluation(reference["flat"].rows),
            "strict_earlier_days_flat": Evaluation(metrics(prediction == data.target[:, None]))}
    groups = {"all": np.ones(len(data.users), dtype=np.bool_), "same_day": data.same_day, "cross_day": ~data.same_day}
    return {name: {"users": int(group.sum()), "methods": {mode: run.summary(group) for mode, run in runs.items()},
                   "strict_minus_full_train_flat": paired(runs["strict_earlier_days_flat"], runs["full_train_flat"], group),
                   "strict_minus_directory_t5": paired(runs["strict_earlier_days_flat"], runs["directory_t5"], group),
                   "full_train_flat_minus_directory_t5": paired(runs["full_train_flat"], runs["directory_t5"], group)}
            for name, group in groups.items()}


def markdown(report):
    lines = [SECTION, "", "## 目标日前协同先验与原 DeSE 的全程融合", "",
             "冻结原 DeSE TIGER 权重和 SID，沿用最近 20 件历史、目录约束和束宽 20。"
             "全程融合每步使用前缀协同概率质量，T5 对数概率系数为 0.3，末轮追加 EOS 分数。"
             "日期截断仅作用在 CF 转移和热度上。历史可含目标同日记录，T5 权重来自原逐用户留二训练。", ""]
    rows = []
    for split, split_label in (("val", "验证"), ("test", "测试")):
        for name, label in (("all", "全部"), ("same_day", "同日"), ("cross_day", "跨日")):
            row = report["splits"][split]["groups"][name]
            rows.append([split_label, label, f"{row['users']:,}",
                         *(percent(row["methods"][mode]["ndcg@10"]) for mode in
                           ("directory_t5", "full_train_flat", "strict_earlier_days_flat")),
                         interval(row["strict_minus_directory_t5"]["ndcg@10"]),
                         interval(row["strict_minus_full_train_flat"]["ndcg@10"])])
    lines += table(["划分", "与前件间隔", "人数", "目录 T5", "全训练融合", "目标日前融合",
                    "相对目录 T5，百分点", "相对全训练融合，百分点"], rows)
    replay_stats = {split: value["replay"] for split, value in report["splits"].items()}
    mismatch = sum(policy["top10_list_mismatches"] for stats in replay_stats.values()
                   for policy in stats["original_cpu_minus_archive"].values())
    survival = sum(policy["survival_row_mismatches"] for stats in replay_stats.values()
                   for policy in stats["original_cpu_minus_archive"].values())
    rows = sum(stats["users"] for stats in replay_stats.values())
    lines += [f"原 CPU 算子在两个切分共回放 {rows} 名用户。相对归档的两种解码共有 {mismatch} 行 Top-10 不同，"
              f"{survival} 行的正确前缀存活记录不同。表中区间来自 10,000 次用户配对 bootstrap。"
              "[回放误差与完整 Recall@10](outputs/timing_decode.json)", ""]
    if report["cached_scorer"]:
        error = max(stats["cached_max_absolute_token_log_probability_error"] for stats in replay_stats.values())
        lines += [f"CPU 复用交叉注意力投影。抽样检查中，复用版与原 CPU 算子的下一 token 对数概率最大绝对误差为 {error:.3g}，"
                  "Top-10 和逐位存活一致。", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay-only", action="store_true", help="Check the two full-training decoder archives")
    parser.add_argument("--plain-scorer", action="store_true", help="Use the original next-token scorer for all queries")
    args = parser.parse_args()
    use_cache = not args.plain_scorer
    torch.set_num_threads(THREADS)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    model = study.load_model("cpu", REFERENCE)
    items, users, sequences, days = load_data()
    catalog, _, run = codebook("dese", REFERENCE, items)
    stored = read(OUTPUT / "cf_only.json")
    params = stored["prior_parameters"]
    if (params != study.PRIOR_ARGS or stored["rank_fusion_t5_weight"] != study.T5_WEIGHT
            or model.config["num_beams"] != 20 or model.config["max_item_seq_len"] != MAX_HISTORY):
        raise ValueError("The active decoder settings differ from the original experiment")
    tokens = np.array([model.tokenizer.item2tokens[item] for item in items])
    trie, log_count = study.levels_for_items(tokens, "cpu")
    train = [row[:-2] for row in sequences]
    train_days = [row[:-2] for row in days]
    full = build_prior(train, tokens, depth=0, **params)
    forward, reverse, _ = dated_transitions(train, train_days, len(items), params)
    record_days = np.concatenate(train_days)
    order = np.argsort(record_days, kind="stable")
    records, record_days = np.concatenate(train)[order], record_days[order]
    with np.load(run / "test-predictions.npz", allow_pickle=False) as native:
        np.testing.assert_array_equal(native["user"], users)
        targets = np.array([row[-1] for row in sequences])
        np.testing.assert_array_equal(native["target_item_id"], targets + 1)
        np.testing.assert_array_equal(native["target_sid_tokens"][:, :-1], tokens[targets])

    dependencies = (CACHE / "Beauty.inter.json", CACHE / "items.json", processed_dir() / "all_seqs.json",
                    processed_dir() / "id_mapping.json", OUTPUT / "cf_only.json", OUTPUT / "timing.json")
    report = {"checkpoint_sha256": catalog["checkpoint_sha256"], "codebook_sha256": catalog["codebook_sha256"],
              "parameters": params, "t5_weight": study.T5_WEIGHT, "beam_width": model.config["num_beams"],
              "max_history": MAX_HISTORY, "device": "cpu", "torch": str(torch.__version__), "cpu_threads": THREADS,
              "decode_batch_size": BATCH_SIZE, "cached_scorer": use_cache,
              "train_cutoff": "Within each user's leave-two-out training prefix, count only interactions before the target UTC day.",
              "inputs_sha256": {path.name: digest(path) for path in dependencies},
              "code_sha256": {path.name: digest(path) for path in (Path(__file__), HERE / "timing.py", HERE / "decode_study.py")},
              "bootstrap": {"samples": BOOTSTRAP_SAMPLES, "seed": BOOTSTRAP_SEED, "unit": "user"}, "splits": {}}
    for split, end in SPLITS.items():
        data = queries(users, sequences, days, end)
        archive = OUTPUT / f"dese-{split}.npz"
        prior = {"params": params, "weight": study.T5_WEIGHT}
        reference, archive_sha = read_decoders(OUTPUT, "dese", split, users, data.target, data.seen(), catalog, prior)
        ids, masks = study.history_inputs(model, items, users, data.histories, "cpu")
        check = replay(model, trie, log_count, ids, masks, full, data, archive, use_cache)
        print(split, "full-training replay", check["original_cpu_minus_archive"],
              "cached max error", check["cached_max_absolute_token_log_probability_error"], flush=True)
        if args.replay_only:
            continue
        with TemporaryDirectory(prefix=f"beauty-timing-{split}-", dir="/tmp") as directory:
            start = monotonic()
            shape = (len(users), len(items))
            mass = np.memmap(Path(directory) / "mass.dat", dtype=np.float32, mode="w+", shape=shape)
            strict_mass(mass, data, (forward, reverse), records, record_days, len(items), params)
            prep = monotonic() - start
            print(f"{split} prepared probabilities in {prep:.1f}s", flush=True)
            prediction, runtime = decode(model, trie, log_count, ids, masks, mass, data, tokens, use_cache, split)
            del mass
        report["splits"][split] = {"users": len(users), "full_training_archive_sha256": archive_sha, "replay": check,
                                  "prepare_probability_seconds": prep, **runtime, "groups": score(data, reference, prediction)}
        print(split, report["splits"][split]["groups"]["all"]["methods"], flush=True)
        write_json(REPORT, report)
    if not args.replay_only:
        text = MARKDOWN.read_text(encoding="utf-8").split(SECTION, maxsplit=1)[0].rstrip()
        MARKDOWN.write_text(text + "\n\n" + markdown(report), encoding="utf-8")


if __name__ == "__main__":
    main()
