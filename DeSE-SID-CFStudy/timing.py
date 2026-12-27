"""Measure cross-user date overlap in Beauty's leave-two-out CF evaluation."""

import sys
from pathlib import Path

import numpy as np
from scipy import sparse


HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "outputs"
sys.path.insert(0, str(HERE.parent / "DeSE-SID-Rank"))

from audit import BOOTSTRAP_SAMPLES, BOOTSTRAP_SEED, metrics, verify_metrics
from beauty_data import CACHE, REFERENCE, digest, load_data, processed_dir, read
from cf_only import BATCH_SIZE, SPLITS
from compare import Evaluation, codebook, paired, read_decoders, table
from prior import MAX_HISTORY, TreePrior, build_prior
from provenance import write_json
from ranking import profile, top_items


class DatedRows:
    """Keep transitions in source-item and availability-date order."""

    def __init__(self, sources, destinations, days, weights, n_items):
        self.origin = int(days.min())
        self.span = int(days.max()) - self.origin + 1
        keys = sources.astype(np.int64) * self.span + (days - self.origin)
        order = np.argsort(keys, kind="stable")
        self.keys = keys[order]
        self.destinations = destinations[order]
        self.weights = weights[order]
        self.starts = np.r_[0, np.bincount(sources, minlength=n_items).cumsum()]
        self.n_items = n_items

    def counts(self, sources, cutoff):
        offset = np.clip(int(cutoff) - self.origin, 0, self.span)
        first = self.starts[sources]
        last = np.searchsorted(self.keys, sources.astype(np.int64) * self.span + offset)
        size = last - first
        ends = size.cumsum()
        relative_starts = np.r_[0, ends[:-1]]
        positions = np.arange(ends[-1]) + np.repeat(first - relative_starts, size)
        rows = np.repeat(np.arange(len(sources)), size)
        return sparse.csr_matrix((self.weights[positions], (rows, self.destinations[positions])),
                                 shape=(len(sources), self.n_items))


def dated_transitions(train, days, n_items, parameters):
    sources, destinations, dates, weights = [], [], [], []
    for lag in range(1, parameters["max_lag"] + 1):
        eligible = [(row, when) for row, when in zip(train, days, strict=True) if len(row) > lag]
        if not eligible:
            break
        left = np.concatenate([row[:-lag] for row, _ in eligible])
        right = np.concatenate([row[lag:] for row, _ in eligible])
        day = np.concatenate([when[lag:] for _, when in eligible])
        nonself = left != right
        sources.append(left[nonself])
        destinations.append(right[nonself])
        dates.append(day[nonself])
        weights.append(np.full(nonself.sum(), parameters["decay"] ** (lag - 1), dtype=np.float32))
    pair_keys, pair_ids = np.unique(sources[0].astype(np.int64) * n_items + destinations[0], return_inverse=True)
    first_day = np.full(len(pair_keys), np.iinfo(np.int32).max, dtype=np.int32)
    np.minimum.at(first_day, pair_ids, dates[0])
    left, right, available, weight = map(np.concatenate, (sources, destinations, dates, weights))
    return (DatedRows(left, right, available, weight, n_items), DatedRows(right, left, available, weight, n_items),
            dict(zip(pair_keys, first_day, strict=True)))


def local_prior(forward, reverse, sources, cutoff, frequency, parameters):
    """Build depth-zero CF rows only for items present in histories on this date."""
    counts = forward.counts(sources, cutoff) + parameters["reverse_weight"] * reverse.counts(sources, cutoff)
    smoothing = parameters["smoothing"]
    denominator = np.asarray(counts.sum(axis=1)).ravel() + smoothing
    counts = counts.multiply(1.0 / denominator[:, None]).tocsr()
    n_items = len(frequency)
    row_sizes = np.zeros(n_items, dtype=np.int64)
    row_sizes[sources] = np.diff(counts.indptr)
    direct = sparse.csr_matrix((counts.data, counts.indices, np.r_[0, row_sizes.cumsum()]), shape=(n_items, n_items))
    backoff = np.ones((n_items, 1), dtype=np.float32)
    backoff[sources, 0] = smoothing / denominator
    popularity = frequency.astype(np.float32) + 0.5
    popularity /= popularity.sum()
    return TreePrior(popularity, parameters["recency"], np.zeros(n_items, dtype=np.int32), backoff, direct)


def cf_predictions(prior, histories, target):
    products, rank_scores, target_scores = [], [], []
    for start in range(0, len(histories), BATCH_SIZE):
        current = histories[start:start + BATCH_SIZE]
        mass = prior.score(current)
        mass[profile(current, len(prior.catalog_mass)).nonzero()] = 0.0
        top = top_items(mass, 10)
        scores = np.take_along_axis(mass, top, axis=1)
        if not np.isfinite(scores).all() or (scores <= 0).any():
            raise ValueError("An ineligible product entered a CF ranking")
        products.append(top)
        rank_scores.append(scores)
        target_scores.append(mass[np.arange(len(current)), target[start:start + len(current)]])
    return tuple(map(np.concatenate, (products, rank_scores, target_scores)))


def cutoff_predictions(train, days, histories, target, cutoffs, n_items, parameters):
    forward, reverse, first_day = dated_transitions(train, days, n_items, parameters)
    records = np.concatenate(train)
    record_days = np.concatenate(days)
    sorted_records = np.argsort(record_days, kind="stable")
    records, record_days = records[sorted_records], record_days[sorted_records]
    order = np.argsort(cutoffs, kind="stable")
    dates, starts = np.unique(cutoffs[order], return_index=True)
    checks = set(dates[np.linspace(0, len(dates) - 1, num=9, dtype=int)])
    by_date = np.split(order, starts[1:])
    prediction = np.empty((len(histories), 10), dtype=np.int64)
    frequency = np.zeros(n_items, dtype=np.int64)
    previous = 0
    spot_checked = []
    for cutoff, rows in zip(dates, by_date, strict=True):
        stop = np.searchsorted(record_days, cutoff)
        np.add.at(frequency, records[previous:stop], 1)
        previous = stop
        history = [histories[row] for row in rows]
        sources = np.unique(np.concatenate(history))
        prior = local_prior(forward, reverse, sources, cutoff, frequency, parameters)
        products, scores, labels = cf_predictions(prior, history, target[rows])
        prediction[rows] = products
        if cutoff in checks:
            # Check date indexing, popularity and scores against a full refit.
            shortened = [row[:np.searchsorted(date, cutoff)] for row, date in zip(train, days, strict=True)]
            reference = build_prior(shortened, np.zeros((n_items, 5), dtype=np.int32), depth=0, **parameters)
            np.testing.assert_array_equal(prior.catalog_mass, reference.catalog_mass)
            expected = cf_predictions(reference, history, target[rows])
            np.testing.assert_array_equal(products, expected[0])
            np.testing.assert_allclose(scores, expected[1], atol=1e-9, rtol=1e-6)
            np.testing.assert_allclose(labels, expected[2], atol=1e-9, rtol=1e-6)
            spot_checked.append({"target_day_since_epoch": int(cutoff), "queries": len(rows), "training_rows": int(stop)})
    return prediction, first_day, record_days, spot_checked


def full_cf(archive, manifest, split, items, users, target, history, prior):
    if digest(archive) != manifest["history_support"]["sha256"]:
        raise ValueError(f"Unexpected CF-only input archive for {split}")
    products, scores, labels = cf_predictions(prior, history, target)
    with np.load(archive, allow_pickle=False) as result:
        np.testing.assert_array_equal(result["user"], users)
        np.testing.assert_array_equal(result["target_item"], target)
        np.testing.assert_array_equal(result["target_asin"], np.asarray(items)[target])
        np.testing.assert_array_equal(products, result["cf_only_preds"])
        np.testing.assert_array_equal(scores, result["cf_only_scores"])
        np.testing.assert_array_equal(labels, result["cf_target_score"])
    rows = metrics(products == target[:, None])
    verify_metrics(rows, manifest["strata"]["all"]["methods"]["cf_only"], str(archive))
    return Evaluation(rows)


def summarize(groups, methods):
    records = {}
    for label, keep in groups.items():
        old, new = methods.values()
        contribution = {key: float(method.rows["ndcg@10"][keep].sum() / len(keep)) for key, method in methods.items()}
        records[label] = {"users": int(keep.sum()),
                          "methods": {key: method.summary(keep) for key, method in methods.items()},
                          "paired_second_minus_first": paired(new, old, keep),
                          "contribution_to_all_ndcg@10": contribution,
                          "paired_contribution_to_all_ndcg@10": list(contribution.values())[1] - list(contribution.values())[0]}
    return records


def analyze(split, end, items, users, sequences, days, strict, first_day, record_days, prior, stored, catalog):
    target = np.array([row[end] for row in sequences], dtype=np.int32)
    predecessor = np.array([row[end - 1] for row in sequences], dtype=np.int64)
    target_day = np.array([row[end] for row in days], dtype=np.int32)
    same_day = target_day == np.array([row[end - 1] for row in days])
    history = [row[:end][-MAX_HISTORY:] for row in sequences]
    mask = np.full((len(history), MAX_HISTORY), -1, dtype=np.int32)
    for destination, row in zip(mask, history, strict=True):
        destination[:len(row)] = row
    if (target[:, None] == mask).any() or (strict[:, :, None] == mask[:, None, :]).any():
        raise ValueError("A repeat target or ineligible recommendation was found in the aligned split")
    archive = OUTPUT / f"history-support-{split}.npz"
    full = full_cf(archive, stored["splits"][split], split, items, users, target, history, prior)
    prior_config = {"params": stored["prior_parameters"], "weight": stored["rank_fusion_t5_weight"]}
    dese, dese_digest = read_decoders(OUTPUT, "dese", split, users, target, mask, catalog, prior_config)
    policy = {mode: Evaluation(dese[mode].rows) for mode in ("none", "flat")}
    unavailable = np.iinfo(np.int32).max
    earliest = np.array([first_day.get(key, unavailable) for key in predecessor * len(items) + target], dtype=np.int32)
    seen = earliest != unavailable
    edge_groups = {"seen_earlier_day": earliest < target_day, "seen_same_day": earliest == target_day,
                   "seen_later_day": seen & (earliest > target_day), "unseen": ~seen}
    np.testing.assert_array_equal(np.sum(list(edge_groups.values()), axis=0), 1)
    edge = summarize(edge_groups, policy)
    total = summarize({"all": np.ones(len(users), dtype=np.bool_)}, policy)["all"]
    np.testing.assert_allclose(sum(row["paired_contribution_to_all_ndcg@10"] for row in edge.values()),
                               total["paired_contribution_to_all_ndcg@10"], rtol=0, atol=1e-12)

    date_groups = {"all": np.ones(len(users), dtype=np.bool_), "same_day": same_day, "cross_day": ~same_day}
    date = summarize(date_groups, {"full_train": full, "strict_earlier_days": Evaluation(metrics(strict == target[:, None]))})
    future = len(record_days) - np.searchsorted(record_days, target_day, side="right")
    print(split, [(name, row["users"]) for name, row in edge.items()],
          {name: row["ndcg@10"] for name, row in date["all"]["methods"].items()}, flush=True)
    return {"users": len(users), "full_cf_exact_archive_match": True, "dese_prediction_sha256": dese_digest,
            "full_cf_prediction_sha256": stored["splits"][split]["history_support"]["sha256"],
            "dese_full": total, "dese_by_first_forward_adjacent_edge_day": edge, "cf_only_by_predecessor_day": date,
            "users_with_later_training_records": int((future > 0).sum()),
            "median_fraction_of_training_records_strictly_later": float(np.median(future / len(record_days)))}


def percent(value):
    return f"{100 * value:.4f}%"


def interval(value):
    lo, hi = value["ci95"]
    return f"{100 * value['delta']:+.4f} [{100 * lo:+.4f}, {100 * hi:+.4f}]"


def markdown(report):
    lines = ["# Beauty 的全局时间混淆", "",
             "逐用户留二允许其他用户的训练记录日期晚于当前目标日。目标日用于设置回溯评估的截止时间。"
             "协同图的一条样本转移在两个端点都已发生后可用，包括以 0.35 加权的反向项。"
             "商品热度也只计对应目标日前的训练记录，保留每个商品的 0.5 平滑。", "",
             "## 已见正向相邻边首次出现日", "",
             "只查看最近一件商品到真实目标的同向相邻边。首次出现日取该边所有训练出现中最早的终点日期。"
             "目标商品用于事后分组。目录 T5 和全程融合均读取已存的原 DeSE 结果。"
             "每种方法的贡献为组内 NDCG@10 乘该组占全部用户的比例，差值的贡献使用同一分母。", ""]
    split_names = {"val": "验证", "test": "测试"}
    labels = {"seen_earlier_day": "早于目标日", "seen_same_day": "同目标日", "seen_later_day": "晚于目标日", "unseen": "全训练段无边"}
    rows = []
    for split, result in report["splits"].items():
        for name, row in result["dese_by_first_forward_adjacent_edge_day"].items():
            methods, contribution = row["methods"], row["contribution_to_all_ndcg@10"]
            rows.append([split_names[split], labels[name], f"{row['users']:,}", percent(methods["none"]["ndcg@10"]),
                         percent(methods["flat"]["ndcg@10"]), interval(row["paired_second_minus_first"]["ndcg@10"]),
                         f"{100 * contribution['none']:.4f}", f"{100 * contribution['flat']:.4f}",
                         f"{100 * row['paired_contribution_to_all_ndcg@10']:+.4f}"])
    lines += table(["划分", "边首次出现日", "人数", "目录 T5", "全程融合", "差值及 95% 区间，百分点",
                    "T5 贡献", "融合贡献", "差值贡献，百分点"], rows)
    val, test = (report["splits"][name] for name in ("val", "test"))
    users, median = test["users_with_later_training_records"], test["median_fraction_of_training_records_strictly_later"]
    lines += [f"测试有 {users:,}/{test['users']:,} 人的目标日早于至少一条训练记录。每个查询对应的严格更晚训练记录比例"
              f"中位数为 {100 * median:.2f}%，验证为 {100 * val['median_fraction_of_training_records_strictly_later']:.2f}%。"
              "按首次出现日分层描述归档预测的组成，截断后实际排序的变化由下表测量。", "",
              "## 只在训练段中使用目标日前的记录", "",
              "仅比较纯 CF，参数和候选规则相同。保留原评估历史的最近 20 件商品并将其从推荐中屏蔽。"
              "历史仍可含目标同日商品，同日与跨日按最近历史商品与目标的记录日期划分。"
              "商品目录、5-core 筛选和逐用户留二划分沿用原实验。此处测量固定评估协议内对训练日期的敏感性，"
              "T5 的训练与解码维持归档设定。", ""]
    time_labels = {"all": "全部", "same_day": "同日", "cross_day": "跨日"}
    rows = []
    for split, result in report["splits"].items():
        for name, row in result["cf_only_by_predecessor_day"].items():
            old, new = row["methods"].values()
            delta = row["paired_second_minus_first"]
            rows.append([split_names[split], time_labels[name], f"{row['users']:,}",
                         percent(old["ndcg@10"]), percent(new["ndcg@10"]), interval(delta["ndcg@10"]),
                         percent(old["recall@10"]), percent(new["recall@10"]), interval(delta["recall@10"])])
    lines += table(["划分", "与前件间隔", "人数", "全训练 NDCG@10", "目标日前 NDCG@10", "差值及 95% 区间，百分点",
                    "全训练 Recall@10", "目标日前 Recall@10", "差值及 95% 区间，百分点"], rows)
    lines += ["两套留出集的全训练重算逐条复现现有 CF-only 的前十商品、分数和真实目标分数。"
              "截断实现用九个日期的独立全量重建复核。区间来自 10,000 次用户配对 bootstrap。"
              "[输入与结果校验值](outputs/timing.json) · [纯 CF 归档](cf_only.md)", "",
              "从本目录重算。 [实现](timing.py)", "", "~~~bash",
              "source ../../RecModel-Analysis/paper/GrIS/reproduce/env.sh",
              'CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 "$GRIS_PYTHON" -B timing.py',
              "~~~", ""]
    return "\n".join(lines)


def main():
    items, users, sequences, days = load_data()
    stored_file = OUTPUT / "cf_only.json"
    stored = read(stored_file)
    parameters = stored["prior_parameters"]
    train = [row[:-2] for row in sequences]
    train_days = [row[:-2] for row in days]
    histories = [row[:end][-MAX_HISTORY:] for end in SPLITS.values() for row in sequences]
    target = np.array([row[end] for end in SPLITS.values() for row in sequences], dtype=np.int32)
    cutoffs = np.array([row[end] for end in SPLITS.values() for row in days], dtype=np.int32)
    strict, first, record_days, checks = cutoff_predictions(train, train_days, histories, target, cutoffs, len(items), parameters)
    prior = build_prior(train, np.zeros((len(items), 5), dtype=np.int32), depth=0, **parameters)
    catalog, _, _ = codebook("dese", REFERENCE, items)
    processed = processed_dir()
    report = {"train_boundary": "Each user excludes the last two events. A transition is available on its later endpoint's UTC date.",
              "strict_cutoff": "Use only training records dated strictly before each held-out target's UTC date.",
              "evaluation_history": "For both priors, use and exclude the same last 20 visible items, including same-day history.",
              "prior_parameters": parameters, "dese_catalog": catalog, "training_interactions": len(record_days),
              "inputs_sha256": {p.name: digest(p) for p in (CACHE / "Beauty.inter.json", CACHE / "items.json",
                                                           processed / "all_seqs.json", processed / "id_mapping.json", stored_file)},
              "code_sha256": digest(Path(__file__)), "independent_refit_checks": checks,
              "bootstrap": {"samples": BOOTSTRAP_SAMPLES, "seed": BOOTSTRAP_SEED, "unit": "user"}, "splits": {}}
    for (split, end), split_predictions in zip(SPLITS.items(), np.split(strict, len(SPLITS)), strict=True):
        report["splits"][split] = analyze(split, end, items, users, sequences, days, split_predictions, first, record_days,
                                           prior, stored, catalog)
    write_json(OUTPUT / "timing.json", report)
    (HERE / "timing.md").write_text(markdown(report), encoding="utf-8")


if __name__ == "__main__":
    main()
