"""Validate the frozen Beauty runs and compare them on paired users."""

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "DeSE-SID-Rank"))

from audit import BOOTSTRAP_SAMPLES, BOOTSTRAP_SEED, metrics, paired_interval, verify_metrics, verify_tiger
from beauty_data import BASE, OUTPUT, REFERENCE, digest, load_data, read
from prior import MAX_HISTORY
from provenance import write_json


RQ = ROOT.parent / "RecModel-Analysis/paper/GrIS/results/per_seed/Beauty/tiger/seed-42"
PREFIX = HERE / "prefix/outputs/Beauty"
FOLDERS = {"rq": RQ, "text": BASE / "outputs/Beauty/text_only_k3/t5", "dese": REFERENCE,
           "predictive": ROOT / "DeSE-SID-Predictive/outputs/Beauty/history/seed-42", "rank": OUTPUT,
           "se": PREFIX / "se", "window": PREFIX / "window", "query": PREFIX / "query",
           "query_shuffled": PREFIX / "query_shuffled", "rq_control": PREFIX / "rq_control",
           "reverse": HERE / "roles/outputs/Beauty/reverse", "joint": HERE / "chains/outputs/Beauty/joint"}
SPLITS = {"val": -2, "test": -1}
DECODERS = ("none", "rerank", "guided_then_t5", "flat")
WITHIN = (("rerank", "none"), ("flat", "rerank"), ("flat", "none"), ("guided_then_t5", "none"))
BETWEEN = (("dese", "text"), ("dese", "rq"), ("dese", "rq_control"), ("rq_control", "rq"),
           ("rank", "dese"), ("predictive", "dese"),
           ("se", "dese"), ("window", "dese"), ("query", "dese"),
           ("window", "se"), ("query", "se"), ("query", "window"), ("query", "query_shuffled"),
           ("reverse", "se"), ("joint", "se"), ("joint", "reverse"), ("joint", "dese"),
           ("reverse", "dese"), ("joint", "window"), ("joint", "rq_control"))
EDGES = ("popular", "binary", "counts", "directional")
EDGE_STEPS = ("none", *EDGES, "flat")
PAIRED_METRICS = ("ndcg@10", "recall@10")


@dataclass(frozen=True)
class Evaluation:
    rows: dict
    alive: np.ndarray | None = None

    def summary(self, selected=slice(None)):
        out = {key: float(values[selected].mean()) for key, values in self.rows.items()}
        out["hits@10"] = int(self.rows["recall@10"][selected].sum())
        if self.alive is not None:
            out["alive"] = self.alive[selected].sum(axis=0).tolist()
        return out


def codebook(name, directory, items):
    run = directory if name == "rq" else directory / "tiger/seed-42"
    table = directory / ("items.sem_ids" if name == "rq" else "Beauty.sem_ids")
    saved = read(table)
    codes = np.asarray([saved[item] for item in items])
    stats = read(run / "effective-config.json")
    checkpoint = read(run / "command-result.json")["checkpoint"]
    path = Path(checkpoint["path"]) if name == "rq" else run / "checkpoints/best.pth"
    if digest(path) != checkpoint["sha256"] or sorted(saved) != sorted(items):
        raise ValueError(f"Invalid archived checkpoint or catalog for {name}")
    widths = np.asarray(stats["rq_codebook_size"])
    if codes.shape != (len(items), len(widths)) or (codes < 0).any() or (codes >= widths).any():
        raise ValueError(f"Invalid SID table for {name}")
    depth = codes.shape[1]
    record = {"codebook_sha256": digest(table), "checkpoint_sha256": checkpoint["sha256"],
              "actual_sid_widths": (codes.max(axis=0) + 1).tolist(), "allocated_sid_widths": widths.tolist(),
              "distinct_prefixes": [len(np.unique(codes[:, :i], axis=0)) for i in range(1, depth + 1)],
              "sid_depth": depth, "n_parameters": stats["n_parameters"], "world_size": stats.get("world_size", 1),
              "vocab_size": int(widths.sum()) + stats["n_user_tokens"] + 2, "size": len(items)}
    return record, codes, run


def verify_training(run, *, rq_control=False):
    """Require identical effective configurations and the original validation cohort."""
    baseline = REFERENCE / "tiger/seed-42"
    reference = read(baseline / "effective-config.json")
    config = read(run / "effective-config.json")
    independent = {"sem_ids_path", "sid_file", "run_local_time", "reference_dir", "log_dir",
                   "tensorboard_log_dir", "ckpt_dir", "final_metrics_file"}
    if rq_control:
        independent.update(("rq_codebook_size", "sid_codebook_sizes"))
        if config["rq_codebook_size"] != [256] * 4 + [511] or config["sid_codebook_sizes"] != [256] * 4 + [2]:
            raise ValueError("Unexpected five-digit RQ control token allocation")
    different = [key for key in (reference.keys() | config.keys()) - independent
                 if reference.get(key) != config.get(key)]
    if different or config["world_size"] != 4 or config["sid_file"]["sha256"] != digest(run.parents[1] / "Beauty.sem_ids"):
        raise ValueError(f"Mismatched training configuration or SID file in {run}: {different}")
    if read(run / "validation-users.json") != read(baseline / "validation-users.json"):
        raise ValueError(f"Different validation users in {run}")
    curve = read(run / "validation-curve.json")
    result = read(run / "command-result.json")
    test = read(run / "metrics.json")
    best = max(curve, key=lambda row: row[config["val_metric"]])
    if (best["evaluation"] != result["best_epoch"] or best[config["val_metric"]] != result["best_val_score"]
            or len(curve) != result["stop_epoch"] or test["split"] != "test" or test["epoch"] != result["best_epoch"]
            or test["metrics"] != result["test_results"] or test["step"] != best["optimizer_steps"]
            or len(curve) != min(config["epochs"], result["best_epoch"] + config["patience"])):
        raise ValueError(f"Unexpected checkpoint selection or test results in {run}")
    for epoch, row in enumerate(curve, start=1):
        if (row["evaluation"] != epoch or row["optimizer_steps"] != epoch * config["optimizer_steps_per_epoch"]
                or row["train_examples"] != config["split_sizes"]["train"]):
            raise ValueError(f"Inconsistent training trace at epoch {epoch} in {run}")
    return {"best_epoch": result["best_epoch"], "stop_epoch": len(curve), "best_val_score": result["best_val_score"],
            "validation_users": config["validation_users"], "user_cohort_sha256": digest(run / "validation-users.json"),
            "config_sha256": digest(run / "effective-config.json"), "predictions_sha256": digest(run / "test-predictions.npz")}


def native_rq(run, codes, widths, n_user_tokens, users, targets, items):
    path = run / "test-predictions.npz"
    with np.load(path, allow_pickle=False) as data:
        np.testing.assert_array_equal(data["user"], users)
        np.testing.assert_array_equal(data["target_item_id"], targets + 1)
        np.testing.assert_array_equal(data["target_asin"], np.asarray(items)[targets])
        labels = codes[targets] + 1 + np.r_[0, np.cumsum(widths)[:-1]]
        eos = sum(widths) + n_user_tokens + 1
        np.testing.assert_array_equal(data["target_sid_tokens"], np.c_[labels, np.full(len(users), eos)])
        rows = {f"{key}@{k}": data[f"{key}@{k}"].astype(np.float64) for key in ("ndcg", "recall") for k in (5, 10)}
    if any(row.shape != (len(users),) or not np.isfinite(row).all() or (row < 0).any() or (row > 1).any()
           for row in rows.values()):
        raise ValueError("Invalid per-user RQ archive metrics")
    verify_metrics(rows, read(run / "command-result.json")["test_results"], str(path))
    return rows


def validate_alive(alive, count, depth, saved):
    if alive.shape != (count, depth) or alive.dtype != np.bool_ or (alive[:, 1:] & ~alive[:, :-1]).any():
        raise ValueError("Invalid or nonmonotonic target prefix survival")
    np.testing.assert_array_equal(alive.sum(axis=0), saved)


def evaluation(preds, alive, config, targets, histories, size):
    if (preds.shape != (len(targets), 10) or preds.dtype.kind not in "iu" or (preds < 0).any()
            or (preds >= size).any() or (np.diff(np.sort(preds, axis=1), axis=1) == 0).any()):
        raise ValueError("Expected distinct, valid catalog items in every Top-10")
    if (preds[:, :, None] == histories[:, None, :]).any():
        raise ValueError("Visible history entered the Top-10")
    rows = metrics(preds == targets[:, None])
    if (rows["recall@10"] & ~alive[:, -1]).any():
        raise ValueError("A Top-10 hit was absent from the final beam")
    verify_metrics(rows, config, "decoded predictions")
    return Evaluation(rows, alive)


def read_decoders(inputs, name, split, users, targets, histories, catalog, prior):
    archive = inputs / f"{name}-{split}.npz"
    cfg = read(archive.with_suffix(".json"))
    expected = {"name": name, "split": split, "history": MAX_HISTORY, "beam_width": 20, "items": catalog["size"],
                "users": len(users), "prior": prior["params"], "weight": prior["weight"],
                "checkpoint": catalog["checkpoint_sha256"], "codebook": catalog["codebook_sha256"]}
    if any(cfg.get(key) != value for key, value in expected.items()):
        raise ValueError(f"Configuration mismatch for {archive}")
    with np.load(archive, allow_pickle=False) as data:
        np.testing.assert_array_equal(data["users"], users)
        np.testing.assert_array_equal(data["target"], targets)
        alive = {mode: data[f"{mode}_alive"] for mode in ("none", "flat")}
        for mode, rows in alive.items():
            validate_alive(rows, len(users), catalog["sid_depth"], cfg["metrics"][f"{mode}_alive"])
        policies = {"none": "none", "rerank": "none", "guided_then_t5": "flat", "flat": "flat"}
        runs = {mode: evaluation(data[mode], alive[beam], cfg["metrics"][mode], targets, histories, catalog["size"])
                for mode, beam in policies.items()}
    return runs, digest(archive)


def read_edge(inputs, variant, split, users, targets, histories, catalog, prior):
    path = inputs / f"edge-{variant}-{split}.npz"
    cfg = read(path.with_suffix(".json"))
    expected = {"variant": variant, "split": split, "history": MAX_HISTORY, "beam_width": 20,
                "max_lag": 0 if variant == "popular" else 1,
                "reverse_weight": prior["params"]["reverse_weight"] if variant == "directional" else 1.0,
                "t5_weight": prior["weight"], "checkpoint": catalog["checkpoint_sha256"],
                "codebook": catalog["codebook_sha256"], "smoothing": prior["params"]["smoothing"],
                "recency": prior["params"]["recency"]}
    if any(cfg.get(key) != value for key, value in expected.items()):
        raise ValueError(f"Configuration mismatch for {path}")
    graph = cfg["training_graph"]
    if graph["users"] != len(users) or graph["items"] != catalog["size"] or graph["holdout_per_user"] != 2:
        raise ValueError(f"Training graph mismatch for {path}")
    with np.load(path, allow_pickle=False) as data:
        np.testing.assert_array_equal(data["users"], users)
        np.testing.assert_array_equal(data["target"], targets)
        alive = data["alive"]
        validate_alive(alive, len(users), catalog["sid_depth"], cfg["alive"])
        result = evaluation(data["preds"], alive, cfg["metrics"], targets, histories, catalog["size"])
    return result, {"sha256": digest(path), "training_graph": graph}


def interval(a, b):
    out = paired_interval(a.astype(float), b.astype(float), np.random.default_rng(BOOTSTRAP_SEED))
    return {"delta": out["delta_ndcg@10"], "ci95": out["ci95"]}


def paired(a, b, selected=slice(None)):
    out = {key: interval(a.rows[key][selected], b.rows[key][selected]) for key in PAIRED_METRICS}
    hit_a = a.rows["recall@10"][selected] > 0
    hit_b = b.rows["recall@10"][selected] > 0
    out.update(gained_hits=int((hit_a & ~hit_b).sum()), lost_hits=int((~hit_a & hit_b).sum()),
               shared_hits=int((hit_a & hit_b).sum()))
    if a.alive is not None and b.alive is not None and a.alive.shape == b.alive.shape:
        out["alive_rate_by_depth"] = [interval(x, y) for x, y in zip(a.alive[selected].T, b.alive[selected].T, strict=True)]
    return out


def normal_interval(estimate, influence):
    standard_error = float(influence.std(ddof=1) / np.sqrt(len(influence)))
    bound = 1.959963984540054 * standard_error
    return {"delta": float(estimate), "ci95": [float(estimate - bound), float(estimate + bound)],
            "paired_standard_error": standard_error}


def gain_interaction(a, b, selected=slice(None)):
    out = {}
    for metric in PAIRED_METRICS:
        a_flat, a_none = (a[mode].rows[metric][selected].astype(float) for mode in ("flat", "none"))
        b_flat, b_none = (b[mode].rows[metric][selected].astype(float) for mode in ("flat", "none"))
        interaction = a_flat - a_none - b_flat + b_none
        ratio_a, ratio_b = a_flat.mean() / a_none.mean(), b_flat.mean() / b_none.mean()
        influence = (a_flat - ratio_a * a_none) / a_none.mean() - (b_flat - ratio_b * b_none) / b_none.mean()
        out[metric] = {"absolute_gain_difference": normal_interval(interaction.mean(), interaction),
                       "relative_gain_a": float(ratio_a - 1), "relative_gain_b": float(ratio_b - 1),
                       "relative_gain_difference": normal_interval(ratio_a - ratio_b, influence)}
    return out


def policy_summary(runs, pairs=WITHIN, selected=slice(None)):
    return {"methods": {name: run.summary(selected) for name, run in runs.items()},
            "paired": {f"{a}_minus_{b}": paired(runs[a], runs[b], selected) for a, b in pairs}}


def history_strata(inputs, support_record, split, users, targets, items, runs):
    archive = inputs / f"history-support-{split}.npz"
    if digest(archive) != support_record["splits"][split]["history_support"]["sha256"]:
        raise ValueError(f"History support cache mismatch for {split}")
    with np.load(archive, allow_pickle=False) as data:
        np.testing.assert_array_equal(data["user"], users)
        np.testing.assert_array_equal(data["target_item"], targets)
        np.testing.assert_array_equal(data["target_asin"], np.asarray(items)[targets])
        lag = data["minimum_training_lag"]
    if lag.dtype.kind not in "iu" or lag.shape != targets.shape or (lag < 0).any() or (lag > 16).any():
        raise ValueError("Invalid minimum training lag cache")
    groups = {"lag_1": lag == 1, "lag_2_to_5": (lag >= 2) & (lag <= 5),
              "lag_6_to_16": lag >= 6, "no_direct_edge": lag == 0}
    pairs = (*WITHIN, ("none", "native")) if "native" in runs else WITHIN
    results = {}
    for name, keep in groups.items():
        report = policy_summary(runs, pairs, keep)
        report["users"] = int(keep.sum())
        for contrast in report["paired"].values():
            for metric in PAIRED_METRICS:
                contrast[metric]["contribution_to_all_users"] = contrast[metric]["delta"] * keep.mean()
        results[name] = report
    return results


def analyze_split(inputs, split, users, targets, histories, items, models, rq_collision, support_record):
    prior = {"params": support_record["prior_parameters"], "weight": support_record["rank_fusion_t5_weight"]}
    decoders, sources = {}, {}
    for name, (metadata, codes, run) in models.items():
        decoders[name], sources[name] = read_decoders(inputs, name, split, users, targets, histories, metadata, prior)
        if split == "test":
            if name == "rq":
                n_user_tokens = read(run / "effective-config.json")["n_user_tokens"]
                rows = native_rq(run, codes, metadata["allocated_sid_widths"], n_user_tokens, users, targets, items)
            else:
                rows, _ = verify_tiger(FOLDERS[name], items, users, targets)
            decoders[name]["native"] = Evaluation(rows)
    contrast_policies = (*DECODERS, "native") if split == "test" else DECODERS
    cross = {}
    for a, b in BETWEEN:
        cross[f"{a}_minus_{b}"] = {"same_decoder": {mode: paired(decoders[a][mode], decoders[b][mode])
                                                   for mode in contrast_policies},
                                  "cf_gain_interaction": gain_interaction(decoders[a], decoders[b])}

    keep = ~rq_collision[targets]
    rq_sensitivity = {"excluded_target_rows": int((~keep).sum()), "remaining_users": int(keep.sum()),
                      **policy_summary(decoders["rq"], selected=keep),
                      "dese_minus_rq": {mode: paired(decoders["dese"][mode], decoders["rq"][mode], keep)
                                        for mode in contrast_policies},
                      "dese_minus_rq_cf_gain_interaction": gain_interaction(decoders["dese"], decoders["rq"], keep)}
    edge_runs = {mode: decoders["dese"][mode] for mode in ("none", "flat")}
    edge_sources = {}
    for mode in EDGES:
        edge_runs[mode], edge_sources[mode] = read_edge(inputs, mode, split, users, targets, histories,
                                                      models["dese"][0], prior)
    training_graph = edge_sources[EDGES[0]]["training_graph"]
    if any(record["training_graph"] != training_graph for record in edge_sources.values()):
        raise ValueError(f"Edge ablations differ in training corpus for {split}")
    edge_steps = tuple(zip(EDGE_STEPS[1:], EDGE_STEPS[:-1], strict=True))
    edge_pairs = dict.fromkeys((*edge_steps, *((item, "none") for item in EDGE_STEPS[1:]),
                               *(("flat", item) for item in EDGE_STEPS[:-1])))
    return {"users": len(users), "codebooks": {name: policy_summary(runs) for name, runs in decoders.items()},
            "rq_flat_minus_dese_none": paired(decoders["rq"]["flat"], decoders["dese"]["none"]),
            "rq_control_flat_minus_dese_none": paired(decoders["rq_control"]["flat"], decoders["dese"]["none"]),
            "between_codebooks": cross, "rq_collision_sensitivity": rq_sensitivity,
            "dese_history_support": history_strata(inputs, support_record, split, users, targets, items, decoders["dese"]),
            "edge_ablation": policy_summary(edge_runs, edge_pairs),
            "codebook_cache_sha256": sources, "edge_inputs": edge_sources}


def format_metrics(stats):
    return f'{100 * stats["ndcg@10"]:.3f} / {100 * stats["recall@10"]:.3f}'


def format_interval(stats):
    lo, hi = stats["ci95"]
    return f'{100 * stats["delta"]:+.3f} [{100 * lo:+.3f}, {100 * hi:+.3f}]'


def table(head, rows):
    def line(cells):
        return "| " + " | ".join(str(x) for x in cells) + " |"

    return [line(head), line(["---"] * len(head)), *(line(row) for row in rows), ""]


def markdown(report):
    lines = ["# Beauty 码本与解码对照", "",
             "各组复用种子 42 的 T5 检查点。统一目录约束、最近 20 件历史过滤、束宽 20 和平坦先验，融合分数中的 T5 权重为 0.3。",
             "`none` 使用 T5 进行目录搜索，`rerank` 用先验重排其完成候选。`guided_then_t5` 用先验引导搜索后用 T5 重排，`flat` 在两步均使用融合分数。",
             "`native` 使用原生 TIGER 测试结果。`rq` 为四位码、单卡 T5，原生指标沿用归档碰撞计分。其余为五位码、四卡 T5。",
             "`rq_control` 保留存档 RQ 的四位码，按目录顺序增加消歧位，在与 DeSE 相同的总词表和训练配置下从头训练。",
             "`se` 在 DeSE 初始树上继续优化硬结构熵，`window` 加入多步窗口图，`query` 加入逐条历史的真实前缀对数收益，`query_shuffled` 把教师分布在同折内置乱。",
             "`reverse` 固定硬熵前四位，用桶内有向链倒序编号。`joint` 在硬熵上限内联合交换第四、五位，让同桶训练转移尽量共享末位减一的规则。", "",
             "## 指标和目标前缀存活", "",
             "每格为 NDCG@10 / Recall@10，单位为 %。存活数按 SID 位次排列，末位对应重排前的完整候选束。`rerank` 与 `none` 共用束，`guided_then_t5` 与 `flat` 共用束。", ""]
    splits = {"val": "验证", "test": "测试"}
    for split, label in splits.items():
        lines += [f"### {label}", ""]
        codebooks = report["splits"][split]["codebooks"]
        policies = ("native", *DECODERS) if split == "test" else DECODERS
        rows = [[name, *(format_metrics(row["methods"][mode]) for mode in policies),
                 *(" / ".join(map(str, row["methods"][mode]["alive"])) for mode in ("none", "flat"))]
                for name, row in codebooks.items()]
        lines += table(["码本", *policies, "none 存活", "flat 存活"], rows)
    lines += ["## 同码本的解码增益", "", "值为 NDCG@10 差值及 95% 用户配对 bootstrap 区间，单位为百分点。", ""]
    pairs = [f"{a}_minus_{b}" for a, b in WITHIN]
    rows = [[label, name, *(format_interval(row["paired"][key]["ndcg@10"]) for key in pairs)]
            for split, label in splits.items() for name, row in report["splits"][split]["codebooks"].items()]
    lines += table(["划分", "码本", *(f"{a}−{b}" for a, b in WITHIN)], rows)
    lines += ["## 同一解码方案下的码本差异", "",
              "绝对 CF 增益差为两套码本的 `flat−none` 之差。相对 CF 增幅差为两套码本的 `flat/none−1` 之差。两项区间均按配对标准误计算。", ""]
    rows = []
    for split, label in splits.items():
        for a, b in BETWEEN:
            row = report["splits"][split]["between_codebooks"][f"{a}_minus_{b}"]
            same = row["same_decoder"]
            gain = row["cf_gain_interaction"]["ndcg@10"]
            rows.append([label, f"{a}−{b}", *(format_interval(same[mode]["ndcg@10"]) if mode in same else "—"
                         for mode in ("native", *DECODERS)), format_interval(gain["absolute_gain_difference"]),
                         format_interval(gain["relative_gain_difference"])])
    lines += table(["划分", "码本差", "native", *DECODERS, "绝对 CF 增益差", "相对 CF 增幅差"], rows)
    lines += ["## RQ 碰撞目标敏感性", "",
              "删除 RQ 中目标 SID 对应多件商品的用户行。在同一保留样本上重新计算 RQ 指标和 DeSE−RQ 差值。", ""]
    rows = []
    for split, label in splits.items():
        row = report["splits"][split]["rq_collision_sensitivity"]
        rows.append([label, row["excluded_target_rows"], *(format_metrics(row["methods"][mode]) if mode in row["methods"] else "—"
                     for mode in ("native", *DECODERS)), format_interval(row["dese_minus_rq"]["flat"]["ndcg@10"])])
    lines += table(["划分", "删除行数", "native", *DECODERS, "DeSE−RQ flat"], rows)
    lines += ["## 原始 DeSE 的训练转移分层", "",
              "最短转移步数来自全部训练序列，比较最近 20 件历史商品中的任意一件与真实目标的双向直接转移。后三列为该组对全体 NDCG@10 增益的贡献，单位为百分点。", ""]
    group_labels = {"lag_1": "1", "lag_2_to_5": "2–5", "lag_6_to_16": "6–16", "no_direct_edge": "无边"}
    rows = []
    for split, label in splits.items():
        for group, row in report["splits"][split]["dese_history_support"].items():
            gains = [row["paired"][f"{mode}_minus_none"]["ndcg@10"]["contribution_to_all_users"]
                     for mode in DECODERS[1:]]
            rows.append([label, group_labels[group], row["users"], *(format_metrics(row["methods"][mode]) for mode in DECODERS),
                         *(f"{100 * gain:+.3f}" for gain in gains)])
    lines += table(["划分", "训练步数", "用户数", *DECODERS, *(f"{mode}−none" for mode in DECODERS[1:])], rows)
    lines += ["## 原始 DeSE 的边权消融", "",
              "`popular` 只用训练商品频率。随后依次加入相邻二值边、相邻计数边、相邻方向权重和最长 16 步的衰减转移。逐步差值为 NDCG@10 百分点与用户配对区间。", ""]
    for split, label in splits.items():
        row = report["splits"][split]["edge_ablation"]
        rows = []
        for i, mode in enumerate(EDGE_STEPS):
            stats = row["methods"][mode]
            delta = format_interval(row["paired"][f"{mode}_minus_{EDGE_STEPS[i - 1]}"]["ndcg@10"]) if i else "—"
            rows.append([mode, format_metrics(stats), " / ".join(map(str, stats["alive"])), delta])
        lines += [f"### {label}", "", *table(["先验", "NDCG@10 / Recall@10", "逐位存活", "相对上一步"], rows)]
    lines += ["完整结果包含 Recall@10 与逐层存活差值的区间、分层指标和归档校验值。 [完整对照](outputs/comparison.json)", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=HERE / "outputs")
    parser.add_argument("--json", type=Path, default=HERE / "outputs/comparison.json")
    parser.add_argument("--markdown", type=Path, default=HERE / "decode_results.md")
    args = parser.parse_args()
    items, users, sequences, _ = load_data()
    models = {name: codebook(name, directory, items) for name, directory in FOLDERS.items()}
    for name in ("dese", "se", "window", "query", "query_shuffled", "rq_control", "reverse", "joint"):
        metadata, _, run = models[name]
        metadata["training"] = verify_training(run, rq_control=name == "rq_control")
    se = models["se"][1]
    for name, fixed in (("reverse", 4), ("joint", 3)):
        codes = models[name][1]
        np.testing.assert_array_equal(codes[:, :fixed], se[:, :fixed])
        np.testing.assert_array_equal(np.unique(codes, axis=0), np.unique(se, axis=0))
    rq_control = models["rq_control"][1]
    np.testing.assert_array_equal(rq_control[:, :4], models["rq"][1])
    if len(np.unique(rq_control, axis=0)) != len(items) or np.count_nonzero(rq_control[:, 4]) != 2:
        raise ValueError("Expected exactly two RQ collision groups resolved by the fifth token")
    _, group, counts = np.unique(models["rq"][1], axis=0, return_inverse=True, return_counts=True)
    collisions = counts[group] > 1
    support_record = read(args.inputs / "cf_only.json")
    results = {"bootstrap": {"unit": "paired user", "samples": BOOTSTRAP_SAMPLES, "seed": BOOTSTRAP_SEED},
               "cf_gain_interaction_interval": "paired standard error for absolute gains, paired delta method for relative gains",
               "codebook_metadata": {name: meta for name, (meta, _, _) in models.items()},
               "rq_collision_groups": int((counts > 1).sum()), "rq_items_in_collision_groups": int(collisions.sum()),
               "splits": {}}
    for split, end in SPLITS.items():
        targets = np.array([s[end] for s in sequences])
        history = np.full((len(users), MAX_HISTORY), -1, dtype=np.int32)
        for destination, seq in zip(history, sequences, strict=True):
            latest = seq[:end][-MAX_HISTORY:]
            destination[:len(latest)] = latest
        results["splits"][split] = analyze_split(args.inputs, split, users, targets, history, items, models, collisions, support_record)
        print(f"Verified and compared {len(users)} {split} users", flush=True)
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.markdown.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.json, results)
    args.markdown.write_text(markdown(results))


if __name__ == "__main__":
    main()
