"""Compare archived Beauty T5 predictions within fixed training-graph strata."""

import argparse
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import numpy as np

from compare import (BOOTSTRAP_SAMPLES, BOOTSTRAP_SEED, FOLDERS, HERE, MAX_HISTORY, PAIRED_METRICS,
                     REFERENCE, SPLITS, Evaluation, codebook, digest, interval, load_data, native_rq,
                     read, read_decoders, verify_tiger, write_json)
from edge_capture import training_counts


OUTPUT = HERE / "outputs"
SAME_DECODER = ("native", "none", "flat")
BASE_PAIRS = (("reverse", "se"), ("joint", "se"), ("joint", "reverse"), ("query", "window"),
              ("query", "query_shuffled"), ("dese", "rq_control"))
RULE_PAIRS = {("reverse", "se"), ("joint", "se")}
RULE_LABELS = {"both": "两者均命中", "left_only": "仅左侧命中", "right_only": "仅 SE 命中",
               "neither": "两者均未命中"}
LABELS = {"all": "全部", "same_day": "同日", "cross_day": "跨日", "same_bucket": "同桶",
          "cross_bucket": "跨桶", "seen_forward": "同向已见", "unseen_forward": "同向未见",
          "reverse_only": "仅反向已见", "unseen_both": "双向未见",
          "native": "原生 TIGER", "none": "目录 T5", "flat": "全程 CF 融合",
          "flat_minus_none": "全程 CF 融合 − 目录 T5"}


@dataclass(frozen=True)
class Contrast:
    left: str
    right: str
    same_decoder: bool = True

    @property
    def key(self):
        if self.same_decoder:
            return f"{self.left}_minus_{self.right}"
        return f"{self.left}_flat_minus_{self.right}_none"

    @property
    def label(self):
        return f"{self.left} − {self.right}"

    def policies(self, split):
        if not self.same_decoder:
            yield "flat_minus_none", "flat", "none"
            return
        for mode in SAME_DECODER:
            if mode != "native" or split == "test":
                yield mode, mode, mode


def contrasts(extra=()):
    pairs = dict.fromkeys((*BASE_PAIRS, *((name, base) for name in extra for base in ("se", "joint")
                                        if name != base)))
    return [*(Contrast(a, b) for a, b in pairs), Contrast("rq", "dese", False),
            Contrast("rq_control", "dese", False)]


def missing_inputs(inputs, name):
    directory = FOLDERS[name]
    run = directory if name == "rq" else directory / "tiger/seed-42"
    paths = [directory / ("items.sem_ids" if name == "rq" else "Beauty.sem_ids"),
             run / "effective-config.json", run / "command-result.json", run / "test-predictions.npz"]
    if name == "rq":
        if paths[2].is_file():
            paths.append(Path(read(paths[2])["checkpoint"]["path"]))
    else:
        paths.append(run / "checkpoints/best.pth")
    paths.extend(inputs / f"{name}-{split}.{suffix}" for split, suffix in product(SPLITS, ("json", "npz")))
    return [str(path) for path in paths if not path.is_file()]


def fixed_se(items):
    path = FOLDERS["se"] / "Beauty.sem_ids"
    table = read(path)
    if set(table) != set(items):
        raise ValueError("The fixed hard-SE codebook differs from the Beauty catalog")
    codes = np.array([table[item] for item in items])
    if (codes.shape != (len(items), 5) or codes.dtype.kind not in "iu" or (codes < 0).any()
            or len(np.unique(codes, axis=0)) != len(items)):
        raise ValueError("Expected a unique five-token hard-SE codebook")
    _, bucket = np.unique(codes[:, :4], axis=0, return_inverse=True)
    return bucket, digest(path)


def intersections(*parts):
    return {"_".join(name for name, _ in groups): np.logical_and.reduce([mask for _, mask in groups])
            for groups in product(*(part.items() for part in parts))}


def collect_groups(partitions, n_users):
    groups = {"all": np.ones(n_users, dtype=bool)}
    for name, part in partitions.items():
        if not (np.sum(list(part.values()), axis=0) == 1).all():
            raise ValueError(f"Invalid diagnostic partition {name}")
        groups.update(part)
    return groups, {name: list(part) for name, part in partitions.items()}


def prepare_split(end, sequences, dates, buckets, counts):
    target = np.array([seq[end] for seq in sequences])
    last = np.array([seq[end - 1] for seq in sequences])
    histories = np.full((len(sequences), MAX_HISTORY), -1, dtype=np.int32)
    for row, seq in zip(histories, sequences, strict=True):
        recent = seq[:end][-MAX_HISTORY:]
        row[:len(recent)] = recent
    tied = np.array([d[end] == d[end - 1] for d in dates])
    same_bucket = buckets[last] == buckets[target]
    seen_forward = np.asarray(counts[last, target]).ravel() > 0
    seen_backward = np.asarray(counts[target, last]).ravel() > 0
    time = {"same_day": tied, "cross_day": ~tied}
    bucket = {"same_bucket": same_bucket, "cross_bucket": ~same_bucket}
    edge = {"seen_forward": seen_forward, "unseen_forward": ~seen_forward}
    detailed_edge = {"seen_forward": seen_forward, "reverse_only": ~seen_forward & seen_backward,
                     "unseen_both": ~seen_forward & ~seen_backward}
    partitions = {"by_day": time, "by_bucket": bucket, "by_forward_edge": edge,
                  "by_bucket_and_forward_edge": intersections(bucket, edge),
                  "by_bucket_and_direction": intersections(bucket, detailed_edge),
                  "by_day_bucket_and_direction": intersections(time, bucket, detailed_edge)}
    groups, partitions = collect_groups(partitions, len(sequences))
    return target, histories, groups, partitions, last


def rule_groups(left_codes, right_codes, last, target, groups):
    def hit(codes):
        source, destination = codes[last], codes[target]
        return (source[:, :4] == destination[:, :4]).all(axis=1) & (source[:, 4] == destination[:, 4] + 1)

    left, right = hit(left_codes), hit(right_codes)
    rule = {"both": left & right, "left_only": left & ~right, "right_only": ~left & right,
            "neither": ~left & ~right}
    days = {name: groups[name] for name in ("same_day", "cross_day")}
    direction = {"seen_forward": groups["seen_forward"],
                 "reverse_only": groups["same_bucket_reverse_only"] | groups["cross_bucket_reverse_only"],
                 "unseen_both": groups["same_bucket_unseen_both"] | groups["cross_bucket_unseen_both"]}
    return collect_groups({"by_rule": rule, "by_rule_and_day": intersections(rule, days),
                           "by_rule_and_direction": intersections(rule, direction)}, len(target))


def paired_groups(left, right, groups, partitions):
    n_users = len(groups["all"])
    results = {}
    for name, keep in groups.items():
        n_group = int(keep.sum())
        share = n_group / n_users
        row = {}
        for metric in PAIRED_METRICS:
            a, b = left.rows[metric][keep], right.rows[metric][keep]
            if not n_group:
                row[metric] = {"left": None, "right": None, "delta": None, "ci95": None,
                               "contribution": 0.0, "contribution_ci95": None}
                continue
            estimate = interval(a, b)
            row[metric] = {"left": float(a.mean()), "right": float(b.mean()), **estimate,
                           "contribution": share * estimate["delta"],
                           "contribution_ci95": [share * bound for bound in estimate["ci95"]]}
        results[name] = row
    for metric in PAIRED_METRICS:
        for group_names in partitions.values():
            total = sum(results[name][metric]["contribution"] for name in group_names)
            np.testing.assert_allclose(total, results["all"][metric]["delta"], rtol=0, atol=1e-12)
    return results


def group_sizes(groups):
    return {name: {"users": int(mask.sum()), "share": float(mask.mean())} for name, mask in groups.items()}


def evaluate(inputs, split, users, items, models, prior, plan, target, histories, groups, partitions, last):
    source, evaluations = {}, {}
    for name, (metadata, codes, run) in models.items():
        evaluations[name], decoded_sha = read_decoders(inputs, name, split, users, target, histories, metadata, prior)
        source[name] = {"directory_decodes_sha256": decoded_sha}
        if split == "test":
            if name == "rq":
                n_user_tokens = read(run / "effective-config.json")["n_user_tokens"]
                rows = native_rq(run, codes, metadata["allocated_sid_widths"], n_user_tokens, users, target, items)
            else:
                rows, _ = verify_tiger(FOLDERS[name], items, users, target)
            evaluations[name]["native"] = Evaluation(rows)
            source[name]["native_predictions_sha256"] = digest(run / "test-predictions.npz")
    comparisons = {}
    for contrast in plan:
        record = {"left": contrast.left, "right": contrast.right, "label": contrast.label, "decoders": {}}
        if (contrast.left, contrast.right) in RULE_PAIRS:
            rule_masks, rule_partitions = rule_groups(models[contrast.left][1], models[contrast.right][1],
                                                      last, target, groups)
            record["minus_one_rule"] = {"groups": group_sizes(rule_masks), "partitions": rule_partitions}
        for name, left_mode, right_mode in contrast.policies(split):
            a, b = evaluations[contrast.left][left_mode], evaluations[contrast.right][right_mode]
            result = {"left_decoder": left_mode, "right_decoder": right_mode,
                      "groups": paired_groups(a, b, groups, partitions)}
            if "minus_one_rule" in record:
                result["minus_one_rule"] = paired_groups(a, b, rule_masks, rule_partitions)
            record["decoders"][name] = result
        comparisons[contrast.key] = record
        print(f"{split}: {contrast.key}", flush=True)
    return {"users": len(users), "archives": source, "partitions": partitions,
            "groups": group_sizes(groups), "contrasts": comparisons}


def table(headings, rows):
    def line(columns):
        return "| " + " | ".join(columns) + " |"

    return [line(headings), line(["---"] * len(headings)), *(line(row) for row in rows), ""]


def render_delta(row, *, contribution=False):
    key = "contribution" if contribution else "delta"
    interval_key = "contribution_ci95" if contribution else "ci95"
    bounds = row[interval_key]
    if bounds is None:
        return "—"
    lower, upper = bounds
    return f"{row[key] * 100:+.3f} [{lower * 100:+.3f}, {upper * 100:+.3f}]"


def render_split(report):
    sizes = report["groups"]
    yield "同向已见指最近一件商品到真值的有向相邻对在训练段出现。硬 SE 的前四位决定同桶。"
    yield ""
    headers = ["码本差", "解码", "全量 NDCG@10", *(f"{LABELS[g]}（{sizes[g]['users']:,} 人）"
                                                   for g in report["partitions"]["by_day"])]
    rows = []
    for contrast in report["contrasts"].values():
        for mode, result in contrast["decoders"].items():
            metrics = result["groups"]
            total = metrics["all"]["ndcg@10"]
            rows.append([contrast["label"], LABELS[mode], f"{total['left'] * 100:.3f}% / {total['right'] * 100:.3f}%",
                         *(render_delta(metrics[g]["ndcg@10"]) for g in report["partitions"]["by_day"])])
    yield from table(headers, rows)
    yield "下表为各组对全体 NDCG@10 差值的贡献，单位为百分点。每个解码对照的两种分组分别加总为全体差值。"
    yield ""
    for partition in ("by_day", "by_bucket_and_forward_edge"):
        labels = report["partitions"][partition]
        names = {f"{b}_{e}": f"{LABELS[b]} · {LABELS[e]}" for b, e in product(("same_bucket", "cross_bucket"),
                                                                               ("seen_forward", "unseen_forward"))}
        headers = ["码本差", "解码", "全体差值", *(f"{names.get(g, LABELS.get(g))}（{sizes[g]['users']:,} 人）"
                                                  for g in labels)]
        rows = []
        for contrast in report["contrasts"].values():
            for mode, result in contrast["decoders"].items():
                metrics = result["groups"]
                rows.append([contrast["label"], LABELS[mode], render_delta(metrics["all"]["ndcg@10"]),
                             *(render_delta(metrics[g]["ndcg@10"], contribution=True) for g in labels)])
        yield from table(headers, rows)


def render_rule(report):
    rows = []
    for contrast in report["contrasts"].values():
        rule = contrast.get("minus_one_rule")
        if rule is None:
            continue
        for name in rule["partitions"]["by_rule"]:
            contributions = [render_delta(contrast["decoders"][mode]["minus_one_rule"][name]["ndcg@10"],
                                          contribution=True) for mode in SAME_DECODER]
            rows.append([contrast["label"], RULE_LABELS[name], f"{rule['groups'][name]['users']:,}", *contributions])
    if rows:
        yield "### 末位减一规则与测试差值"
        yield ""
        yield "在每个码本中分别判断前件与目标是否同四位桶且目标末位比前件小 1。各列为对全体测试 NDCG@10 差值的贡献及 95% 区间，单位为百分点。"
        yield ""
        yield from table(["码本差", "规则分组", "人数", *(LABELS[mode] for mode in SAME_DECODER)], rows)


def markdown(report):
    lines = ["# Beauty 四卡 TIGER 的码本迁移", "",
             "同一验证或测试切分的每个用户参与每个已完成对照。原生 TIGER 读取测试归档。目录 T5 使用目录约束和历史过滤，全程 CF 融合在搜索和最后排序都计入协同先验。历史 RQ 为四位码、单卡训练，其余主对照为五位码、四卡训练。", "",
             "表中全量 NDCG@10 按对照左侧 / 右侧给出。各组差值与 95% 用户配对 bootstrap 区间以百分点计。贡献是组内差值乘该组占全部用户的比例，区间按同一固定组比例缩放。区间针对固定模型和用户，未作多重比较校正。", "",
             "日期分组依据最后一件历史商品与真值的记录日。Beauty 同日记录含 ASIN 排序。按用户留二允许其他用户训练段的事件晚于当前查询日。商品真值用于事后分组。", ""]
    if report["available_only"]:
        lines.extend(["本次使用已有归档生成报告。", ""])
    if report["skipped_contrasts"]:
        lines.extend(["缺少归档的对照包括 " + "、".join(report["skipped_contrasts"]) + "。", ""])
    for split, data in report["splits"].items():
        title = "验证" if split == "val" else "测试"
        lines.extend([f"## {title}（{data['users']:,} 人）", "", *render_split(data)])
        if split == "test":
            lines.extend(render_rule(data))
    lines.extend(["同向未见可在完整统计中进一步拆成仅反向已见与双向均未见。文件包含日期、桶和方向的交叉分组及 Recall@10。 [完整统计](outputs/transfer_t5.json)", "",
                  "从本目录执行以下命令复算。", "", "~~~bash",
                  "source ../../RecModel-Analysis/paper/GrIS/reproduce/env.sh",
                  '"$GRIS_PYTHON" -B transfer_t5.py', "~~~", "",
                  '追加 `--extra NAME` 可把新码本分别与硬 SE 和 joint 比较。归档陆续完成时可用 `--available` 核验已有对照。', ""])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=OUTPUT)
    parser.add_argument("--json", type=Path, default=OUTPUT / "transfer_t5.json")
    parser.add_argument("--markdown", type=Path, default=HERE / "transfer_t5.md")
    parser.add_argument("--available", action="store_true", help="Evaluate only contrasts with both split archives")
    parser.add_argument("--extra", choices=FOLDERS, action="append", default=[], help="Compare a codebook to se and joint")
    args = parser.parse_args()
    requested = contrasts(args.extra)
    candidates = dict.fromkeys(name for contrast in requested for name in (contrast.left, contrast.right))
    missing = {name: absent for name in candidates if (absent := missing_inputs(args.inputs, name))}
    if missing and not args.available:
        parser.error("Missing archives. Wait for these runs or pass --available:\n"
                     + "\n".join(f"{name}: {', '.join(paths)}" for name, paths in missing.items()))
    plan = [contrast for contrast in requested if contrast.left not in missing and contrast.right not in missing]
    if not plan:
        parser.error("No complete contrast for both validation and test")
    names = dict.fromkeys(name for contrast in plan for name in (contrast.left, contrast.right))
    items, users, sequences, dates = load_data()
    buckets, se_sha = fixed_se(items)
    split_info = read(REFERENCE / "training.json")["split"]
    counts = training_counts(sequences, len(items), split_info)
    prior = read(args.inputs / "cf_only.json")
    prior = {"params": prior["prior_parameters"], "weight": prior["rank_fusion_t5_weight"]}
    models = {name: codebook(name, FOLDERS[name], items) for name in names}
    report = {"available_only": args.available, "extra": args.extra,
              "skipped_contrasts": [contrast.key for contrast in requested if contrast not in plan],
              "missing_archives": missing, "hard_se_sha256": se_sha, "training_split": split_info,
              "bootstrap": {"unit": "paired user", "samples": BOOTSTRAP_SAMPLES, "seed": BOOTSTRAP_SEED},
              "prior": prior, "catalog": {name: metadata for name, (metadata, _, _) in models.items()},
              "definitions": {"same_bucket": "The preceding item and target share the first four hard-SE digits",
                              "minus_one_rule": "Within each compared codebook, the preceding item and target share "
                                                "the first four digits and the target fifth digit is one less",
                              "seen_forward": "The preceding item to target appears consecutively in a training prefix",
                              "reverse_only": "Only the reverse of that edge appears consecutively in training",
                              "unseen_both": "Neither directed adjacent edge appears in training",
                              "same_day": "The preceding item and target share the recorded UTC day",
                              "contribution": "Within-group paired mean difference multiplied by the group user share",
                              "contribution_ci95": "Within-group interval scaled by the observed share treated as fixed",
                              "units": "All metrics, differences and contributions are fractions"},
              "splits": {}}
    for split, end in SPLITS.items():
        rows = prepare_split(end, sequences, dates, buckets, counts)
        report["splits"][split] = evaluate(args.inputs, split, users, items, models, prior, plan, *rows)
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.markdown.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.json, report)
    args.markdown.write_text(markdown(report), encoding="utf-8")


if __name__ == "__main__":
    main()
