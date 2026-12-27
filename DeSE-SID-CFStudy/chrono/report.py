"""Summarize the calendar experiment and pair differences by test user."""

import json

import numpy as np

from codebooks import NAMES
from data import RELATIONS, digest
from model import save
from run import OUTPUT

METRICS = ("ndcg10", "recall10", "hit10", "ndcg10_all_targets", "recall10_all_targets")
CONTRASTS = (("reverse", "se"), ("joint", "se"), ("rewired", "se"),
             ("joint", "reverse"), ("reverse", "rewired"), ("joint", "rewired"))


def compare(values, base):
    delta = values - base
    per_seed = delta.mean(axis=1)
    per_user = delta.mean(axis=0)
    center = float(per_user.mean())
    radius = float(1.96 * per_user.std(ddof=1) / np.sqrt(len(per_user)))
    return dict(delta=center, user_paired_ci95=[center - radius, center + radius], per_seed=per_seed.tolist())


def main():
    design = json.loads((OUTPUT / "design.json").read_text())
    seeds = design["settings"]["seeds"]
    coverage = design["coverage"]
    with np.load(OUTPUT / "test_design.npz", allow_pickle=False) as file:
        test = dict(file)
    n_users, n_targets = len(test["user"]), len(test["target_item"])
    user_relation, target_relation = test["user_relation"], test["target_relation"]
    owner = test["target_user_row"]
    actual_available = np.bincount(owner, minlength=n_users)
    if n_users != coverage["test_users_eligible"] or n_targets != coverage["test_targets_eligible"]:
        raise ValueError("Test counts disagree with the split audit")
    if ((actual_available < 1) | (actual_available > test["all_targets"])).any():
        raise ValueError("Invalid eligible target counts")
    np.testing.assert_array_equal(np.unique(user_relation), np.arange(len(RELATIONS)))
    np.testing.assert_array_equal(np.unique(target_relation), np.arange(len(RELATIONS)))
    user_groups = {"all": np.ones(n_users, dtype=bool), **{
        label: user_relation == number for number, label in enumerate(RELATIONS)},
        "one_target": actual_available == 1}
    target_groups = {"all": np.ones(n_targets, dtype=bool), **{
        label: target_relation == number for number, label in enumerate(RELATIONS)}}
    per_user, per_target = {}, {}
    for name in NAMES:
        values, ranks = [], []
        path = OUTPUT / name
        if digest(path / "Beauty.sem_ids") != design["books"][name]["sha256"]:
            raise ValueError(f"Codebook changed after training: {name}")
        for seed in seeds:
            directory = path / f"seed-{seed}"
            run_path, data_path = directory / "run.json", directory / "test.npz"
            record = json.loads(run_path.read_text())
            if (record["key"]["codebook_sha256"] != design["books"][name]["sha256"]
                    or record["key"]["data_sha256"] != design["data_sha256"]
                    or record["key"]["settings"] != design["settings"]
                    or record["key"]["coverage"] != coverage or record["key"]["seed"] != seed
                    or digest(data_path) != record["metrics_sha256"]):
                raise ValueError(f"Run metadata or metrics disagree with design: {directory}")
            with np.load(data_path, allow_pickle=False) as file:
                for column in ("user", "first_future_day", "target_item", "target_user_row",
                               "target_relation", "user_relation", "all_targets"):
                    np.testing.assert_array_equal(file[column], test[column])
                np.testing.assert_array_equal(file["available"], actual_available)
                top = file["top10_item"]
                if top.shape != (n_users, 10) or (top < 0).any() or (top >= coverage["catalog_train_known"]).any():
                    raise ValueError("Recommendations must contain ten catalog items per user")
                if (np.diff(np.sort(top, axis=1), axis=1) == 0).any():
                    raise ValueError("Recommendations contain duplicates")
                values.append(np.column_stack([file[column] for column in METRICS]))
                ranks.append(file["target_rank10"])
        per_user[name] = np.stack(values)
        per_target[name] = np.stack(ranks)

    result = dict(seeds=seeds, cutoff=coverage, users={}, targets={}, all_future_users_zero_fallback={})
    for group, mask in user_groups.items():
        entries = {name: {metric: dict(mean=float(values[:, mask, index].mean()),
                                      per_seed=values[:, mask, index].mean(axis=1).tolist())
                          for index, metric in enumerate(METRICS)} for name, values in per_user.items()}
        contrasts = {f"{arm}_vs_{base}": {metric: compare(per_user[arm][:, mask, index], per_user[base][:, mask, index])
                                         for index, metric in enumerate(METRICS)} for arm, base in CONTRASTS}
        result["users"][group] = dict(users=int(mask.sum()), seed_mean=entries, paired=contrasts)

    future_users = coverage["test_users_future_day"]
    for name, values in per_user.items():
        result["all_future_users_zero_fallback"][name] = {
            metric: float(values[:, :, index].sum(axis=1).mean() / future_users)
            for index, metric in enumerate(METRICS) if metric.endswith("_all_targets")}
    for group, mask in target_groups.items():
        result["targets"][group] = dict(targets=int(mask.sum()), books={
            name: dict(hit10=float((ranks[:, mask] > 0).mean()),
                       **{rule: int(test[f"{name}_{rule}"][mask].sum())
                          for rule in ("same_parent", "same_bucket", "minus1", "plus1")})
            for name, ranks in per_target.items()})
    print(json.dumps(result["users"]["all"], indent=2), flush=True)
    save(OUTPUT / "paired.json", result)


if __name__ == "__main__":
    main()
