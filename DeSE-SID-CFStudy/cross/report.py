"""Audit the cross-bucket codebooks and pair their archived Beauty CPU probes."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
OUTPUT = HERE / "outputs/Beauty"
ROLES = STUDY / "roles/outputs/Beauty"
CHAINS = STUDY / "chains/outputs/Beauty"
sys.path[:0] = [str(STUDY), str(STUDY / "roles")]

from cross.build import BASE, CACHE, WIDTHS, build_training_graph, catalog, digest, entropy, load_data, read, validate, write_json
from roles.report import all_recent_unseen, holdout_obs, paired, valid_source


SPLITS = {"validation": -2, "test": -1}
NEW_BOOKS = ("protected", "unprotected", "rewired", "source_blind")
BOOKS = ("se", "reverse", "joint", *NEW_BOOKS)
MEASURES = ("ndcg10", "bucket_hit20", "leaf_hit1", "leaf_nll_bits", "prefix_nll_bits", "joint_nll_bits")
PAIRS = (("reverse", "se"),
         *tuple((a, b) for a in ("joint", *NEW_BOOKS) for b in ("se", "reverse")),
         *tuple(("protected", b) for b in ("unprotected", "rewired", "source_blind", "joint")))
TRANSFER = ("later_day_unseen_either_direction", "cross_bucket_later_day_unseen_either_direction")


def groups(observed, se, directed, undirected):
    left, right, tied_day, histories = observed
    bucket = se[:, 3]
    same = bucket[left] == bucket[right]
    all_users = np.ones(len(right), dtype=bool)
    forward = np.asarray(directed[left, right]).ravel() > 0
    backward = np.asarray(directed[right, left]).ravel() > 0
    direction = {"seen_forward": forward, "seen_reverse_only": ~forward & backward,
                 "unseen_either_direction": ~(forward | backward)}
    days = {"same_day": tied_day, "later_day": ~tied_day}
    no_recent = all_recent_unseen(histories, right, undirected)
    if (no_recent & ~direction["unseen_either_direction"]).any():
        raise ValueError("The recent-history edge check omits the last item")

    result = {"all": all_users, "same_bucket": same, "cross_bucket": ~same}
    for group, mask in list(result.items()):
        prefix = "" if group == "all" else group + "_"
        result.update({prefix + key: mask & subset for key, subset in direction.items()})
        result[prefix + "no_recent_adjacent_edge"] = mask & no_recent
        for date, date_mask in days.items():
            dated = mask & date_mask
            result[prefix + date] = dated
            result[prefix + date + "_no_recent_adjacent_edge"] = dated & no_recent
            for key, subset in direction.items():
                result[prefix + date + "_" + key] = dated & subset
    return result


def load_books(output, design, archive, items, graph):
    if set(design["books"]) != set(NEW_BOOKS):
        raise ValueError("Expected the four newly generated codebooks in design.json")
    reverse_design = read(ROLES / "design.json")
    chain_design = read(CHAINS / "design.json")
    base_path = BASE / "Beauty.sem_ids"
    base_sha = digest(base_path)
    if base_sha != design["initial_sha256"] or base_sha != chain_design["source_sid_sha256"]["se"]:
        raise ValueError("The experiments use different hard-SE seed codebooks")
    if any(design["data_sha256"].get(name) != sha for old in (reverse_design, chain_design)
           for name, sha in old["data_sha256"].items()):
        raise ValueError("The archived comparison codebooks use different Beauty inputs")
    se = catalog(base_path, items)
    validate(se, se)
    allowed = np.unique(se, axis=0)
    cold = graph.getnnz(axis=1) == 0
    joint = chain_design["results"]["joint"]
    paths = {"se": base_path, "reverse": ROLES / "reverse/Beauty.sem_ids", "joint": CHAINS / "joint/Beauty.sem_ids",
             **{name: output / name / "Beauty.sem_ids" for name in NEW_BOOKS}}
    checksums = {"se": base_sha, "reverse": reverse_design["books"]["reverse"]["sha256"],
                 "joint": joint["codebook_sha256"], **{name: design["books"][name]["sha256"] for name in NEW_BOOKS}}
    result = {}
    for name, path in paths.items():
        table = se if name == "se" else catalog(path, items)
        checksum = digest(path)
        if checksum != checksums[name] or checksum != archive["codebooks"][name]["sha256"]:
            raise ValueError(f"The codebook hash differs from the design or probe: {path}")
        if name == "joint":
            np.testing.assert_array_equal(table[:, :3], se[:, :3])
            np.testing.assert_array_equal(np.unique(table, axis=0), allowed)
            np.testing.assert_array_equal(table[cold], se[cold])
            expected_entropy = joint["entropy_bits"]
        else:
            validate(table, se)
            expected_entropy = design["entropy_bits"]
        bits = entropy(table[:, :4], graph)
        np.testing.assert_allclose(bits, expected_entropy, rtol=0, atol=1e-12)
        result[name] = {"sha256": checksum, "entropy_bits": bits,
                        "changed_buckets": int((table[:, 3] != se[:, 3]).sum()),
                        "changed_leaves": int((table[:, 4] != se[:, 4]).sum()),
                        "changed_cold_sids": int(np.any(table[cold] != se[cold], axis=1).sum())}
        if name in NEW_BOOKS:
            np.testing.assert_array_equal(table[cold], se[cold])
            if result[name]["changed_leaves"] != design["books"][name]["changed_items"]:
                raise ValueError(f"The exported final-token changes differ from the design: {path}")
    return se, result


def predictions(directory, archive, split, users, targets):
    protocol = archive["protocol"]
    scores = {}
    for name in BOOKS:
        record = archive["codebooks"][name]
        cache = {"codebook_sha256": record["sha256"], "protocol": protocol}
        seed_scores = []
        for seed in protocol["seeds"]:
            path = directory / record["user_results"][str(seed)][split]
            run = read(path.with_name("run.json"))
            if run["seed"] != seed or run["cache_key"] != cache or run["training_steps"] != 1300:
                raise ValueError(f"Probe run differs from the common CPU protocol: {path}")
            with np.load(path, allow_pickle=False) as data:
                np.testing.assert_array_equal(data["user"], users)
                np.testing.assert_array_equal(data["target_item"], targets)
                rank = data["rank"].astype(np.float64)
                bucket_rank, leaf_rank = data["bucket_rank"], data["leaf_rank"]
                if any(row.shape != targets.shape or (row < 1).any() for row in (rank, bucket_rank, leaf_rank)):
                    raise ValueError(f"Invalid archived probe ranks: {path}")
                ndcg = np.where(rank <= 10, 1 / np.log2(rank + 1), 0)
                np.testing.assert_array_equal(data["ndcg10"], ndcg)
                np.testing.assert_array_equal(data["prefix_hit10"], bucket_rank <= 10)
                np.testing.assert_array_equal(data["leaf_hit1"], leaf_rank == 1)
                leaf, prefix, joint = (data[key] for key in MEASURES[3:])
                np.testing.assert_allclose(joint, leaf + prefix, rtol=0, atol=1e-5)
                by_user = np.stack((ndcg, bucket_rank <= 20, leaf_rank == 1, leaf, prefix, joint))
                if not np.isfinite(by_user).all():
                    raise ValueError(f"The probe contains nonfinite values: {path}")
                seed_scores.append(by_user)
            aggregate = archive[split][name]["by_seed"][str(seed)]
            recorded = [aggregate[key] for key in MEASURES if key != "bucket_hit20"]
            np.testing.assert_allclose(by_user[[0, 2, 3, 4, 5]].mean(axis=1), recorded, rtol=0, atol=1e-12)
        scores[name] = np.stack(seed_scores)
    return scores


def audit_reference(scores, archive, split, users):
    reference = archive["reference"]
    for name, values in scores.items():
        if name == reference:
            continue
        for i, measure in enumerate(MEASURES):
            if measure == "bucket_hit20":
                continue
            recorded = archive[split][name]["paired_vs_reference"][measure]
            observed = paired(values[:, i] - scores[reference][:, i], len(users))
            np.testing.assert_allclose([observed["difference"], *observed["ci95_users"]],
                                       [recorded["delta"], *recorded["ci95_users"]], rtol=0, atol=1e-12)


def summarize(scores, masks):
    output = {}
    for group, mask in masks.items():
        if not mask.any():
            continue
        rows = {name: values[:, :, mask] for name, values in scores.items()}
        output[group] = {
            "users": int(mask.sum()), "share": float(mask.mean()),
            "codebooks": {name: {key: {"mean": float(values[:, i].mean()), "by_seed": values[:, i].mean(axis=1).tolist()}
                                  for i, key in enumerate(MEASURES)} for name, values in rows.items()},
            "pairs": {f"{a}_minus_{b}": {key: paired(rows[a][:, i] - rows[b][:, i], len(mask))
                                         for i, key in enumerate(MEASURES)} for a, b in PAIRS},
        }
    for subgroup in ("all", TRANSFER[0], "later_day_no_recent_adjacent_edge"):
        if subgroup not in output:
            continue
        suffix = "" if subgroup == "all" else "_" + subgroup
        partition = ("same_bucket" + suffix, "cross_bucket" + suffix)
        for pair_name, measures in output[subgroup]["pairs"].items():
            for key, value in measures.items():
                contribution = sum(output[group]["pairs"][pair_name][key]["weighted_contribution_to_all"]
                                   for group in partition if group in output)
                np.testing.assert_allclose(contribution, value["weighted_contribution_to_all"], rtol=0, atol=1e-12)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT, help="Beauty directory containing design.json and probe/")
    output = parser.parse_args().output
    design_path, probe_path = output / "design.json", output / "probe/metrics.json"
    design, archive = read(design_path), read(probe_path)
    protocol = archive["protocol"]
    if (set(archive["codebooks"]) != set(BOOKS) or archive["reference"] not in BOOKS
            or protocol["device"] != "cpu" or protocol["seeds"] != [42, 43, 44]
            or protocol["epochs"] != 5 or protocol["widths"] != WIDTHS or protocol["max_history"] != 20
            or protocol["code_sha256"] != digest(STUDY / "prefix/probe.py")):
        raise ValueError("Expected the seven codebooks under the fixed CPU SID-GRU protocol")
    if not valid_source(design) or any(digest(CACHE / name) != sha for name, sha in protocol["data_sha256"].items()):
        raise ValueError("Beauty split caches have changed since codebook generation or probe evaluation")
    items, users, sequences, days = load_data()
    graph, split, directed = build_training_graph(dict(zip(users, sequences, strict=True)), len(items), return_directed=True)
    if (split != design["split"] or protocol["train_examples"] != split["train_adjacent_pairs"]
            or protocol["validation_queries"] != len(users) or protocol["test_queries"] != len(users)
            or protocol["items"] != len(items)
            or protocol["user_order_sha256"] != hashlib.sha256(json.dumps(users).encode()).hexdigest()):
        raise ValueError("The codebooks and probes use different Beauty user or item splits")
    se, books = load_books(output, design, archive, items, graph)
    result = {"protocol": protocol, "codebook_audit": books, "design_sha256": digest(design_path),
              "probe_sha256": digest(probe_path), "transfer_groups": list(TRANSFER),
              "no_recent_edge_group": "later_day_no_recent_adjacent_edge",
              "groups_based_on": "original SE fourth digit, dates, and both directions of leave-two-out training adjacency",
              "units": "NDCG and hits are fractions, NLL is in bits, contribution uses full split denominator",
              "ci95_users": "Normal paired-user interval after averaging each user's differences over three fixed seeds"}
    for name, end in SPLITS.items():
        observed = holdout_obs(sequences, days, end)
        scores = predictions(output / "probe", archive, name, users, observed.right)
        audit_reference(scores, archive, name, users)
        result[name] = summarize(scores, groups(observed, se, directed, graph))
    path = output / "paired.json"
    write_json(path, result)
    print(path)


if __name__ == "__main__":
    main()
