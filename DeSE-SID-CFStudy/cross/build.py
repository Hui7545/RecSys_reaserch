"""Fit directed, shared transition roles in the existing Beauty SID slots."""

import argparse
import json
import os
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path

os.environ['CUDA_VISIBLE_DEVICES'] = ''

import numpy as np
from scipy.optimize import linear_sum_assignment, minimize

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
OUTPUT = HERE / 'outputs/Beauty'
sys.path.insert(0, str(STUDY))
from roles.build import (BASE, CACHE, OUTPUT as ROLES, SE_ARCHIVE, WIDTHS, build_training_graph,
                         catalog, digest, entropy, export_sids, load_data, processed_dir, read,
                         validate, write_json)

CHAINS = STUDY / 'chains/outputs/Beauty'
ARCHIVES = {'se': (BASE, SE_ARCHIVE), 'reverse': (ROLES / 'reverse', ROLES / 'probe'),
            'joint': (CHAINS / 'joint', CHAINS / 'probe')}
RANK = 4
SEED = 42
ROUNDS = 4
FIT_STEPS = 35
PRIOR_MASS = 50.0
SAME_DAY_WEIGHT = 0.5
RIDGE = 0.0003
STRONG_MIN = 2
N_BUCKETS, N_LEAVES = WIDTHS[-2:]
SETTINGS = {'seed': SEED, 'rank': RANK, 'sweeps': ROUNDS, 'lbfgs_maxiter': FIT_STEPS,
            'bucket_prior_mass': PRIOR_MASS, 'same_day_weight': SAME_DAY_WEIGHT,
            'ridge': RIDGE, 'strong_reverse_min_events': STRONG_MIN}


@dataclass
class Events:
    source: np.ndarray
    target: np.ndarray
    weight: np.ndarray

    def total(self):
        return float(self.weight.sum())


def cross_events(sequences, days, buckets):
    source = np.concatenate([seq[:-3] for seq in sequences])
    target = np.concatenate([seq[1:-2] for seq in sequences])
    tied = np.concatenate([day[:-3] == day[1:-2] for day in days])
    cross = buckets[source] != buckets[target]
    return source[cross], target[cross], tied[cross]


def event_counts(source, target, tied, n_items):
    keys, index = np.unique(source.astype(np.int64) * n_items + target, return_inverse=True)
    weights = np.bincount(index, weights=np.where(tied, SAME_DAY_WEIGHT, 1.0))
    return Events(keys // n_items, keys % n_items, weights)


def shuffle_endpoint(endpoint, tied, buckets, rng):
    group = 2 * buckets[endpoint] + tied
    order = np.argsort(group, kind='stable')
    bounds = np.r_[0, np.flatnonzero(np.diff(group[order])) + 1, len(endpoint)]
    permuted = endpoint.copy()
    for start, stop in zip(bounds[:-1], bounds[1:], strict=True):
        rows = order[start:stop]
        permuted[rows] = rng.permutation(endpoint[rows])
    np.testing.assert_array_equal(buckets[endpoint], buckets[permuted])
    for mark in (False, True):
        np.testing.assert_array_equal(np.bincount(endpoint[tied == mark], minlength=len(buckets)),
                                      np.bincount(permuted[tied == mark], minlength=len(buckets)))
    return permuted


def bucket_prior(events, buckets):
    source, target = buckets[events.source], buckets[events.target]
    counts = np.bincount(source * N_BUCKETS + target, weights=events.weight,
                         minlength=N_BUCKETS**2).reshape(N_BUCKETS, N_BUCKETS)
    target_popularity = counts.sum(axis=0) + 1.0
    backoff = np.broadcast_to(target_popularity, counts.shape).copy()
    np.fill_diagonal(backoff, 0.0)
    backoff /= backoff.sum(axis=1, keepdims=True)
    smoothed = counts + PRIOR_MASS * backoff
    return smoothed / smoothed.sum(axis=1, keepdims=True)


@dataclass
class Scores:
    bucket: np.ndarray
    leaf: np.ndarray
    bucket_logz: np.ndarray
    leaf_logz: np.ndarray


class Transition:
    def __init__(self, rank, prior, rng):
        self.rank = rank
        self.prior = prior
        self.params = rng.normal(0, 0.10, (2 * N_LEAVES + N_BUCKETS) * rank + N_LEAVES)
        self.params[-N_LEAVES:] = 0.0

    def parts(self, params):
        boundaries = np.array([N_LEAVES, N_LEAVES + N_BUCKETS, 2 * N_LEAVES + N_BUCKETS]) * self.rank
        u, v, w, beta = np.split(params, boundaries)
        return u.reshape(N_LEAVES, self.rank), v.reshape(N_BUCKETS, self.rank), w.reshape(N_LEAVES, self.rank), beta

    def components(self, params):
        u, v, w, beta = self.parts(params)
        bucket = u @ v.T
        leaf = u @ w.T + beta
        bucket_shift = bucket.max(axis=1)
        leaf_shift = leaf.max(axis=1)
        bucket_exp = np.exp(bucket - bucket_shift[:, None])
        leaf_exp = np.exp(leaf - leaf_shift[:, None])
        bucket_z = self.prior @ bucket_exp.T
        leaf_z = np.cumsum(leaf_exp, axis=1)
        scores = Scores(bucket, leaf, np.log(bucket_z) + bucket_shift,
                        np.log(leaf_z) + leaf_shift[:, None])
        return scores, bucket_exp, bucket_z, leaf_exp, leaf_z

    def scores(self):
        return self.components(self.params)[0]

    def fit(self, events, buckets, sizes, ranks):
        source, target = events.source, events.target
        b_src, b_dst = buckets[source], buckets[target]
        k_src, k_dst, n_dst = ranks[source], ranks[target], sizes[b_dst] - 1
        weights = events.weight / events.total()
        source_hist = np.bincount(b_src * N_LEAVES + k_src, weights=weights,
                                  minlength=N_BUCKETS * N_LEAVES).reshape(N_BUCKETS, N_LEAVES)
        bucket_targets = np.bincount(k_src * N_BUCKETS + b_dst, weights=weights,
                                     minlength=N_LEAVES * N_BUCKETS).reshape(N_LEAVES, N_BUCKETS)
        leaf_size_hist = np.bincount(k_src * N_LEAVES + n_dst, weights=weights,
                                     minlength=N_LEAVES**2).reshape(N_LEAVES, N_LEAVES)
        leaf_targets = np.bincount(k_src * N_LEAVES + k_dst, weights=weights,
                                    minlength=N_LEAVES**2).reshape(N_LEAVES, N_LEAVES)
        prior_nll = -float(weights @ np.log(self.prior[b_src, b_dst]))

        def objective(params):
            u, v, w, _ = self.parts(params)
            scores, bucket_exp, bucket_z, leaf_exp, leaf_z = self.components(params)
            bucket_loss = (source_hist * scores.bucket_logz).sum() - (bucket_targets * scores.bucket).sum()
            leaf_loss = (leaf_size_hist * scores.leaf_logz).sum() - (leaf_targets * scores.leaf).sum()
            d_bucket = bucket_exp * ((source_hist / bucket_z).T @ self.prior) - bucket_targets
            d_leaf = leaf_exp * np.cumsum((leaf_size_hist / leaf_z)[:, ::-1], axis=1)[:, ::-1] - leaf_targets
            grad = np.concatenate(((d_bucket @ v + d_leaf @ w).ravel(), (d_bucket.T @ u).ravel(),
                                   (d_leaf.T @ u).ravel(), d_leaf.sum(axis=0)))
            loss = prior_nll + bucket_loss + leaf_loss + RIDGE * (params @ params) / 2
            return loss, grad + RIDGE * params

        before = float(objective(self.params)[0])
        result = minimize(objective, self.params, jac=True, method='L-BFGS-B',
                          options={'maxiter': FIT_STEPS, 'ftol': 1e-10, 'gtol': 1e-7})
        if not np.isfinite(result.fun) or result.fun > before + 1e-9:
            raise RuntimeError('Transition fit failed to decrease its objective')
        self.params = result.x
        return {'before': before, 'after': float(result.fun), 'iterations': int(result.nit),
                'converged': bool(result.success), 'status': str(result.message)}

    def losses(self, events, buckets, sizes, ranks):
        scores = self.scores()
        source, target = events.source, events.target
        src, dst = buckets[source], buckets[target]
        left, right = ranks[source], ranks[target]
        bucket = scores.bucket_logz[src, left] - np.log(self.prior[src, dst]) - scores.bucket[left, dst]
        leaf = scores.leaf_logz[left, sizes[dst] - 1] - scores.leaf[left, right]
        bucket_loss, leaf_loss = [float(events.weight @ loss / events.total()) for loss in (bucket, leaf)]
        return {'bucket_nll_nats': bucket_loss, 'leaf_nll_nats': leaf_loss,
                'objective_nats': bucket_loss + leaf_loss + RIDGE * (self.params @ self.params) / 2}


def by_bucket(ids, size):
    order = np.argsort(ids, kind='stable')
    bounds = np.r_[0, np.bincount(ids, minlength=size).cumsum()]
    return [order[a:b] for a, b in zip(bounds[:-1], bounds[1:], strict=True)]


def allocate(events, buckets, sizes, ranks, locked, scores, order):
    source, target = events.source, events.target
    outgoing = by_bucket(buckets[source], N_BUCKETS)
    incoming = by_bucket(buckets[target], N_BUCKETS)
    members = by_bucket(buckets, N_BUCKETS)
    local = np.full(len(ranks), -1, dtype=np.int32)
    changed = 0
    improvement = 0.0
    for bucket in order:
        ids = members[bucket][~locked[members[bucket]]]
        if len(ids) < 2:
            continue
        local[ids] = np.arange(len(ids))
        slots = ranks[ids].copy()
        out = outgoing[bucket][~locked[source[outgoing[bucket]]]]
        inc = incoming[bucket][~locked[target[incoming[bucket]]]]
        dst = buckets[target[out]]
        next_k = ranks[target[out]]
        previous_k = ranks[source[inc]]
        cost = np.zeros((len(ids), len(slots)))
        out_cost = (scores.bucket_logz[bucket, slots] - scores.bucket[np.ix_(slots, dst)].T
                    + scores.leaf_logz[np.ix_(slots, sizes[dst] - 1)].T
                    - scores.leaf[np.ix_(slots, next_k)].T)
        np.add.at(cost, local[source[out]], events.weight[out, None] * out_cost)
        np.add.at(cost, local[target[inc]], -events.weight[inc, None] * scores.leaf[np.ix_(previous_k, slots)])
        rows, cols = linear_sum_assignment(cost)
        gain = float(np.trace(cost) - cost[rows, cols].sum())
        if gain > 1e-10:
            changed += int(np.count_nonzero(rows != cols))
            improvement += gain
            ranks[ids[rows]] = slots[cols]
    return changed, improvement / events.total()


def fit_book(events, prior, buckets, sizes, initial, locked, rank):
    model = Transition(rank, prior, np.random.default_rng(SEED))
    order = np.random.default_rng(SEED + 1)
    ranks = initial.copy()
    history = []
    for step in range(1, ROUNDS + 1):
        fit = model.fit(events, buckets, sizes, ranks)
        before = model.losses(events, buckets, sizes, ranks)
        changed, gain = allocate(events, buckets, sizes, ranks, locked, model.scores(), order.permutation(N_BUCKETS))
        after = model.losses(events, buckets, sizes, ranks)
        np.testing.assert_allclose(fit['after'], before['objective_nats'], rtol=0, atol=1e-10)
        np.testing.assert_allclose(before['objective_nats'] - after['objective_nats'], gain, rtol=0, atol=1e-10)
        np.testing.assert_array_equal(ranks[locked], initial[locked])
        history.append({'sweep': step, 'fit': fit, 'before_assignment': before, 'after_assignment': after,
                        'moved_item_assignments': changed, 'assignment_gain_nats': gain})
        print(f'  sweep {step}/{ROUNDS}: objective {after["objective_nats"]:.5f}, {changed:,} slot moves', flush=True)
    final_fit = model.fit(events, buckets, sizes, ranks)
    return ranks, history, final_fit, model.losses(events, buckets, sizes, ranks)


def stabilize_cold(se, reverse, cold):
    ranks = reverse[:, 4].copy()
    occupants = {(int(b), int(k)): idx for idx, (b, k) in enumerate(reverse[:, 3:])}
    for item in np.flatnonzero(cold):
        bucket, desired = se[item, 3:]
        current = ranks[item]
        holder = occupants[bucket, desired]
        ranks[item], ranks[holder] = desired, current
        occupants[bucket, desired], occupants[bucket, current] = item, holder
    np.testing.assert_array_equal(ranks[cold], se[cold, 4])
    return ranks


def directed_rule(directed, buckets, ranks):
    edges = directed.tocoo()
    intra = buckets[edges.row] == buckets[edges.col]
    match = intra & (ranks[edges.row] == ranks[edges.col] + 1)
    return int(edges.data[match].sum())


def stage_caches(output):
    expected = read(SE_ARCHIVE / 'metrics.json')['protocol']
    if expected['device'] != 'cpu' or expected['code_sha256'] != digest(STUDY / 'prefix/probe.py'):
        raise ValueError('Archived CPU probes do not match the current probe program')
    for name, (book, archive) in ARCHIVES.items():
        manifest = read(archive / 'metrics.json')
        run = manifest['codebooks'][name]
        if manifest['protocol'] != expected or run['sha256'] != digest(book / 'Beauty.sem_ids'):
            raise ValueError(f'Incompatible probe archive: {book}')
        for seed in expected['seeds']:
            paths = [archive / relative for relative in run['user_results'][str(seed)].values()]
            run_json = paths[0].with_name('run.json')
            record = read(run_json)
            if (record['cache_key'] != {'codebook_sha256': run['sha256'], 'protocol': expected}
                    or record['seed'] != seed or record['training_steps'] != 1300):
                raise ValueError(f'Unexpected cache metadata: {run_json}')
            dest = output / 'probe' / name / f'seed-{seed}'
            dest.mkdir(parents=True, exist_ok=True)
            for path in (*paths, run_json):
                shutil.copyfile(path, dest / path.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    args = parser.parse_args()
    items, users, sequences, days = load_data()
    se = catalog(BASE / 'Beauty.sem_ids', items)
    reverse = catalog(ROLES / 'reverse/Beauty.sem_ids', items)
    validate(reverse, se)
    buckets = se[:, 3]
    sizes = np.bincount(buckets, minlength=N_BUCKETS)
    graph, split, directed = build_training_graph(dict(zip(users, sequences, strict=True)), len(items),
                                                  return_directed=True)
    source = read(BASE / 'training.json')
    if source['split'] != split:
        raise ValueError('Training interactions do not match the hard-SE split')
    base_entropy = entropy(se[:, :4], graph)
    cold = graph.getnnz(axis=1) == 0
    initial = stabilize_cold(se, reverse, cold)
    edges = directed.tocoo()
    strong = ((buckets[edges.row] == buckets[edges.col]) & (edges.data >= STRONG_MIN)
              & (reverse[edges.row, 4] == reverse[edges.col, 4] + 1))
    kept = strong & (initial[edges.row] == reverse[edges.row, 4]) & (initial[edges.col] == reverse[edges.col, 4])
    locked = cold.copy()
    locked[edges.row[kept]] = True
    locked[edges.col[kept]] = True
    left, right, tied = cross_events(sequences, days, buckets)
    real = event_counts(left, right, tied, len(items))
    rng = np.random.default_rng(SEED + 2)
    new_left = shuffle_endpoint(left, tied, buckets, rng)
    new_right = shuffle_endpoint(right, tied, buckets, rng)
    shuffled = event_counts(new_left, new_right, tied, len(items))
    prior = bucket_prior(real, buckets)
    np.testing.assert_array_equal(prior, bucket_prior(shuffled, buckets))
    real_keys = real.source * len(items) + real.target
    control_keys = shuffled.source * len(items) + shuffled.target
    _, keep_real, keep_control = np.intersect1d(real_keys, control_keys, assume_unique=True, return_indices=True)
    overlap = float(np.minimum(real.weight[keep_real], shuffled.weight[keep_control]).sum() / real.total())
    provenance = {'initial_sha256': digest(BASE / 'Beauty.sem_ids'),
                  'reverse_sha256': digest(ROLES / 'reverse/Beauty.sem_ids'), 'entropy_bits': base_entropy,
                  'graph_seed': SEED, 'source_sha256': digest(Path(__file__)), 'split': split,
                  'dataset': source['dataset'], 'encoder': source['encoder'], 'settings': SETTINGS,
                  'data_sha256': {path.name: digest(path) for path in (CACHE / 'items.json', CACHE / 'Beauty.inter.json',
                                                                     processed_dir() / 'all_seqs.json',
                                                                     processed_dir() / 'id_mapping.json')}}
    cross = {'events': len(left), 'same_day': int(tied.sum()), 'later_day': int((~tied).sum()),
             'unique_edges': len(real.source), 'weighted_overlap_rewired': overlap,
             'event_endpoint_pair_unchanged_rewired': float(((left == new_left) & (right == new_right)).mean())}
    protection = {'cold_items': int(cold.sum()), 'locked_items_including_cold': int(locked.sum()),
                  'strong_reverse_edges': int(strong.sum()), 'strong_reverse_events': int(edges.data[strong].sum()),
                  'locked_reverse_edges': int(kept.sum()), 'locked_reverse_events': int(edges.data[kept].sum()),
                  'initial_reverse_rule_events': directed_rule(directed, buckets, initial)}
    result = {}
    for name, events, freeze, rank in (('protected', real, locked, RANK), ('unprotected', real, cold, RANK),
                                       ('rewired', shuffled, locked, RANK), ('source_blind', real, locked, 0)):
        print(f'{name}: {len(events.source):,} directed edges, {freeze.sum():,} fixed item slots', flush=True)
        ranks, trace, fit, final = fit_book(events, prior, buckets, sizes, initial, freeze, rank)
        if name != 'unprotected':
            np.testing.assert_array_equal(ranks[edges.row[kept]], ranks[edges.col[kept]] + 1)
        changes = int((ranks != reverse[:, 4]).sum())
        training = {**provenance, 'method': name, 'rank': rank, 'cross': cross, 'protection': protection,
                    'trace': trace, 'final_fit': fit, 'final_objective': final,
                    'changed_items': int((ranks != se[:, 4]).sum()), 'changed_from_reverse': changes,
                    'locked_items': int(freeze.sum()), 'reverse_rule_events': directed_rule(directed, buckets, ranks)}
        directory = args.output / name
        statistics = export_sids(directory, items, list(se[:, :4].T), np.flatnonzero(~cold), training, leaf_ranks=ranks)
        sid_path = directory / 'Beauty.sem_ids'
        codes = catalog(sid_path, items)
        validate(codes, se)
        np.testing.assert_array_equal(codes[:, 4], ranks)
        np.testing.assert_array_equal(codes[cold], se[cold])
        np.testing.assert_allclose(entropy(codes[:, :4], graph), base_entropy, rtol=0, atol=1e-12)
        if statistics['after_leaf']['collision_rate']:
            raise ValueError('Duplicate five-token SID after cross-bucket optimization')
        result[name] = {key: training[key] for key in ('changed_items', 'changed_from_reverse', 'locked_items',
                                                       'reverse_rule_events', 'final_objective')}
        result[name]['sha256'] = digest(sid_path)
    stage_caches(args.output)
    write_json(args.output / 'design.json', {**provenance, 'cross': cross, 'protection': protection, 'books': result})
    print(json.dumps({'cross': cross, 'protection': protection, 'books': result}, indent=2), flush=True)


if __name__ == '__main__':
    main()
