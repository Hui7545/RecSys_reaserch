"""Test a common cross-bucket reader with frozen SID assignments."""

import argparse
import os
import sys
from pathlib import Path

os.environ['CUDA_VISIBLE_DEVICES'] = ''

import numpy as np

STUDY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(STUDY))
from cross.build import (BASE, OUTPUT, RANK, ROLES, ROUNDS, SEED, Transition, bucket_prior,
                         build_training_graph, catalog, cross_events, digest, event_counts, load_data, read,
                         validate, write_json)
from cross.report import groups, holdout_obs, paired

BOOKS = ('se', 'reverse', 'protected', 'unprotected', 'rewired', 'source_blind')
GROUPS = ('cross_bucket', 'cross_bucket_same_day', 'cross_bucket_later_day', 'cross_bucket_seen_forward',
          'cross_bucket_later_day_unseen_either_direction', 'cross_bucket_later_day_no_recent_adjacent_edge')
METRICS = ('bucket_nll_bits', 'leaf_nll_bits', 'joint_nll_bits', 'bucket_hit20', 'leaf_hit1')


def ranks(scores, targets):
    label_scores = scores[np.arange(len(targets)), targets][:, None]
    ahead = (scores > label_scores) | ((scores == label_scores) & (np.arange(scores.shape[1]) < targets[:, None]))
    return 1 + ahead.sum(axis=1)


def evaluate(model, observed, codes, sizes, keep):
    src_item, dst_item = observed.left[keep], observed.right[keep]
    src, k_src = codes[src_item, 3:].T
    dst, k_dst = codes[dst_item, 3:].T
    if (src == dst).any():
        raise ValueError('The diagnostic reader is conditional on a cross-bucket move')
    scores = model.scores()
    prior = model.prior
    log_prior = np.log(prior, out=np.full_like(prior, -np.inf), where=prior > 0)
    bucket_nll = (scores.bucket_logz[src, k_src] - log_prior[src, dst] - scores.bucket[k_src, dst]) / np.log(2)
    leaf_nll = (scores.leaf_logz[k_src, sizes[dst] - 1] - scores.leaf[k_src, k_dst]) / np.log(2)
    bucket_hit = np.empty(len(src), dtype=bool)
    leaf_hit = np.empty_like(bucket_hit)
    for start in range(0, len(src), 256):
        rows = slice(start, start + 256)
        bucket_hit[rows] = ranks(log_prior[src[rows]] + scores.bucket[k_src[rows]], dst[rows]) <= 20
        leaf_logits = scores.leaf[k_src[rows]]
        legal = np.arange(leaf_logits.shape[1]) < sizes[dst[rows], None]
        leaf_hit[rows] = ranks(np.where(legal, leaf_logits, -np.inf), k_dst[rows]) == 1
    return np.stack((bucket_nll, leaf_nll, bucket_nll + leaf_nll, bucket_hit, leaf_hit))


def summary(predictions, masks):
    result = {}
    n_queries = len(masks['all'])
    for name in GROUPS:
        subset = masks[name][masks['cross_bucket']]
        row = {'users': int(subset.sum()), 'codebooks': {}}
        for book in BOOKS:
            low = predictions[book][RANK][:, subset]
            blind = predictions[book][0][:, subset]
            row['codebooks'][book] = {mode: dict(zip(METRICS, values.mean(axis=1).tolist(), strict=True))
                                      for mode, values in (('rank4', low), ('rank0', blind))}
            row['codebooks'][book]['rank4_minus_rank0'] = {
                key: paired(diff[None, :], n_queries) for key, diff in zip(METRICS, low - blind, strict=True)}
        ref_pairs = (('protected', 'se'), ('protected', 'reverse'), ('protected', 'rewired'),
                     ('protected', 'source_blind'), ('unprotected', 'protected'))
        row['rank4_pairs'] = {}
        for left, right in ref_pairs:
            diff = (predictions[left][RANK] - predictions[right][RANK])[:, subset]
            row['rank4_pairs'][f'{left}_minus_{right}'] = {
                key: paired(delta[None, :], n_queries) for key, delta in zip(METRICS, diff, strict=True)}
        result[name] = row
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    output = parser.parse_args().output
    design_path = output / 'design.json'
    design = read(design_path)
    paths = {'se': BASE / 'Beauty.sem_ids', 'reverse': ROLES / 'reverse/Beauty.sem_ids',
             **{name: output / name / 'Beauty.sem_ids' for name in BOOKS[2:]}}
    hashes = {'se': design['initial_sha256'], 'reverse': design['reverse_sha256'],
              **{name: data['sha256'] for name, data in design['books'].items()}}
    if any(digest(path) != hashes[name] for name, path in paths.items()):
        raise ValueError('A frozen reader input differs from the design record')
    items, users, sequences, days = load_data()
    base = catalog(paths['se'], items)
    bucket = base[:, 3]
    sizes = np.bincount(bucket)
    graph, split, directed = build_training_graph(dict(zip(users, sequences, strict=True)), len(items),
                                                  return_directed=True)
    if split != design['split']:
        raise ValueError('The reader and the codebook use different training splits')
    source, target, tied = cross_events(sequences, days, bucket)
    events = event_counts(source, target, tied, len(items))
    prior = bucket_prior(events, bucket)
    observed = {name: holdout_obs(sequences, days, end) for name, end in (('validation', -2), ('test', -1))}
    masks = {name: groups(rows, base, directed, graph) for name, rows in observed.items()}
    predictions = {name: {} for name in observed}
    training = {}
    for name in BOOKS:
        codes = catalog(paths[name], items)
        validate(codes, base)
        training[name] = {}
        for book_scores in predictions.values():
            book_scores[name] = {}
        for rank in (0, RANK):
            model = Transition(rank, prior, np.random.default_rng(SEED))
            fit = [model.fit(events, bucket, sizes, codes[:, 4]) for _ in range(ROUNDS + 1)]
            training[name][str(rank)] = {'fits': fit, **model.losses(events, bucket, sizes, codes[:, 4])}
            for part, rows in observed.items():
                predictions[part][name][rank] = evaluate(model, rows, codes, sizes, masks[part]['cross_bucket'])
        print(f'{name}: rank 4 and rank 0 reader fits done', flush=True)
    result = {'design_sha256': digest(design_path), 'readers': [0, RANK], 'fit_blocks': ROUNDS + 1,
              'normalization': 'All other legal buckets and all legal leaves, no older-history item mask',
              'diagnostic_input': 'Last history item SID; conditional on a move outside its fixed SE bucket',
              'ci95_users': 'Normal paired-user approximation with frozen codebooks and one fixed reader initialization',
              'training': training, **{part: summary(values, masks[part]) for part, values in predictions.items()}}
    path = output / 'reader.json'
    write_json(path, result)
    print(path)


if __name__ == '__main__':
    main()
