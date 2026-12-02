"""Run matched ablations of the frozen adaptive reranker on cached chronological queries."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from fit import CITIES, NAMES, SEEDS, fit, load, metric, predict, ranks, reranked, sha, summary, tensors, verify_validation_lock, write


# Fit every control on the same validation period before loading any test cache.
CONTROLS = {
    'linear': {'family': 'linear'},
    'no_history_candidates': {'pool': 'no_history_candidates'},
    'no_discovery_candidates': {'pool': 'no_discovery_candidates'},
    'no_branch_ranks': {'columns': (3, 4, 5, 6)},
    'no_personal_features': {'columns': tuple(range(7, 16)) + (16, 17, 18, 22)},
}


def modify(data, spec):
    x = data['features']
    valid = data['items'] >= 0
    original = valid
    if spec.get('pool') == 'no_history_candidates':
        valid = valid & ((x[:, :, 0] != 0) | (x[:, :, 2] != 0) | (x[:, :, 3] != 0) | (x[:, :, 5] != 0))
    if spec.get('pool') == 'no_discovery_candidates':
        valid = valid & ((x[:, :, 0] != 0) | (x[:, :, 2] != 0) | (x[:, :, 3] != 0) | (x[:, :, 11] != 0))
    assert valid[:, 0].all() and (valid.sum(1) >= 20).all() and np.all(valid <= original)
    index = data['target_index']
    covered = (index >= 0) & valid[np.arange(len(index)), index.clip(min=0)]
    if spec.get('columns'):
        x = x.copy()
        x[:, :, list(spec['columns'])] = 0.0
    return {**data, 'features': x, 'items': np.where(valid, data['items'], -1),
            'target_index': np.where(covered, index, -1)}


def probabilities(data, family, weights):
    prepared = tensors(data)
    idx = np.arange(len(data['user']))
    return np.mean([predict(prepared, idx, family, state) for state in weights], axis=0)


def constrained_scores(data, probs, keep_types):
    joint = np.argsort(-np.where(data['items'] >= 0, probs, -1), axis=1, kind='stable')
    if not keep_types:
        return np.stack([np.r_[0, order[order != 0][:19]] for order in joint])
    visits = data['features'][:, :, 0] != 0
    result = np.zeros((len(joint), 20), dtype=int)
    for i, (order, seen) in enumerate(zip(joint, visits)):
        remaining = order[(order != 0) & (data['items'][i, order] >= 0)]
        for group in (False, True):
            positions = np.flatnonzero(seen[1:20] == group) + 1
            result[i, positions] = remaining[seen[remaining] == group][:len(positions)]
    np.testing.assert_array_equal(np.take_along_axis(visits, result, axis=1), visits[:, :20])
    return result


def confidence(delta):
    rng = np.random.default_rng(20261130)
    draws = [delta[rng.integers(len(delta), size=(100, len(delta)))].mean(1) for _ in range(40)]
    return np.quantile(np.concatenate(draws), [.025, .975]).tolist()


def run(root, output):
    lock = verify_validation_lock(root)
    assert lock['selected'] == 'residual/replace'
    output.mkdir(exist_ok=False, parents=True)
    write(output / 'design.json', {'source_lock_sha256': sha(root / 'validation_lock.json'),
          'control_code_sha256': sha(Path(__file__)), 'trained': CONTROLS,
          'inference_only': ['keep_first', 'fixed_type_allocation'],
          'training_seeds': SEEDS, 'training_period': 'validation', 'selection': 'all planned controls retained'})
    validation = load(root, 'validation')
    for name, spec in CONTROLS.items():
        training = tensors(modify(validation, spec))
        family = spec.get('family', 'residual')
        states = [fit(training, np.arange(len(validation['user'])), family, seed) for seed in SEEDS]
        torch.save(states, output / f'{name}.pt')
        del training
        print('Fitted', name, flush=True)
    del validation
    write(output / 'pretest_lock.json', {p.name: sha(p) for p in output.iterdir()})
    for filename, expected in json.loads((output / 'pretest_lock.json').read_text(encoding='utf-8')).items():
        assert sha(output / filename) == expected

    test = load(root, 'test')
    whole = probabilities(test, 'residual', torch.load(root / 'model.pt', weights_only=True))
    outputs = {'fixed_slots': test['fixed_rank'],
               'adaptive': ranks(test, reranked(test, whole, 'replace')),
               'keep_first': ranks(test, constrained_scores(test, whole, False)),
               'fixed_type_allocation': ranks(test, constrained_scores(test, whole, True))}
    coverage = {'adaptive': test['target_index'] >= 0}
    for name, spec in CONTROLS.items():
        modified = modify(test, spec)
        weights = torch.load(output / f'{name}.pt', weights_only=True)
        score = probabilities(modified, spec.get('family', 'residual'), weights)
        outputs[name] = ranks(modified, reranked(modified, score, 'replace'))
        coverage[name] = modified['target_index'] >= 0
    results = {name: summary(test, rank) for name, rank in outputs.items()}
    paired = {}
    for index, city in enumerate(CITIES):
        mask = test['city'] == index
        with np.load(root / f'{city}_test_ranks.npz', allow_pickle=False) as prior:
            for key in ('user', 'target'):
                np.testing.assert_array_equal(test[key][mask], prior[key])
            np.testing.assert_array_equal(outputs['adaptive'][mask], prior['adaptive'])
        reference = metric(outputs['adaptive'][mask])
        paired[city] = {}
        for name, values in outputs.items():
            delta = reference - metric(values[mask])
            paired[city][name] = {m: {'gain': float(d.mean()), 'ci95': confidence(d)}
                                  for m, d in zip(NAMES, delta.T)}
            now = results[name][city]['overall']
            print(city, name, f"R5={now['Recall@5']:.4f} N5={now['NDCG@5']:.4f} R10={now['Recall@10']:.4f}", flush=True)
        np.savez_compressed(output / f'{city}_ranks.npz', user=test['user'][mask], target=test['target'][mask],
                            revisit_target=test['repeat'][mask], **{k: v[mask] for k, v in outputs.items()},
                            **{f'covered_{k}': v[mask] for k, v in coverage.items()})
        for name, values in coverage.items():
            results[name][city]['candidate_coverage'] = float(values[mask].mean())
    write(output / 'results.json', {'metrics': results, 'paired_full_minus_control': paired})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reference', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    run(args.reference, args.output)
