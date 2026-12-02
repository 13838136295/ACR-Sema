"""Select a listwise reranker on cross-fitted validation predictions, then score the locked model."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import KFold
from torch import nn
from torch.nn import functional as F


CITIES = ('NYC', 'TKY', 'CA')
CUTOFFS = (5, 10, 20)
NAMES = tuple(f'{metric}@{k}' for metric in ('Recall', 'NDCG') for k in CUTOFFS)
FAMILIES = ('linear', 'factorized', 'residual')
POLICIES = ('replace', 'blend', 'preserve_top5')
SEEDS = (2024, 2025, 2026)
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')


def manifest(root):
    return {p.name: sha(p) for p in (root / 'model.pt', Path(__file__), Path(__file__).with_name('cache.py'),
                                    *(root / f'{c}_validation.npz' for c in CITIES))}


def verify_validation_lock(root):
    lock = json.loads((root / 'validation_lock.json').read_text(encoding='utf-8'))
    assert manifest(root) == lock['sha256'], 'Validation-selected configuration or source has changed'
    return lock


def load(root, part):
    data = []
    for index, city in enumerate(CITIES):
        with np.load(root / f'{city}_{part}.npz', allow_pickle=False) as archive:
            entry = {k: archive[k] for k in archive.files if k != 'features_names'}
        entry['city'] = np.full(len(entry['target']), index)
        data.append(entry)
    return {k: np.concatenate([row[k] for row in data]) for k in data[0]}


class Ranker(nn.Module):
    def __init__(self, dimensions, family):
        super().__init__()
        self.family = family
        self.linear = nn.Linear(dimensions, 1)
        if family != 'linear':
            self.residual = nn.Sequential(nn.Linear(dimensions, 24), nn.GELU(),
                                          nn.Dropout(.12), nn.Linear(24, 1))
            nn.init.zeros_(self.residual[-1].weight)
        if family == 'factorized':
            self.type_gate = nn.Linear(10, 1)
        self.outside = nn.Linear(10, 1)

    def forward(self, x, valid, seen):
        query = x[:, 0, -10:]
        logits = self.linear(x).squeeze(-1)
        if self.family != 'linear':
            logits = logits + self.residual(x).squeeze(-1)
        missing = self.outside(query)
        if self.family == 'factorized':
            groups = torch.cat((logits.masked_fill(~(valid & seen), -1e4), torch.full_like(missing, -1e4)), dim=1)
            other = torch.cat((logits.masked_fill(~(valid & ~seen), -1e4), missing), dim=1)
            odds = self.type_gate(query)
            return torch.logaddexp(F.log_softmax(groups, 1) + F.logsigmoid(odds),
                                   F.log_softmax(other, 1) + F.logsigmoid(-odds))
        return F.log_softmax(torch.cat((logits.masked_fill(~valid, -1e4), missing), dim=1), dim=1)


def tensors(data):
    inputs = data['features']
    visible = data['items'] >= 0
    auxiliary = np.concatenate((inputs[:, 0, 16:23], np.eye(3)[data['city']]), axis=1).astype('float32')
    augmented = np.concatenate((inputs, np.broadcast_to(auxiliary[:, None],
                                                       (*inputs.shape[:2], auxiliary.shape[1]))), axis=2)
    target = np.where(data['target_index'] >= 0, data['target_index'], visible.shape[1])
    return tuple(torch.as_tensor(value, device=DEVICE)
                 for value in (augmented, visible, inputs[:, :, 0] != 0, target.astype('int64')))


def fit(train, idx, family, seed):
    torch.manual_seed(seed)
    x, valid, seen, label = train
    reference = x[idx][valid[idx]]
    center = reference.mean(0)
    scale = reference.std(0).clamp_min(.05)
    model = Ranker(x.shape[2], family).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.012, weight_decay=.045)
    generator = np.random.default_rng(seed)
    epochs = 26 if family == 'linear' else 18
    for _ in range(epochs):
        model.train()
        for step in np.array_split(generator.permutation(idx), max(1, (len(idx) + 63) // 64)):
            logits = model(((x[step] - center) / scale).clamp(-8, 8), valid[step], seen[step])
            loss = F.nll_loss(logits, label[step])
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 4.)
            optimizer.step()
    assert all(torch.isfinite(p).all() for p in model.parameters())
    return {key: value.cpu() for key, value in model.state_dict().items()}, center.cpu(), scale.cpu()


@torch.inference_mode()
def predict(data, idx, family, state):
    weights, center, scale = state
    x, mask, seen, _ = data
    model = Ranker(x.shape[2], family).to(DEVICE)
    model.load_state_dict(weights)
    model.eval()
    center, scale = center.to(DEVICE), scale.to(DEVICE)
    return np.concatenate([model(((x[ids]-center)/scale).clamp(-8,8), mask[ids], seen[ids]).exp().cpu().numpy()[:, :-1]
                           for ids in np.array_split(idx, max(1, (len(idx) + 63)//64))])


def frequency_swap(data):
    n = len(data['user'])
    order = np.broadcast_to(np.arange(20), (n, 20)).copy()
    head = data['features'][:, :5]
    for indices, x in zip(order, head):
        if x[0, 0]:
            eligible = np.flatnonzero(x[:, 0])
            best = eligible[np.lexsort((x[eligible, 8], x[eligible, 7]))[-1]]
            indices[0], indices[best] = indices[best], indices[0]
    return order


def reranked(data, prediction, policy):
    mask = data['items'] >= 0
    if policy == 'blend':
        ranks = data['features'][:, :, 3]
        prior = np.zeros_like(ranks)
        present = ranks > 0
        prior[present] = (np.exp2(1 / ranks[present]) - 1) ** -1.6
        prior /= prior.sum(1, keepdims=True)
        prediction = .68 * prediction + .32 * prior
    if policy == 'preserve_top5':
        anchor = frequency_swap(data)[:, :5]
        ordering = np.argsort(-np.where(mask, prediction, -1), axis=1, kind='stable')
        remainder = np.array([row[~np.isin(row, initial)][:15] for row, initial in zip(ordering, anchor)])
        return np.column_stack((anchor, remainder))
    return np.argsort(-np.where(mask, prediction, -1), axis=1, kind='stable')[:, :20]


def ranks(data, indices):
    rows = np.take_along_axis(data['items'], indices, axis=1)
    same = rows == data['target'][:, None]
    assert np.all(same.sum(1) <= 1) and (rows >= 0).all()
    return np.where(same.any(1), same.argmax(1) + 1, 100000)


def metric(rank):
    hit = rank[:, None] <= CUTOFFS
    return np.column_stack((hit, hit / np.log2(rank[:, None] + 1)))


def summary(data, rank):
    result = {}
    matrices = metric(rank)
    for idx, city in enumerate(CITIES):
        belongs = data['city'] == idx
        groups = {'overall': belongs, 'revisit_target': belongs & data['repeat'],
                  'input_unseen': belongs & ~data['repeat']}
        result[city] = {group: dict(zip(NAMES, matrices[mask].mean(0))) for group, mask in groups.items()}
    return result


def score(data, rank, reference, idx):
    current, base = metric(rank[idx]), metric(reference[idx])
    delta = (current - base).mean(0)
    return float(delta.mean() + .5 * min(0., delta.min())), delta.tolist()


def validation(root):
    assert not (root / 'validation_lock.json').exists()
    data = load(root, 'validation')
    train = tensors(data)
    by_city = [np.flatnonzero(data['city'] == i) for i in range(len(CITIES))]
    folds = [list(KFold(4, shuffle=True, random_state=SEEDS[0]).split(idx)) for idx in by_city]
    candidates = {'fixed': data['fixed_rank'], 'frequency': ranks(data, frequency_swap(data))}
    for family in FAMILIES:
        prediction = np.zeros_like(data['features'][:, :, 0])
        for fold in range(4):
            training_ids = np.concatenate([loc[split[fold][0]] for loc, split in zip(by_city, folds)])
            held = np.concatenate([loc[split[fold][1]] for loc, split in zip(by_city, folds)])
            state = fit(train, training_ids, family, SEEDS[0])
            prediction[held] = predict(train, held, family, state)
            print(f'{family} validation fold {fold+1}/4', flush=True)
        for policy in POLICIES:
            candidates[f'{family}/{policy}'] = ranks(data, reranked(data, prediction, policy))
    selection = {city: {k: score(data, rank, candidates['fixed'], idx)
                        for k, rank in candidates.items()} for city, idx in zip(CITIES, by_city)}
    winner = max(candidates, key=lambda k: sum(selection[city][k][0] for city in CITIES))
    print('selected shared strategy', winner, flush=True)
    for city in CITIES:
        top = sorted(selection[city], key=lambda k: selection[city][k][0], reverse=True)[:4]
        print(city, [(key, np.round(selection[city][key][1], 4).tolist()) for key in top], flush=True)
    model = []
    if '/' in winner:
        family = winner.split('/')[0]
        for seed in SEEDS:
            model.append(fit(train, np.arange(len(data['user'])), family, seed))
    torch.save(model, root / 'model.pt')
    write(root / 'validation_results.json', {
        'evaluation': 'Four user folds within each city; pooled training across cities',
        'candidates': {key: summary(data, rank) for key, rank in candidates.items()},
        'selection': selection, 'selected': winner,
    })
    write(root / 'validation_lock.json', {'selected': winner, 'seeds': SEEDS, 'sha256': manifest(root),
          'criterion': 'Maximum city-balanced mean change in 6 metrics with penalty for the largest decline'})


def test(root):
    lock = verify_validation_lock(root)
    data = load(root, 'test')
    chosen = lock['selected']
    result = {'fixed': data['fixed_rank']}
    if chosen == 'frequency':
        result['adaptive'] = ranks(data, frequency_swap(data))
    elif chosen == 'fixed':
        result['adaptive'] = result['fixed']
    else:
        family, policy = chosen.split('/')
        ensemble = torch.load(root / 'model.pt', weights_only=True)
        prepared = tensors(data)
        predictions = [predict(prepared, np.arange(len(data['user'])), family, state) for state in ensemble]
        result['adaptive'] = ranks(data, reranked(data, np.mean(predictions, axis=0), policy))
        for seed, prediction in zip(lock['seeds'], predictions):
            result[f'seed_{seed}'] = ranks(data, reranked(data, prediction, policy))
    for index, city in enumerate(CITIES):
        mask = data['city'] == index
        np.savez_compressed(root / f'{city}_test_ranks.npz', user=data['user'][mask], target=data['target'][mask],
                            revisit_target=data['repeat'][mask], **{k: v[mask] for k, v in result.items()})
    results = {k: summary(data, v) for k, v in result.items()}
    write(root / 'test_results.json', {'selected': chosen, 'metrics': results})
    for city in CITIES:
        print(city, results['adaptive'][city]['overall'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('validation', 'test'))
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    (validation if args.mode == 'validation' else test)(args.directory)
