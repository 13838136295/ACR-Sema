"""Validation-selected chronological training and matched evaluation."""
from types import SimpleNamespace
import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.functional import binary_cross_entropy_with_logits
from catalog_data import CatalogDataset
from protocol_utils import METRICS, head_predictions, loader, per_query, read_json, resample_mean, seed_all, verify_file
from routing import rerank
from train_head import ranks

DEPTH = 20
SEED = 2024
MODES = ('full', 'revisit', 'discovery', 'both', 'free_merge', 'geography', 'transition')
GROUPS = ('overall', 'revisit_target', 'input_unseen', 'history_unseen')
MAX_GROUP_SIZE = 196


def dataset(plan, part, device):
    path = verify_file(plan['files'][f'{part}.pkl'])
    coords = verify_file(plan['inputs']['coordinates'])
    semantics = verify_file(plan['inputs']['semantics'])
    verify_file(plan['inputs']['vocabulary'])
    args = SimpleNamespace(**plan['settings'])
    return CatalogDataset(str(path), str(coords), plan['num_users'], plan['num_pois'], plan['num_pois'],
                          args, device, str(semantics))


def queries(plan, part):
    return read_json(verify_file(plan['files'][f'{part}_queries.json']))


@torch.no_grad()
def predict(model, graph, users):
    model.eval()
    batches, results = [], []
    for sample in loader(graph, users, SEED):
        sample.pop('label')
        batches.extend(sample['user_idx'].cpu().tolist())
        results.append(model(graph, sample, compute_loss=False)[0].cpu().numpy())
    assert batches == users
    scores = np.concatenate(results)
    assert np.isfinite(scores).all()
    return scores


def training_inputs(data):
    histories = {u: np.asarray(history, dtype=np.int32) for u, history in data.users_trajs_dict.items()}
    meta = (data.poi_coords.cpu().numpy(), data.text_hidden.cpu().numpy(),
            data.attr_ids['main'].cpu().numpy(), data.attr_ids['sub'].cpu().numpy())
    return histories, meta


def ordered_group(base, primary, visited, is_revisit):
    return np.asarray(list(dict.fromkeys(int(poi) for source in (primary, base) for poi in source
                                        if poi != base[0] and (poi in visited) == is_revisit)), dtype=np.int32)


def monotone_mass(histogram, total):
    """Pool adjacent rank bins to preserve the order of each head."""
    prior = 2.0 / (np.arange(1, len(histogram) + 1, dtype=float) ** 1.5)
    values = (histogram + prior) / (total + prior.sum())
    blocks = []
    for value in values:
        blocks.append((value, 1))
        while len(blocks) > 1 and blocks[-2][0] < blocks[-1][0]:
            right, nr = blocks.pop()
            left, nl = blocks.pop()
            blocks.append(((nl * left + nr * right) / (nl + nr), nl + nr))
    return np.repeat([value for value, _ in blocks], [size for _, size in blocks])


def query_features(base, visited, history):
    visits = np.isin(base[:20], list(visited))
    return np.asarray([1.0, len(history) / 8, len(visited) / len(history),
                       visits[0], visits[:5].mean(), visits.mean()])


def calibrate(rows, targets):
    x = np.stack([row['x'] for row in rows])
    y = np.asarray([target not in row['visited'] for target, row in zip(targets, rows)], dtype=int)
    non_anchor = np.asarray([target != row['base'][0] for target, row in zip(targets, rows)])
    x, y = x[non_anchor], y[non_anchor]

    inputs = torch.from_numpy(x)
    labels = torch.from_numpy(y).double()
    coef = torch.zeros(x.shape[1], dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.LBFGS([coef], max_iter=100, line_search_fn='strong_wolfe')

    def loss():
        optimizer.zero_grad(set_to_none=True)
        nll = binary_cross_entropy_with_logits(inputs @ coef, labels, reduction='sum')
        objective = nll + coef[1:].square().sum() / 2
        objective.backward()
        return objective

    optimizer.step(loss)
    assert torch.isfinite(coef).all()
    counts = np.zeros((2, MAX_GROUP_SIZE), dtype=int)
    totals = np.bincount(y, minlength=2)
    for row, target, use in zip(rows, targets, non_anchor):
        if use:
            group = int(target not in row['visited'])
            match = np.flatnonzero(row['orders'][group] == target)
            if len(match):
                counts[group, match[0]] += 1
    masses = [monotone_mass(counts[g], totals[g]) for g in range(2)]
    return {'coef': coef.detach().tolist(), 'mass': [mass.tolist() for mass in masses],
            'validation_target_counts': totals.tolist(), 'validation_covered': counts.sum(1).tolist()}


def priority(row, calibration):
    logit = np.clip(row['x'] @ calibration['coef'], -40, 40)
    p_new = 1 / (1 + np.exp(-logit))
    candidates = np.concatenate(row['orders'])
    scores = np.concatenate([p * np.asarray(calibration['mass'][g][:len(order)])
                             for g, (p, order) in enumerate(zip((1 - p_new, p_new), row['orders']))])
    order = candidates[np.argsort(-scores, kind='stable')]
    for g, subset in enumerate(row['orders']):
        np.testing.assert_array_equal(order[np.isin(order, subset)], subset)
    return order


def score_rows(plan, part, model, evidence, population, discovery, device):
    graph = dataset(plan, part, device)
    query = queries(plan, part)
    users = query['query_users']
    scores = predict(model, graph, users)
    histories = [graph.users_trajs_dict[u] for u in users]
    targets = np.asarray([graph.labels_dict[u] for u in users])
    del graph
    torch.cuda.empty_cache()
    evidence_rows = [evidence.query(u, logits, pool='context', query_history=history)
                     for u, logits, history in zip(users, scores, histories)]
    cols = ('candidates', 'base', 'temporal', 'spectral', 'base_top100', 'contextual')
    features = {name: np.stack([row[i] for row in evidence_rows]) for i, name in enumerate(cols)}
    visited_head = head_predictions(plan['revisit_head'], features)
    rows = []
    weight, center, scale = discovery
    for base, visited_order, history in zip(features['base_top100'], visited_head, histories):
        _, pool, candidate_features, controls = population.candidates(history)
        learned_score = ((candidate_features[pool] - center) / scale).clip(-8, 8) @ weight
        learned = pool[np.argsort(-learned_score, kind='stable')]
        geography = pool[np.argsort(-controls['geography'][pool], kind='stable')]
        transition = pool[np.argsort(-candidate_features[pool, 14], kind='stable')]
        visited = set(history)
        orders = (ordered_group(base, visited_order, visited, True),
                  ordered_group(base, learned, visited, False))
        assert all(len(order) <= MAX_GROUP_SIZE for order in orders)
        rows.append({'base': base, 'history': history, 'visited': visited, 'old': visited_order, 'new': learned,
                     'orders': orders, 'geo': geography, 'trans': transition, 'x': query_features(base, visited, history)})
    print(f'{part}: cached {len(rows)} query candidate sets', flush=True)
    return rows, targets, query


def produce_orders(row, calibration):
    base, history, old, new = (row[k] for k in ('base', 'history', 'old', 'new'))
    free_order = priority(row, calibration)
    free = np.concatenate((base[:1], free_order[:DEPTH - 1]))
    matched = rerank(base, history, revisit_order=free_order, discovery_order=free_order, depth=DEPTH)
    orders = {
        'full': base, 'revisit': rerank(base, history, revisit_order=old, depth=DEPTH),
        'discovery': rerank(base, history, discovery_order=new, depth=DEPTH),
        'both': rerank(base, history, revisit_order=old, discovery_order=new, depth=DEPTH),
        'free_merge': free,
        'geography': rerank(base, history, revisit_order=old, discovery_order=row['geo'], depth=DEPTH),
        'transition': rerank(base, history, revisit_order=old, discovery_order=row['trans'], depth=DEPTH),
    }
    np.testing.assert_array_equal(matched[:DEPTH], orders['both'][:DEPTH])
    np.testing.assert_array_equal(np.sort(row['geo']), np.sort(new))
    np.testing.assert_array_equal(np.sort(row['trans']), np.sort(new))
    assert all(order[0] == base[0] and len(set(order[:DEPTH])) == DEPTH for order in orders.values())
    return {mode: order[:DEPTH] for mode, order in orders.items()}


def report_metrics(rows, targets, query, calibration):
    predictions = [produce_orders(row, calibration) for row in rows]
    order = {mode: np.stack([p[mode] for p in predictions]) for mode in MODES}
    positions = {mode: ranks(ids, targets) for mode, ids in order.items()}
    seen = np.asarray([target in row['visited'] for target, row in zip(targets, rows)])
    groups = dict(zip(GROUPS, (np.ones(len(rows), dtype=bool), seen, ~seen, np.asarray(query['history_unseen']))))
    np.testing.assert_array_equal(positions['revisit'][~seen], positions['full'][~seen])
    np.testing.assert_array_equal(positions['discovery'][seen], positions['full'][seen])
    covered = np.asarray([target == row['base'][0] or any(target in group for group in row['orders'])
                          for target, row in zip(targets, rows)])
    fixed_slots = np.asarray([np.isin(ids[:5], list(row['visited'])).sum() for row, ids in zip(rows, order['both'])])
    free_slots = np.asarray([np.isin(ids[:5], list(row['visited'])).sum() for row, ids in zip(rows, order['free_merge'])])
    summary = {'groups': {}, 'contrasts': {}, 'changed_top5_slot_count': int((fixed_slots != free_slots).sum()),
               'candidate_pool_size_mean': float(np.mean([1 + sum(len(x) for x in row['orders']) for row in rows]))}
    for group, mask in groups.items():
        summary['groups'][group] = {'n': int(mask.sum()), 'coverage': int((mask & covered).sum()),
                                    'modes': {mode: dict(zip(METRICS, per_query(rank[mask]).mean(0)))
                                              for mode, rank in positions.items()}}
    for after, before in (('both', 'full'), ('both', 'free_merge'), ('both', 'geography'), ('both', 'transition')):
        difference = (positions[after] <= 5).astype(float) - (positions[before] <= 5)
        contrast = {}
        for group, mask in groups.items():
            d = difference[mask]
            mean, lo, hi = resample_mean(d)
            contrast[group] = {'delta': mean, 'ci95': [lo, hi],
                               'gained': int((d > 0).sum()), 'lost': int((d < 0).sum())}
        summary['contrasts'][f'{after}_vs_{before}'] = contrast
    cache = {'user': query['query_users'], 'target': targets, 'covered': covered, 'fixed_slots': fixed_slots,
             'free_slots': free_slots, **groups, **positions}
    return summary, cache
