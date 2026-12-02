"""Generate candidate features from the frozen ACR-Sema scorer and a time snapshot."""

import argparse
from collections import Counter
import pickle
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import chronological as chrono
from candidate_features import Evidence
from discovery import Catalog, Population
from prepare_chronological import aligned_events, split_sessions
from protocol_utils import head_predictions, manifest, read_json, seed_all, verify_file
from routing import rerank
from run import CONFIGS, catalog_scorer, load_discovery


WIDTH = 224
FEATURES = (
    'is_revisit', 'base_score', 'base_rank', 'fixed_rank', 'revisit_head_rank',
    'discovery_head_rank', 'discovery_head_score', 'short_frequency', 'last_position',
    'short_time_gap', 'last_place', 'long_frequency', 'long_position',
    'personal_transition', 'short_transition', 'last_category', 'query_length',
    'unique_fraction', 'max_repeat', 'base_top5_revisit', 'base_top10_revisit',
    'repeat_base_gap', 'query_gap', 'geographic', 'spatial', 'popularity',
    'distance_last', 'distance_min', 'distance_mean', 'text_last', 'text_recent',
    'semantic', 'same_category', 'same_subcategory', 'direct_transition',
    'recent_transition', 'neighbor_transition', 'smoothed_transition',
    'co_visit', 'semantic_bridge', 'popularity_transition', 'geo_semantic', 'edge_support',
)


def inverse_rank(order, ids, catalog_size):
    mapped = np.zeros(catalog_size, dtype=np.float32)
    mapped[order] = 1 / np.log2(np.arange(2, len(order) + 2))
    return mapped[ids]


def input_plan(options):
    plan = read_json(CONFIGS / f'chronological_{options.city.lower()}.json')
    directory = options.data
    plan['inputs'] = {name: manifest(directory / filename) for name, filename in (
        ('coordinates', 'coordinates.pkl'), ('semantics', 'semantics.npz'),
        ('vocabulary', 'semantics_属性词表.json'),
    )}
    plan['files'] = {filename: manifest(directory / filename) for filename in (
        'train.pkl', f'{options.part}.pkl', f'{options.part}_queries.json',
    )}
    plan['revisit_head'] = manifest(options.revisit_head)
    return plan


def query_snapshot(options, plan, queries):
    metadata = read_json(options.data / 'split_metadata.json')
    timelines, _, catalog_size = aligned_events(options.alignment)
    if metadata['city'] != options.city or catalog_size != plan['num_pois']:
        raise ValueError('The aligned events and split metadata must match the selected catalog')
    cutoff = metadata['cutoff_seconds_utc'][options.part == 'test']
    times = {user: (last, target) for user, last, target in queries['times']}
    with verify_file(plan['files'][f'{options.part}.pkl']).open('rb') as file:
        sessions, labels = pickle.load(file)
    for user in queries['query_users']:
        events = timelines[metadata['original_users'][user]]
        past = [event for event in events if event[0] < cutoff][-8:]
        last_time, target_time = times[user]
        target = next(poi for time, poi in events if time == target_time)
        if not past or past[-1][0] != last_time or split_sessions(past) != sessions[user] or target != labels[user]:
            raise ValueError(f'Query {user} does not match the aligned snapshot')
        yield user, past, (target_time, target)


def rows_for_city(options):
    device = torch.device(options.device)
    part = options.part
    plan = input_plan(options)
    train = chrono.dataset(plan, 'train', torch.device('cpu'))
    histories, metadata = chrono.training_inputs(train)
    evidence = Evidence(histories, train.sessions_dict, *metadata)
    population = Population(Catalog(*metadata), histories, sorted(histories))
    model = catalog_scorer(train, SimpleNamespace(**plan['settings']), device)
    checkpoint = torch.load(options.checkpoint, map_location='cpu', weights_only=True)
    model.load_state_dict(checkpoint['model'])
    scorer = load_discovery(options.discovery_head)
    del train, checkpoint
    graph = chrono.dataset(plan, part, device)
    queries = chrono.queries(plan, part)
    snapshot = list(query_snapshot(options, plan, queries))
    raw_categories = read_json(options.categories)
    catalog_size = plan['num_pois']
    _, categories = np.unique([raw_categories.get(str(poi), 'Unknown') or 'Unknown'
                               for poi in range(catalog_size)], return_inverse=True)
    users = [row[0] for row in snapshot]
    assert users == queries['query_users']
    scores = chrono.predict(model, graph, users)
    np.testing.assert_array_equal([row[2][1] for row in snapshot],
                                  [graph.labels_dict[u] for u in users])
    del model, graph
    torch.cuda.empty_cache()
    context = [evidence.query(u, raw, pool='context', query_history=[poi for _, poi in past])
               for (u, past, _), raw in zip(snapshot, scores)]
    names = ('candidates', 'base', 'temporal', 'spectral', 'base_top100', 'contextual')
    columns = {name: np.stack([row[i] for row in context]) for i, name in enumerate(names)}
    revisit_orders = head_predictions(plan['revisit_head'], columns)
    weight, center, scale = scorer
    target_idx = np.full(len(users), -1, dtype=np.int16)
    items = np.full((len(users), WIDTH), -1, dtype=np.int32)
    features = np.zeros((len(users), WIDTH, len(FEATURES)), dtype=np.float32)
    fixed_rank = np.full(len(users), catalog_size + 1, dtype=np.int32)
    repeat_targets = np.zeros(len(users), dtype=bool)
    for idx, ((u, past, (_, target)), raw, base, revisit) in enumerate(
        zip(snapshot, scores, columns['base_top100'], revisit_orders)
    ):
        history = [poi for _, poi in past]
        last_time, last = past[-1]
        recent_pos = {poi: i + 1 for i, poi in enumerate(history)}
        recent_ts = {poi: ts for ts, poi in past}
        count = Counter(history)
        prefix = evidence.h[u]
        prior_count = Counter(prefix)
        prior_pos = {poi: i + 1 for i, poi in enumerate(prefix)}
        prior_top = sorted(prior_count, key=lambda poi: (-prior_count[poi], -prior_pos[poi]))[:16]
        previous_edges = Counter(int(b) for a, b in zip(prefix[:-1], prefix[1:]) if a == last)
        recent_edges = Counter(b for a, b in zip(history[:-1], history[1:]) if a == last)
        _, pool, discovery_x, _ = population.candidates(history)
        discovery_score = ((discovery_x - center) / scale).clip(-8, 8) @ weight
        discovery_order = pool[np.argsort(-discovery_score[pool], kind='stable')]
        fixed = rerank(base, history, revisit_order=revisit, discovery_order=discovery_order)
        fixed_rank[idx] = next((i+1 for i, p in enumerate(fixed) if p == target), catalog_size+1)
        ids = np.asarray(list(dict.fromkeys(int(p) for p in (*fixed[:20], *reversed(history),
                            *base, *discovery_order, *prior_top))), dtype=np.int32)
        assert len(ids) <= WIDTH
        n = len(ids)
        items[idx, :n] = ids
        target_idx[idx] = next((j for j, p in enumerate(ids) if p == target), -1)
        repeat_targets[idx] = target in count
        seen = np.isin(ids, list(count))
        normalized = np.clip((raw[ids] - raw[base[4]]) / max(raw[base[0]]-raw[base[31]], .03), -8, 8)
        other = next(p for p in base if p not in count)
        max_seen = max(raw[p] for p in count)
        margin = np.clip((max_seen - raw[other]) / max(raw[base[0]]-raw[base[31]], .03), -8, 8)
        query = [len(history)/8, len(count)/len(history), max(count.values())/len(history),
                 np.isin(base[:5], list(count)).mean(), np.isin(base[:10], list(count)).mean(),
                 margin, np.log1p((past[-1][0]-past[-2][0])/3600) if len(past)>1 else 0.]
        x = np.column_stack((
            seen, normalized, inverse_rank(base, ids, catalog_size),
            inverse_rank(fixed, ids, catalog_size), inverse_rank(revisit, ids, catalog_size),
            inverse_rank(discovery_order, ids, catalog_size), discovery_score[ids],
            [np.log1p(count[p]) for p in ids],
            [recent_pos.get(p, 0)/len(history) for p in ids],
            [np.log1p((last_time-recent_ts[p])/3600) if p in count else 0. for p in ids],
            ids == last, [np.log1p(prior_count[p]) for p in ids],
            [prior_pos.get(p, 0)/max(1,len(prefix)) for p in ids],
            [np.log1p(previous_edges[p]) for p in ids], [np.log1p(recent_edges[p]) for p in ids],
            categories[ids] == categories[last], np.tile(query, (n, 1)), discovery_x[ids],
        ))
        assert np.isfinite(x).all() and x.shape[1] == len(FEATURES)
        features[idx, :n] = x
    return dict(features=features, items=items, target_index=target_idx, user=users,
                target=[target for _, _, (_, target) in snapshot], repeat=repeat_targets,
                fixed_rank=fixed_rank, features_names=FEATURES)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('part', choices=('validation', 'test'))
    parser.add_argument('--city', choices=('NYC', 'TKY', 'CA'), required=True)
    for name in ('data', 'alignment', 'categories', 'checkpoint', 'revisit-head', 'discovery-head', 'output'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--require-validation-lock', action='store_true',
                        help='Verify the validation-selected reranker before building a test cache')
    args = parser.parse_args()
    if args.part == 'test' and args.require_validation_lock:
        from fit import verify_validation_lock
        verify_validation_lock(args.output)
    output = args.output / f'{args.city}_{args.part}.npz'
    if output.exists():
        raise FileExistsError(output)
    torch.set_num_threads(1)
    seed_all(2024)
    result = rows_for_city(args)
    args.output.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(output, **result)
    print(args.city, args.part, len(result['target']), 'coverage',
          (result['target_index'] >= 0).mean(), flush=True)


if __name__ == '__main__':
    main()
