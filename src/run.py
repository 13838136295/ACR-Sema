"""Train, fit and evaluate ACR-Sema with explicit input paths."""
import argparse
import hashlib
import os
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import numpy as np
import torch
from torch.nn import functional as F

import benchmark
import chronological
import discovery
import oof
from candidate_features import Evidence
from catalog_model import ACRSemaCatalog
from protocol_utils import (
    METRICS, head_predictions, loader, manifest, per_query, pool_features,
    read_json, save_json, seed_all, split_ids,
)
from routing import rerank
from train_head import ranks


CONFIGS = Path(__file__).resolve().parents[1] / 'configs'
BENCHMARK_DISCOVERY_DONOR = {'NYC': 'NYC', 'TKY': 'TKY', 'CA': 'TKY'}
CHRONOLOGICAL_REVISIT_DONOR = {'NYC': 'TKY', 'TKY': 'NYC', 'CA': 'TKY'}


def make_plan(options):
    protocol = getattr(options, 'protocol', 'chronological')
    profile = CONFIGS / f'{protocol}_{options.city.lower()}.json'
    plan = read_json(profile)
    data = options.data
    semantics = data / 'semantics.npz'
    plan['inputs'] = {
        'coordinates': manifest(data / 'coordinates.pkl'),
        'semantics': manifest(semantics),
        'vocabulary': manifest(semantics.with_name('semantics_属性词表.json')),
    }
    if protocol == 'benchmark':
        parts = ('train', 'test') if options.command == 'benchmark' else ('train',)
    else:
        parts = {
            'train-scorer': ('train', 'validation'),
            'fit-discovery': ('train',),
            'chronological': ('train', 'validation', 'test'),
        }[options.command]
    plan['files'] = {f'{part}.pkl': manifest(data / f'{part}.pkl') for part in parts}
    if protocol == 'chronological':
        for part in parts:
            if part != 'train':
                name = f'{part}_queries.json'
                plan['files'][name] = manifest(data / name)
    if options.command == 'fit-revisit-oof':
        plan['settings'] = read_json(CONFIGS / 'revisit_oof.json')
        plan['settings'].update(dataset=options.city, seed=2024, causal_min_count=2 if options.city == 'CA' else 1)
    if options.seed is not None:
        plan['settings']['seed'] = options.seed
    plan['seed'] = plan['settings']['seed']
    if options.command in ('benchmark', 'chronological'):
        for field in ('checkpoint', 'revisit_head', 'discovery_head'):
            plan[field] = manifest(getattr(options, field))
        plan['revisit_donor'] = 'TKY' if protocol == 'benchmark' else CHRONOLOGICAL_REVISIT_DONOR[options.city]
        plan['discovery_donor'] = BENCHMARK_DISCOVERY_DONOR[options.city] if protocol == 'benchmark' else options.city
    plan['profile'] = manifest(profile)
    return plan


def catalog_scorer(graph, settings, device, *, original=False):
    model = ACRSemaCatalog(graph.num_users, graph.num_pois, graph.vocab_sizes, graph.d_llm,
                           settings, device, benchmark_dropout=original).to(device)
    model.text_floor = settings.text_floor
    return model


def train_scorer(plan, output, device, options):
    seed = plan['seed']
    seed_all(seed)
    train = chronological.dataset(plan, 'train', device)
    validation = chronological.dataset(plan, 'validation', device)
    users = chronological.queries(plan, 'validation')['query_users']
    targets = np.asarray([validation.labels_dict[u] for u in users])
    args = SimpleNamespace(**plan['settings'])
    model = catalog_scorer(train, args, device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.decay)
    schedule = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.1)
    batches = loader(train, list(range(len(train))), seed, True, batch_size=args.batch_size)
    history, best = [], -1.0
    for epoch in range(1, plan['epochs'] + 1):
        model.train()
        for sample in batches:
            optimizer.zero_grad(set_to_none=True)
            pred, cu, cp, ct, aux, _, seq, _ = model(train, sample)
            loss = (F.cross_entropy(pred, sample['label']) + args.lambda_cl * (cu + cp)
                    + args.lambda_text * ct + args.lambda_aux * aux + args.lambda_seq_cl * seq)
            if not torch.isfinite(loss):
                raise FloatingPointError('Non-finite catalog training loss')
            loss.backward()
            optimizer.step()
        scores = chronological.predict(model, validation, users)
        validation_loss = float(F.cross_entropy(torch.from_numpy(scores), torch.from_numpy(targets)))
        schedule.step(validation_loss)
        top = np.argsort(-scores, axis=1, kind='stable')[:, :5]
        recall = float((top == targets[:, None]).any(1).mean())
        history.append({'epoch': epoch, 'recall5': recall, 'loss': validation_loss})
        if recall > best:
            best = recall
            temporary = output / 'checkpoint.tmp'
            torch.save({'model': model.state_dict(), 'epoch': epoch}, temporary)
            temporary.replace(output / 'checkpoint.pt')
        print(f'Epoch {epoch:02d}/{plan["epochs"]} · validation Recall@5 {recall:.6f}', flush=True)
    save_json(output / 'validation_log.json', history)


def fit_discovery(plan, output, device, options):
    seed_all(plan['seed'])
    train = chronological.dataset(plan, 'train', torch.device('cpu'))
    histories, metadata = chronological.training_inputs(train)
    catalog = discovery.Catalog(*metadata)
    fit_ids = list(histories)
    if options.protocol == 'benchmark':
        train_ids, _ = split_ids(train, options.city)
        ordered = sorted(train_ids, key=lambda uid: discovery.stable_key('novel-calibration', uid))
        fit_ids = ordered[round(.25 * len(ordered)):]
    weight, center, scale, total, covered = discovery.fit_head(
        catalog, histories, train.labels_dict, fit_ids
    )
    np.savez_compressed(output / 'discovery_head.npz', weight=weight, center=center, scale=scale)
    save_json(output / 'discovery_head.json', {'queries': total, 'covered': covered})


def fit_revisit_oof(plan, output, device, options):
    city = options.city
    seed, settings = plan['seed'], plan['settings']
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    seed_all(1729)
    data = chronological.dataset(plan, 'train', device)
    assert data.user_list == list(range(data.num_users))
    fitting, validation = split_ids(data, city)
    ordered = sorted(fitting, key=lambda uid: hashlib.sha256(f'oof-head:{uid}'.encode()).digest())
    folds = [ordered[fold::3] for fold in range(3)]
    scores = np.full((data.num_users, data.num_pois), np.nan, np.float32)
    for held in folds:
        model = oof.train(data, sorted(set(fitting) - set(held)), SimpleNamespace(**settings), 2)
        oof.collect(data, model, held, seed, scores)
        del model
    model = oof.train(data, fitting, SimpleNamespace(**settings), 2)
    oof.collect(data, model, validation, seed, scores)
    if not np.isfinite(scores).all():
        raise FloatingPointError('Missing or non-finite cross-fitted scores')
    np.save(output / 'scores.npy', scores, allow_pickle=False)
    files = {'training': plan['files']['train.pkl'], **plan['inputs']}
    save_json(output / 'plan.json', {
        'dataset': city, 'seed': seed, 'epochs': 2, 'mode': 'unsplit', 'data': files,
        'training_ids': fitting, 'validation_ids': validation, 'oof_folds': folds, 'audit_only': False,
        'settings': settings,
    })


def load_discovery(path):
    with np.load(path, allow_pickle=False) as state:
        return tuple(state[name] for name in ('weight', 'center', 'scale'))


def evaluate_benchmark(plan, output, device, options):
    args = SimpleNamespace(**plan['settings'])
    seed_all(plan['seed'])
    train = chronological.dataset(plan, 'train', device)
    histories, metadata = chronological.training_inputs(train)
    evidence = Evidence(histories, train.sessions_dict, *metadata)
    population = discovery.Population(discovery.Catalog(*metadata), histories, sorted(histories))
    del train
    test = chronological.dataset(plan, 'test', device)
    model = catalog_scorer(test, args, device, original=True)
    checkpoint = torch.load(options.checkpoint, map_location='cpu', weights_only=True)
    model.load_state_dict(checkpoint['model'])
    logits, batches = benchmark.score(model, test, args)
    targets = np.asarray([test.labels_dict[u] for u in range(test.num_users)])
    histories = test.users_trajs_dict
    del model, test, checkpoint
    torch.cuda.empty_cache()
    features = pool_features(evidence, histories, logits, 'context')
    base = features['base_top100']
    revisit = head_predictions(plan['revisit_head'], features)
    del features, logits
    weight, center, scale = load_discovery(options.discovery_head)
    discovered = []
    for u in range(len(histories)):
        _, ids, x, _ = population.candidates(histories[u])
        score = ((x[ids] - center) / scale).clip(-8, 8) @ weight
        discovered.append(ids[np.argsort(-score, kind='stable')])
    rankings = {
        'scorer': base,
        'revisit': np.stack([rerank(b, histories[u], revisit_order=revisit[u]) for u, b in enumerate(base)]),
        'discovery': np.stack([rerank(b, histories[u], discovery_order=discovered[u]) for u, b in enumerate(base)]),
        'semavtr': np.stack([rerank(b, histories[u], revisit_order=revisit[u], discovery_order=discovered[u])
                             for u, b in enumerate(base)]),
    }
    seen = np.asarray([target in histories[u] for u, target in enumerate(targets)])
    positions = {name: ranks(order, targets) for name, order in rankings.items()}
    save_json(output / 'metrics.json',
              {name: benchmark.score_metrics(pos, seen, batches) for name, pos in positions.items()})
    np.savez_compressed(output / 'ranks.npz', target=targets, seen=seen, batch=batches, **positions)


def odds_metrics(rows, targets, calibration, groups):
    report = {}
    for multiplier in (0.5, 1.0, 2.0):
        coef = list(calibration['coef'])
        coef[0] += np.log(multiplier)
        shifted = {**calibration, 'coef': coef}
        orders = np.stack([np.concatenate((row['base'][:1], chronological.priority(row, shifted)[:19]))
                           for row in rows])
        positions = ranks(orders, targets)
        revisit_slots = [np.isin(order[:5], list(row['visited'])).sum() for order, row in zip(orders, rows)]
        report[str(multiplier)] = {
            'mean_top5_revisits': float(np.mean(revisit_slots)),
            'groups': {name: dict(zip(METRICS, per_query(positions[groups[name]]).mean(0)))
                       for name in chronological.GROUPS},
        }
    return report


def evaluate_chronological(plan, output, device, options):
    seed_all(plan['seed'])
    train = chronological.dataset(plan, 'train', device)
    histories, metadata = chronological.training_inputs(train)
    evidence = Evidence(histories, train.sessions_dict, *metadata)
    population = discovery.Population(discovery.Catalog(*metadata), histories, sorted(histories))
    model = catalog_scorer(train, SimpleNamespace(**plan['settings']), device)
    del train
    checkpoint = torch.load(options.checkpoint, map_location='cpu', weights_only=True)
    model.load_state_dict(checkpoint['model'])
    head = load_discovery(options.discovery_head)
    validation, labels, query = chronological.score_rows(plan, 'validation', model, evidence, population, head, device)
    calibration = chronological.calibrate(validation, labels)
    save_json(output / 'validation_calibration.json', calibration)
    _, val_groups = chronological.report_metrics(validation, labels, query, calibration)
    val_odds = odds_metrics(validation, labels, calibration, val_groups)
    del validation, labels, val_groups
    rows, labels, query = chronological.score_rows(plan, 'test', model, evidence, population, head, device)
    metrics, groups = chronological.report_metrics(rows, labels, query, calibration)
    save_json(output / 'metrics.json', {'epoch': checkpoint['epoch'], **metrics})
    np.savez_compressed(output / 'ranks.npz', **groups)
    save_json(output / 'sensitivity.json', {'validation': val_odds, 'test': odds_metrics(rows, labels, calibration, groups)})


def main():
    handlers = {
        'train-scorer': train_scorer, 'fit-discovery': fit_discovery, 'fit-revisit-oof': fit_revisit_oof,
        'chronological': evaluate_chronological, 'benchmark': evaluate_benchmark,
    }
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    for name in handlers:
        command = commands.add_parser(name)
        command.set_defaults(protocol='benchmark' if name in ('benchmark', 'fit-revisit-oof') else 'chronological')
        command.add_argument('--city', required=True, choices=('NYC', 'TKY', 'CA'))
        command.add_argument('--data', required=True, type=Path, help='Directory of prepared inputs')
        command.add_argument('--out', required=True, type=Path, help='New output directory')
        command.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
        command.add_argument('--seed', type=int, help='Override the archived training seed')
        if name == 'fit-discovery':
            command.add_argument('--protocol', choices=('chronological', 'benchmark'), default='chronological')
        if name in ('benchmark', 'chronological'):
            command.add_argument('--checkpoint', required=True, type=Path)
            command.add_argument('--revisit-head', required=True, type=Path)
            command.add_argument('--discovery-head', required=True, type=Path)
    options = parser.parse_args()
    if options.command == 'fit-discovery' and options.protocol == 'benchmark' and options.city == 'CA':
        parser.error('The CA benchmark uses the TKY discovery head. Fit that head with --city TKY.')
    if options.device == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA was requested but is unavailable. Select --device cpu or install a CUDA build.')
    torch.set_num_threads(1)
    plan = make_plan(options)
    options.out.mkdir(parents=True, exist_ok=False)
    save_json(options.out / 'input_manifest.json', plan)
    handlers[options.command](plan, options.out, torch.device(options.device), options)


if __name__ == '__main__':
    main()
