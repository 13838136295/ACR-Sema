"""Shared helpers used by the paper protocols."""
import hashlib
import json
import os
import random
from functools import partial
from pathlib import Path

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from _vendor.dchl.dataset import collate_fn_4sq
from train_head import Ranker, predict, tensors

CUTOFFS = (1, 5, 10, 20)
METRICS = tuple(f'{name}@{k}' for name in ('Recall', 'NDCG') for k in CUTOFFS)


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def seed_all(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)


def split_ids(data,dataset):
    ordered=sorted(range(len(data)),key=lambda i:hashlib.sha256(f'20261110:personal-main:{dataset}:{data.user_list[i]}'.encode()).hexdigest())
    n=max(1,round(.2*len(ordered)))
    return sorted(ordered[n:]),sorted(ordered[:n])


def loader(data,ids,seed,shuffle=False,*,batch_size=200):
    return DataLoader(Subset(data,ids),batch_size=batch_size,shuffle=shuffle,
        generator=torch.Generator().manual_seed(seed),collate_fn=partial(collate_fn_4sq,padding_value=data.num_pois))


def save_json(path, payload):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf8')
    temporary.replace(path)


def manifest(path):
    return {'path': str(path.resolve()), 'sha256': digest(path)}


def verify_file(record):
    path = Path(record['path'])
    if digest(path) != record['sha256']:
        raise RuntimeError(f'Frozen file changed: {path}')
    return path


def pool_features(evidence, histories, scores, pool):
    rows = [evidence.query(user, scores[user], pool=pool, query_history=histories[user])
            for user in range(len(histories))]
    columns = ('candidates', 'base', 'temporal', 'spectral', 'base_top100', 'contextual')
    return {name: np.stack([row[i] for row in rows]) for i, name in enumerate(columns)}


def head_predictions(record, features):
    saved = torch.load(verify_file(record), map_location='cpu', weights_only=True)
    ids = features['candidates']
    x, base, seen = tensors(features, ids.shape[1], saved['feature'])
    x = ((x - saved['mu']) / saved['sd']).clamp(-8, 8)
    head = Ranker(x.shape[-1], saved['policy'])
    head.load_state_dict(saved['model'])
    return predict(head, x, base, seen, np.arange(len(ids)), ids)


def read_json(path):
    return json.loads(path.read_text(encoding='utf8'))


def per_query(ranks):
    hits = ranks[:, None] <= CUTOFFS
    gains = hits / np.log2(ranks[:, None] + 1)
    return np.column_stack((hits, gains))


def resample_mean(change):
    rng = np.random.default_rng(20261111)
    draws = [change[rng.integers(len(change), size=(100, len(change)))].mean(1) for _ in range(40)]
    low, high = np.quantile(np.concatenate(draws), (0.025, 0.975))
    return float(change.mean()), float(low), float(high)
