"""Scoring and aggregation for the original DCHL benchmark."""
from functools import partial
import numpy as np
import torch
from _vendor.dchl.dataset import collate_fn_4sq
from protocol_utils import METRICS, per_query, seed_all

EVAL_SEED = 2024


@torch.no_grad()
def score(model, test, args):
    model.eval()
    seed_all(EVAL_SEED)
    loader = torch.utils.data.DataLoader(test, batch_size=args.batch_size, shuffle=True,
                                         collate_fn=partial(collate_fn_4sq, padding_value=test.num_pois))
    scores = np.empty((test.num_users, test.num_pois), dtype=np.float32)
    batches = np.full(test.num_users, -1, dtype=np.int32)
    for index, batch in enumerate(loader):
        batch.pop('label')
        ids = batch['user_idx'].cpu().numpy()
        scores[ids] = model(test, batch, compute_loss=False)[0].cpu().numpy()
        batches[ids] = index
    assert np.isfinite(scores).all() and (batches >= 0).all()
    return scores, batches


def score_metrics(rank, seen, batch):
    values = per_query(rank)
    result = {'query': dict(zip(METRICS, values.mean(0))),
              'batch': dict(zip(METRICS, np.stack([values[batch == b].mean(0)
                                                  for b in np.unique(batch)]).mean(0)))}
    for group, mask in (('revisit', seen), ('discovery', ~seen)):
        result[group] = dict(zip(METRICS, values[mask].mean(0)))
    return result
