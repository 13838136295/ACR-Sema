"""Apply the fitted adaptive heads to a cached ACR-Sema candidate list."""

import argparse
from pathlib import Path

import numpy as np
import torch

from fit import CITIES, predict, reranked, tensors


def score(city, path, checkpoint, output):
    with np.load(path, allow_pickle=False) as file:
        items, features, user = (file[key] for key in ('items', 'features', 'user'))
    if items.shape != features.shape[:2] or features.shape[2] != 43:
        raise ValueError('Expected aligned POI IDs and 43 features per candidate')
    if len(items) != len(user) or not np.all((items >= 0).sum(1) >= 20):
        raise ValueError('Every query must have a user ID and at least 20 candidates')
    data = {'items': items, 'features': features, 'user': user,
            'city': np.full(len(user), CITIES.index(city)), 'target_index': np.full(len(user), -1)}
    head_input = tensors(data)
    weights = torch.load(checkpoint, weights_only=True)
    probabilities = np.mean([predict(head_input, np.arange(len(user)), 'residual', head)
                             for head in weights], axis=0)
    order = reranked(data, probabilities, 'replace')
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, user=user, poi=np.take_along_axis(items, order, axis=1),
                        probability=np.take_along_axis(probabilities, order, axis=1))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('city', choices=CITIES)
    parser.add_argument('features', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--checkpoint', type=Path, default=Path(__file__).with_name('model.pt'))
    args = parser.parse_args()
    score(args.city, args.features, args.checkpoint, args.output)
