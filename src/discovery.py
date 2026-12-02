"""Discovery candidates and bias-free ranking."""
import hashlib
import numpy as np
import torch
from scipy.sparse import coo_matrix
from scipy.spatial import cKDTree
from torch import nn

WIDTH = 96


def stable_key(prefix, value):
    return hashlib.sha256(f'{prefix}:{value}'.encode()).digest()


def unit_rows(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)


def probability(x):
    return x / max(float(x.sum()), 1e-12)


def top_ids(score, eligible, width=WIDTH):
    order = np.argsort(-score, kind='stable')
    return order[eligible[order]][:width]


def unique_pool(sources, fallback):
    chosen = list(dict.fromkeys(int(i) for source in sources for i in source))[:WIDTH]
    used = set(chosen)
    for item in fallback:
        if len(chosen) == WIDTH:
            break
        if int(item) not in used:
            chosen.append(int(item))
            used.add(int(item))
    if len(chosen) != WIDTH:
        raise ValueError('Too few eligible candidates')
    return np.asarray(chosen, dtype=np.int32)


class Catalog:
    def __init__(self, coords, text, category, subcategory):
        self.n = len(coords)
        self.latlon = np.radians(coords.astype(np.float64))
        lat, lon = self.latlon.T
        self.xyz = np.column_stack((np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)))
        self.category = category
        self.subcategory = subcategory
        rng = np.random.default_rng(825)
        projection = rng.standard_normal((text.shape[1], 64), dtype=np.float32) / np.float32(8)
        self.text = unit_rows(text @ projection)
        distances, neighbors = cKDTree(self.xyz).query(self.xyz, k=41)
        ids = np.repeat(np.arange(self.n), neighbors.shape[1])
        peer = neighbors.ravel()
        keep = ids != peer
        ids, peer = ids[keep], peer[keep]
        km = 12742 * np.arcsin(np.minimum(distances.ravel()[keep] / 2, 1))
        similarity = self.similarity_pair(ids, peer)
        weights = (np.exp(-km / .7) * (.15 + similarity.clip(0, 1) ** 2)).astype(np.float32)
        total = np.bincount(ids, weights=weights, minlength=self.n)
        weights = weights / np.maximum(total[ids], 1e-12)
        self.neighbors = coo_matrix((weights.astype(np.float32), (ids, peer)),
                                    shape=(self.n, self.n)).tocsr()

    def similarity_pair(self, a, b):
        cosine = (self.text[a] * self.text[b]).sum(-1)
        return (.65 * cosine + .20 * (self.category[a] == self.category[b])
                + .15 * (self.subcategory[a] == self.subcategory[b]))

    def distance(self, anchors):
        chords = np.linalg.norm(self.xyz[anchors, None] - self.xyz[None], axis=-1)
        return (12742 * np.arcsin(np.minimum(chords / 2, 1))).astype(np.float32)


class Population:
    def __init__(self, catalog, histories, users, hidden=None):
        self.catalog = catalog
        self.hidden = np.zeros(catalog.n, dtype=bool) if hidden is None else hidden
        visits, user_rows, items, rows, cols = [], [], [], [], []
        for i, uid in enumerate(users):
            sequence = histories[uid]
            visible = ~self.hidden[sequence]
            visits.append(sequence[visible])
            unique = np.unique(sequence[visible])
            user_rows.append(np.full(len(unique), i, dtype=np.int32))
            items.append(unique)
            # Drop edges incident to hidden POIs without creating artificial transitions.
            valid = visible[:-1] & visible[1:]
            rows.append(sequence[:-1][valid])
            cols.append(sequence[1:][valid])
        a, b = np.concatenate(rows), np.concatenate(cols)
        self.edges = coo_matrix((np.ones(len(a), dtype=np.float32), (a, b)),
                                shape=(catalog.n, catalog.n)).tocsr()
        self.support = np.bincount(np.concatenate(visits), minlength=catalog.n).astype(np.float32)
        x, y = np.concatenate(user_rows), np.concatenate(items)
        self.visits = coo_matrix((np.ones(len(x), dtype=np.float32), (x, y)),
                                 shape=(len(users), catalog.n)).tocsr()
        self.user_size = np.asarray(self.visits.sum(1)).ravel().clip(1)
        assert not self.support[self.hidden].any()

    def transition(self, anchor):
        return probability(self.edges[anchor].toarray().ravel())

    def candidates(self, history, known_history=None):
        catalog = self.catalog
        last = history[-1]
        recent = history[-8:]
        eligible = np.ones(catalog.n, dtype=bool)
        known_history = history if known_history is None else known_history
        eligible[np.unique(known_history)] = False
        d = catalog.distance(recent)
        distance = d[-1]
        minimum = d.min(0)
        radius = np.clip(.4 + np.median(d[-1, recent]), .4, 4.)
        spatial = -.65 * np.log1p(distance / radius) - .9 * np.log1p(minimum / radius)
        popularity = np.log1p(self.support)
        geographic = spatial + .55 * popularity
        direct = self.transition(last)
        recent_transition = np.zeros(catalog.n, dtype=np.float32)
        for lag, anchor in enumerate(recent[-3:][::-1]):
            recent_transition += (.55 ** lag) * self.transition(anchor)
        neighbor = catalog.neighbors[last]
        backed = np.zeros_like(direct)
        for peer, weight in zip(neighbor.indices, neighbor.data):
            backed += weight * self.transition(peer)
        support = float(self.edges[last].sum())
        transition = probability((support * direct + 10 * backed + 5 * recent_transition) / (support + 15))

        affinity = np.zeros(catalog.n, dtype=np.float32)
        np.add.at(affinity, recent, np.geomspace(.3, 1., len(recent)).astype(np.float32))
        other = self.visits @ affinity
        co_visit = probability(np.asarray(self.visits.T @ (other ** 2 / np.sqrt(self.user_size))).ravel())
        anchors = top_ids(transition + .35 * co_visit, (transition + co_visit) > 0, 24)
        bridge = np.asarray(catalog.neighbors[anchors].T @ (transition[anchors] + .35 * co_visit[anchors])).ravel()
        text_last = catalog.text @ catalog.text[last]
        text_recent = catalog.text @ unit_rows(catalog.text[recent].mean(0))
        semantic = .6 * text_recent + .4 * (catalog.category == catalog.category[last])
        metadata = spatial + .9 * semantic + .8 * np.log1p(bridge * 1000)
        graph = geographic + np.log1p((transition + .2 * co_visit) * 1000)
        pool = unique_pool([top_ids(geographic, eligible, 24), top_ids(graph, eligible, 24),
                            top_ids(co_visit, eligible, 24), top_ids(metadata, eligible, 24)],
                           top_ids(geographic, eligible))
        features = np.stack([
            geographic, spatial, popularity, np.log1p(distance), np.log1p(minimum),
            np.log1p(d.mean(0)), text_last, text_recent, semantic,
            catalog.category == catalog.category[last], catalog.subcategory == catalog.subcategory[last],
            np.log1p(direct * 1000), np.log1p(recent_transition * 1000), np.log1p(backed * 1000),
            np.log1p(transition * 1000), np.log1p(co_visit * 1000), np.log1p(bridge * 1000),
            graph, metadata, np.full(catalog.n, np.log1p(support)),
        ], axis=1).astype(np.float32)
        return eligible, pool, features, {'geography': geographic, 'graph': graph,
                                           'metadata_only': spatial + .9 * semantic, 'metadata_bridge': metadata}


def fit_head(catalog, histories, labels, fit_ids):
    ordered = sorted(fit_ids, key=lambda uid: stable_key('novel-fit', uid))
    train_x, train_y = [], []
    supervised_queries = 0
    for fold in range(3):
        held = ordered[fold::3]
        references = sorted(set(ordered) - set(held))
        population = Population(catalog, histories, references)
        for uid in held:
            sequence = histories[uid]
            positions = sorted({max(4, int(len(sequence) * p)) for p in (.40, .65, .85)})
            prefixes = [(sequence[:i], int(sequence[i])) for i in positions if i < len(sequence)]
            prefixes.append((sequence, labels[uid]))
            for history, target in prefixes:
                if target in history:
                    continue
                supervised_queries += 1
                _, pool, x, _ = population.candidates(history)
                where = np.flatnonzero(pool == target)
                if len(where):
                    train_x.append(x[pool])
                    train_y.append(int(where[0]))
    x = torch.tensor(np.stack(train_x))
    y = torch.tensor(train_y, dtype=torch.long)
    mean = x.mean((0, 1))
    scale = x.std((0, 1)).clamp_min(.05)
    x = ((x - mean) / scale).clamp(-8, 8)
    model = nn.Linear(x.shape[-1], 1, bias=False)
    nn.init.zeros_(model.weight)
    opt = torch.optim.AdamW(model.parameters(), lr=.018, weight_decay=.02)
    rng = np.random.default_rng(2024)
    for _ in range(25):
        for rows in np.array_split(rng.permutation(len(y)), max(1, (len(y) + 63) // 64)):
            opt.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(model(x[rows]).squeeze(-1), y[rows])
            loss.backward()
            opt.step()
    return model.weight.detach().numpy()[0], mean.numpy(), scale.numpy(), supervised_queries, len(y)
