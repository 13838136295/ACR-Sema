"""Load semantic features and build observed successor statistics."""

import json
import os
import sys

import numpy as np
import torch
from scipy.sparse import coo_matrix, csr_matrix

from _vendor.dchl.dataset import POIDataset


ATTR_NPZ_KEYS = {
    "main": "attr_main",
    "sub": "attr_sub",
    "style": "attr_style",
    "func": "attr_func",
    "price": "attr_price",
    "time": "attr_time",
}


class CatalogDataset(POIDataset):
    """A POI snapshot with cached language-model features."""

    def __init__(self, data_filename, pois_coos_filename, num_users, num_pois,
                 padding_idx, args, device, semantic_path):
        super().__init__(
            data_filename, pois_coos_filename, num_users, num_pois,
            padding_idx, args, device)

        if not os.path.exists(semantic_path):
            raise FileNotFoundError(
                "语义特征文件不存在: {}；请先运行 语义隐状态导出.py".format(semantic_path))
        data = np.load(semantic_path, allow_pickle=False)
        # The export places the vocabularies beside the cache.
        vocab_path = semantic_path.replace(".npz", "_属性词表.json")
        with open(vocab_path, "r", encoding="utf-8") as f:
            vocabs = json.load(f)

        self.attr_names = ["main", "sub", "style", "func", "price", "time"]
        self.vocab_sizes = {a: len(vocabs[a]) for a in self.attr_names}
        self.attr_vocabs = vocabs

        self.attr_ids = {}
        for a in self.attr_names:
            ids = torch.from_numpy(data[ATTR_NPZ_KEYS[a]].astype(np.int64)).to(device)
            if ids.size(0) != num_pois:
                raise ValueError("语义特征 POI 数量 {} 与数据集 {} 不一致".format(
                    ids.size(0), num_pois))
            if ids.ndim != 1 or ids.min() < 0 or ids.max() >= self.vocab_sizes[a]:
                raise ValueError(f'Invalid {a} attribute indices')
            self.attr_ids[a] = ids

        text_hidden = torch.from_numpy(data["text_hidden"].astype(np.float32)).to(device)
        self.text_hidden = text_hidden
        self.text_mask = torch.from_numpy(data["text_mask"].astype(np.float32)).to(device)
        self.d_llm = text_hidden.size(1)
        if self.text_hidden.shape != (num_pois, self.d_llm) or self.text_mask.shape != (num_pois,):
            raise ValueError('Text cache shape does not match POI catalog')
        if not torch.isfinite(self.text_hidden).all() or not torch.isfinite(self.text_mask).all():
            raise ValueError('Nonfinite semantic features')
        if not ((self.text_mask == 0) | (self.text_mask == 1)).all():
            raise ValueError('Text mask must be binary')
        if set(self.sessions_dict) != set(range(num_users)) or set(self.labels_dict) != set(range(num_users)):
            raise ValueError('User IDs must match the zero-based user catalog')
        for user, history in self.users_trajs_dict.items():
            if not history or min(history) < 0 or max(history) >= num_pois:
                raise ValueError(f'Invalid POI history for user {user}')
            if not 0 <= self.labels_dict[user] < num_pois:
                raise ValueError(f'Invalid target POI for user {user}')
        data.close()

        self.poi_coords = torch.tensor(
            [self.pois_coos_dict[i] for i in range(num_pois)],
            dtype=torch.float32, device=device)

        n_text = int(self.text_mask.sum().item())
        print("[Semantics] Cache: {} | POIs with text: {}/{} ({:.1f}%) | text width: {}".format(
            os.path.basename(semantic_path), n_text, num_pois,
            100.0 * n_text / num_pois, self.d_llm))

        # Successor context uses trajectories in this snapshot.
        self.causal_min_count = getattr(args, 'causal_min_count', 2)
        self._build_causal_sets(num_pois)

    def _build_causal_sets(self, num_pois):
        """Collect frequent adjacent successors and geographical controls from the snapshot."""
        src_list, tar_list = [], []
        for user, traj in self.users_trajs_dict.items():
            for k in range(len(traj) - 1):
                src_list.append(traj[k])
                tar_list.append(traj[k + 1])
        if not src_list:
            print("[History] No adjacent transitions")
            self.causal_succ_idx = torch.full((num_pois, 10), -1, dtype=torch.long, device=self.device)
            self.causal_ctrl_idx = torch.full((num_pois, 10), -1, dtype=torch.long, device=self.device)
            return
        src_arr = np.array(src_list, dtype=np.int32)
        tar_arr = np.array(tar_list, dtype=np.int32)
        unique_edges, counts = np.unique(
            np.stack([src_arr, tar_arr], axis=1), axis=0, return_counts=True)
        coo = coo_matrix(
            (counts.astype(np.float32),
             (unique_edges[:, 0], unique_edges[:, 1])),
            shape=(num_pois, num_pois))

        n_edges = len(unique_edges)
        n_unique_poi_with_succ = len(np.unique(unique_edges[:, 0]))
        print("[History] {} distinct adjacent transitions and {} POIs with successors".format(
            n_edges, n_unique_poi_with_succ))

        csr = coo.tocsr()
        succ_idx = np.full((num_pois, 10), -1, dtype=np.int64)
        for i in range(num_pois):
            row = csr.getrow(i)
            if row.nnz == 0:
                continue
            mask = row.data >= self.causal_min_count
            if mask.sum() == 0:
                continue
            cols = row.indices[mask]
            vals = row.data[mask]
            order = np.argsort(-vals)[:10]
            n_take = min(len(order), 10)
            succ_idx[i, :n_take] = cols[order]

        n_eligible = (succ_idx[:, 0] >= 0).sum()
        print("[History] {}/{} POIs ({:.1f}%) have qualifying successors (min_count={})".format(
            n_eligible, num_pois, 100.0 * n_eligible / num_pois, self.causal_min_count))

        succ_freq = np.zeros((num_pois, 10), dtype=np.float32)
        for i in range(num_pois):
            row = csr.getrow(i)
            if row.nnz == 0:
                continue
            mask = row.data >= self.causal_min_count
            if mask.sum() == 0:
                continue
            cols = row.indices[mask]
            vals = row.data[mask]
            order = np.argsort(-vals)[:10]
            n_take = min(len(order), 10)
            for j in range(n_take):
                succ_freq[i, j] = vals[order[j]]
        row_sums = succ_freq.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1.0
        succ_freq = succ_freq / row_sums

        geo_adj = self.poi_geo_adj
        ctrl_idx = np.full((num_pois, 10), -1, dtype=np.int64)
        succ_set = [set(succ_idx[i][succ_idx[i] >= 0].tolist()) for i in range(num_pois)]
        for i in range(num_pois):
            row = geo_adj.getrow(i)
            if row.nnz == 0:
                continue
            candidates = row.indices.tolist()
            candidates = [c for c in candidates if c != i and c not in succ_set[i]]
            np.random.shuffle(candidates)
            n_take = min(len(candidates), 10)
            if n_take > 0:
                ctrl_idx[i, :n_take] = np.array(candidates[:n_take], dtype=np.int64)

        n_ctrl = (ctrl_idx[:, 0] >= 0).sum()
        print("[History] {}/{} POIs have geographic controls".format(n_ctrl, num_pois))

        self.causal_succ_idx = torch.from_numpy(succ_idx).to(self.device)
        self.causal_ctrl_idx = torch.from_numpy(ctrl_idx).to(self.device)
        self.causal_succ_freq = torch.from_numpy(succ_freq).to(self.device)
