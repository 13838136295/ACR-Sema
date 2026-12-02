"""Auxiliary catalog scorer for cross-fitted revisit training."""
import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F
from personal_spectrum import PersonalSpectrum

from _vendor.dchl.model import (
    MultiViewHyperConvNetwork,
    GeoConvNetwork,
    DirectedHyperConvNetwork,
)

ATTR_NAMES = ["main", "sub", "style", "func", "price", "time"]


class RevisitOOFScorer(nn.Module):
    def __init__(self, num_users, num_pois, vocab_sizes, d_llm, args, device):
        super().__init__()

        self.num_users = num_users
        self.num_pois = num_pois
        self.args = args
        self.device = device
        self.emb_dim = args.emb_dim
        self.d_llm = d_llm
        self.ssl_temp = args.temperature
        self.rec_tau = args.temperature
        self.dropout_p = args.dropout

        self.user_embedding = nn.Embedding(num_users, self.emb_dim)
        self.poi_embedding = nn.Embedding(num_pois + 1, self.emb_dim, padding_idx=num_pois)
        nn.init.xavier_uniform_(self.user_embedding.weight)
        nn.init.xavier_uniform_(self.poi_embedding.weight)
        with torch.no_grad():
            # Padding must remain zero before history encoding.
            self.poi_embedding.weight[self.num_pois].fill_(0.0)

        self.mv_hconv_network = MultiViewHyperConvNetwork(args.num_mv_layers, args.emb_dim, 0, device)
        self.geo_conv_network = GeoConvNetwork(args.num_geo_layers, args.dropout)
        self.di_hconv_network = DirectedHyperConvNetwork(args.num_di_layers, device, args.dropout)

        self.hyper_gate = nn.Sequential(nn.Linear(args.emb_dim, 1), nn.Sigmoid())
        self.gcn_gate = nn.Sequential(nn.Linear(args.emb_dim, 1), nn.Sigmoid())
        self.trans_gate = nn.Sequential(nn.Linear(args.emb_dim, 1), nn.Sigmoid())

        self.w_gate_geo = nn.Parameter(torch.FloatTensor(args.emb_dim, args.emb_dim))
        self.b_gate_geo = nn.Parameter(torch.FloatTensor(1, args.emb_dim))
        self.w_gate_seq = nn.Parameter(torch.FloatTensor(args.emb_dim, args.emb_dim))
        self.b_gate_seq = nn.Parameter(torch.FloatTensor(1, args.emb_dim))
        self.w_gate_col = nn.Parameter(torch.FloatTensor(args.emb_dim, args.emb_dim))
        self.b_gate_col = nn.Parameter(torch.FloatTensor(1, args.emb_dim))
        for w in (self.w_gate_geo, self.w_gate_seq, self.w_gate_col):
            nn.init.xavier_normal_(w.data)
        for b in (self.b_gate_geo, self.b_gate_seq, self.b_gate_col):
            nn.init.xavier_normal_(b.data)

        self.attr_embeddings = nn.ModuleDict({
            a: nn.Embedding(vocab_sizes[a], self.emb_dim, padding_idx=0)
            for a in ATTR_NAMES
        })
        for emb in self.attr_embeddings.values():
            nn.init.xavier_uniform_(emb.weight)
            with torch.no_grad():
                emb.weight[0].fill_(0.0)

        self.ms_fuse = nn.Linear(2 * self.emb_dim, 2)
        self.aux_fuse = nn.Linear(4 * self.emb_dim, 4)
        self.alpha_layer = nn.Linear(6 * self.emb_dim, 1)

        self.attr_mode = getattr(args, "attr_mode", "residual")
        self.attr_proj = nn.Linear(self.emb_dim, self.emb_dim)
        if self.attr_mode in ("gate_ln", "gate"):
            self.attr_gate = nn.Linear(2 * self.emb_dim, self.emb_dim)
        elif self.attr_mode == "scalar":
            self.attr_gate = nn.Linear(2 * self.emb_dim, 1)
        if self.attr_mode == "gate_ln":
            self.attr_norm = nn.LayerNorm(self.emb_dim)

        self.text_floor = 0.0
        self.text_proj = nn.Sequential(
            nn.Linear(self.d_llm, 256),
            nn.LayerNorm(256),
            nn.ReLU(),
            nn.Dropout(self.dropout_p),
            nn.Linear(256, self.emb_dim),
            nn.LayerNorm(self.emb_dim),
        )
        self.quality_net = nn.Sequential(
            nn.Linear(7 * self.emb_dim, 256),
            nn.ReLU(),
            nn.Dropout(self.dropout_p),
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Dropout(self.dropout_p),
            nn.Linear(64, 1),
        )
        self.text_fuse_gate = nn.Sequential(
            nn.Linear(2 * self.emb_dim, self.emb_dim),
            nn.ReLU(),
            nn.Linear(self.emb_dim, 1),
        )

        self.attr_classifiers = nn.ModuleDict({
            a: nn.Linear(self.emb_dim, vocab_sizes[a])
            for a in ATTR_NAMES
        })
        self.text_attr_classifiers = nn.ModuleDict({
            a: nn.Linear(self.emb_dim, vocab_sizes[a])
            for a in ATTR_NAMES
        })

        self.spectral_scale = float(getattr(args, "lambda_spectral", 0.5))
        self.lambda_cf = float(getattr(args, "lambda_cf", 0.0))
        self.cf_margin = float(getattr(args, "cf_margin", 0.02))
        self.use_causal_gate = int(getattr(args, "use_causal_gate", 1))
        self.shuffle_causal_dir = int(getattr(args, "shuffle_causal_dir", 0))

        self.anti_shortcut_k = getattr(args, "anti_shortcut_k", 5)
        self.anti_shortcut_margin = getattr(args, "anti_shortcut_margin", 1.0)

        self.aug_mask_rate = float(getattr(args, "aug_mask_rate", 0.2))
        self.lambda_seq_cl = float(getattr(args, "lambda_seq_cl", 0.05))

        self.dropout = nn.Dropout(self.dropout_p)
        self.personal_spectrum = PersonalSpectrum(self.emb_dim,
            window=getattr(args,"personal_window",64),
            mode=getattr(args,"spectral_control","shared"),
            temperature=getattr(args,"band_temperature",.02))

    def cal_loss_infonce(self, emb1, emb2):
        logits = torch.mm(emb1, emb2.T) / self.ssl_temp
        targets = torch.arange(logits.size(0), device=logits.device)
        return F.cross_entropy(logits, targets)

    def _cl_side(self, e_hg, e_geo, e_seq):
        """Average the directional contrastive losses over all three view pairs."""
        n_hg = F.normalize(e_hg, p=2, dim=1)
        n_geo = F.normalize(e_geo, p=2, dim=1)
        n_seq = F.normalize(e_seq, p=2, dim=1)
        loss = (self.cal_loss_infonce(n_hg, n_geo)
                + self.cal_loss_infonce(n_hg, n_seq)
                + self.cal_loss_infonce(n_geo, n_seq)) / 3.0
        return loss

    def cal_loss_text_align(self, t_batch, p_str_batch):
        """Align projected descriptions and structural POI vectors with symmetric InfoNCE."""
        n_t = F.normalize(t_batch, p=2, dim=1)
        n_s = F.normalize(p_str_batch, p=2, dim=1)
        return 0.5 * (self.cal_loss_infonce(n_t, n_s)
                      + self.cal_loss_infonce(n_s, n_t))

    def cal_loss_text_attr(self, t_batch, attr_ids_batch):
        """Predict known attributes from projected descriptions."""
        total = 0.0
        for a in ATTR_NAMES:
            logits = self.text_attr_classifiers[a](t_batch)
            target = attr_ids_batch[a]
            mask = target > 0
            if mask.sum() == 0:
                continue
            total = total + F.cross_entropy(logits[mask], target[mask])
        return total / len(ATTR_NAMES)

    def cal_loss_causal(self, prediction, prediction_cf, last_pois, dataset):
        """Compare score changes for observed successors and geographical controls after masking the last visit."""
        delta = prediction - prediction_cf
        B = delta.size(0)
        succ_vals = []
        ctrl_vals = []
        for b in range(B):
            poi = last_pois[b].item()
            if poi < 0 or poi >= self.num_pois:
                continue
            succ = dataset.causal_succ_idx[poi]
            ctrl = dataset.causal_ctrl_idx[poi]
            succ_v = succ[succ >= 0]
            ctrl_v = ctrl[ctrl >= 0]
            if len(succ_v) > 0 and len(ctrl_v) > 0:
                succ_vals.append(delta[b, succ_v].mean())
                ctrl_vals.append(delta[b, ctrl_v].mean())
        if not succ_vals:
            return prediction.new_zeros(()), 0.0, 0.0
        mean_succ = torch.stack(succ_vals).mean()
        mean_ctrl = torch.stack(ctrl_vals).mean()
        loss = F.relu(self.cf_margin - (mean_succ - mean_ctrl)).mean()
        return loss, float(mean_succ.detach()), float(mean_ctrl.detach())

    def cal_loss_aux(self, p_final_batch, attr_ids_batch):
        """Average auxiliary classification losses over the six attributes."""
        total = 0.0
        for a in ATTR_NAMES:
            logits = self.attr_classifiers[a](p_final_batch)
            target = attr_ids_batch[a]
            mask = target > 0
            if mask.sum() == 0:
                continue
            total = total + F.cross_entropy(logits[mask], target[mask])
        return total / len(ATTR_NAMES)

    def cal_loss_anti_shortcut(self, prediction, target, p_final):
        """Apply a ranking margin against POIs with similar representations."""
        B = prediction.size(0)
        t_emb = p_final[target]
        sim = F.cosine_similarity(t_emb.unsqueeze(1), p_final.unsqueeze(0), dim=2)
        sim.scatter_(1, target.unsqueeze(1), -1.0)
        k = min(self.anti_shortcut_k, sim.size(1) - 1)
        _, topk_idx = sim.topk(k, dim=1)
        neg_scores = prediction.gather(1, topk_idx)
        t_scores = prediction.gather(1, target.unsqueeze(1))
        loss = F.relu(neg_scores - t_scores + self.anti_shortcut_margin).mean()
        return loss

    def cal_loss_seq_simclr(self, u_original, u_augmented):
        """Align original and masked histories with symmetric InfoNCE."""
        n_orig = F.normalize(u_original, p=2, dim=1)
        n_aug = F.normalize(u_augmented, p=2, dim=1)
        return 0.5 * (self.cal_loss_infonce(n_orig, n_aug)
                      + self.cal_loss_infonce(n_aug, n_orig))

    def _compute_causal_dir(self, user_seq, seq_mask, p_str, dataset):
        """Pool the normalized successor context for each last valid POI."""
        seq_lengths = seq_mask.sum(dim=1).long()
        last_pos = (seq_lengths - 1).clamp(min=0)
        batch_idx = torch.arange(user_seq.size(0), device=user_seq.device)
        last_pois = user_seq[batch_idx, last_pos]
        N = self.num_pois
        valid_last = ((last_pois >= 0) & (last_pois < N)).float().unsqueeze(1)
        A_clamped = last_pois.clamp(min=0, max=N - 1)
        succ_idx = dataset.causal_succ_idx[A_clamped]
        succ_freq = dataset.causal_succ_freq[A_clamped]
        valid_succ = (succ_idx >= 0).float()
        w = succ_freq * valid_succ
        w_denom = w.sum(dim=1, keepdim=True).clamp(min=1e-8)
        w = w / w_denom
        e_last = self.poi_embedding(A_clamped)
        succ_emb = p_str[succ_idx.clamp(min=0)]
        causal_dir = ((succ_emb - e_last.unsqueeze(1)) * w.unsqueeze(-1)).sum(dim=1)
        has_succ = valid_succ.sum(dim=1, keepdim=True).clamp(min=0.0, max=1.0)
        causal_dir = causal_dir * has_succ * valid_last
        causal_dir = F.normalize(causal_dir, dim=1)
        if self.use_causal_gate == 0:
            causal_dir = torch.zeros_like(causal_dir)
        if self.shuffle_causal_dir:
            perm = torch.randperm(causal_dir.size(0), device=causal_dir.device)
            causal_dir = causal_dir[perm]
        return causal_dir, has_succ

    def forward(self, dataset, batch, compute_loss=None):
        if compute_loss is None:
            compute_loss = self.training
        poi_init = self.poi_embedding.weight[:-1]
        geo_gate_pois = poi_init * torch.sigmoid(poi_init @ self.w_gate_geo + self.b_gate_geo)
        seq_gate_pois = poi_init * torch.sigmoid(poi_init @ self.w_gate_seq + self.b_gate_seq)
        col_gate_pois = poi_init * torch.sigmoid(poi_init @ self.w_gate_col + self.b_gate_col)

        hg_pois = self.mv_hconv_network(col_gate_pois, dataset.pad_all_train_sessions,
                                        dataset.HG_up, dataset.HG_pu)
        geo_pois = self.geo_conv_network(geo_gate_pois, dataset.poi_geo_graph)
        seq_pois = self.di_hconv_network(seq_gate_pois, dataset.HG_poi_src, dataset.HG_poi_tar)

        hg_users = torch.sparse.mm(dataset.HG_up, hg_pois)
        geo_users = torch.sparse.mm(dataset.HG_up, geo_pois)
        seq_users = torch.sparse.mm(dataset.HG_up, seq_pois)
        user_idx = batch["user_idx"]
        hg_batch_users = hg_users[user_idx]
        geo_batch_users = geo_users[user_idx]
        seq_batch_users = seq_users[user_idx]

        loss_cl_user = poi_init.new_zeros(())
        loss_cl_poi = poi_init.new_zeros(())
        if compute_loss:
            loss_cl_user = self._cl_side(hg_batch_users, geo_batch_users, seq_batch_users)
            # Repeated targets would create false negatives in the POI contrastive loss.
            poi_batch = batch["label"].to(poi_init.device).unique()
            loss_cl_poi = self._cl_side(hg_pois[poi_batch], geo_pois[poi_batch], seq_pois[poi_batch])

        norm_hg_pois = F.normalize(hg_pois, p=2, dim=1)
        norm_geo_pois = F.normalize(geo_pois, p=2, dim=1)
        norm_seq_pois = F.normalize(seq_pois, p=2, dim=1)
        hyper_coef = self.hyper_gate(hg_batch_users)
        geo_coef = self.gcn_gate(geo_batch_users)
        trans_coef = self.trans_gate(seq_batch_users)
        u_f = (hyper_coef * hg_batch_users
               + geo_coef * geo_batch_users
               + trans_coef * seq_batch_users)
        # The masked history view shares the base structural representation.
        u_f_base = u_f

        p_str = norm_hg_pois + norm_geo_pois + norm_seq_pois

        e = {a: self.attr_embeddings[a](dataset.attr_ids[a]) for a in ATTR_NAMES}

        w_ms = F.softmax(self.ms_fuse(torch.cat([e["main"], e["sub"]], dim=1)), dim=1)
        f_main_sub = w_ms[:, 0:1] * e["main"] + w_ms[:, 1:2] * e["sub"]

        w_aux = F.softmax(self.aux_fuse(
            torch.cat([e["style"], e["func"], e["price"], e["time"]], dim=1)), dim=1)
        f_aux = (w_aux[:, 0:1] * e["style"] + w_aux[:, 1:2] * e["func"]
                 + w_aux[:, 2:3] * e["price"] + w_aux[:, 3:4] * e["time"])

        alpha = torch.sigmoid(self.alpha_layer(
            torch.cat([e[a] for a in ATTR_NAMES], dim=1)))
        f_attrs = alpha * f_main_sub + (1.0 - alpha) * f_aux

        attr_feat = self.attr_proj(f_attrs)
        if self.attr_mode == "gate_ln":
            attr_gate = torch.sigmoid(self.attr_gate(torch.cat([p_str, f_attrs], dim=1)))
            p_attr = self.attr_norm(p_str + attr_gate * attr_feat)
        elif self.attr_mode == "gate":
            attr_gate = torch.sigmoid(self.attr_gate(torch.cat([p_str, f_attrs], dim=1)))
            p_attr = p_str + attr_gate * attr_feat
        elif self.attr_mode == "scalar":
            attr_gate = torch.sigmoid(self.attr_gate(torch.cat([p_str, f_attrs], dim=1)))
            p_attr = p_str + attr_gate * attr_feat
        else:
            p_attr = p_str + attr_feat

        t = self.text_proj(dataset.text_hidden)
        t = t / (self.emb_dim ** 0.5)
        q_input = torch.cat([t] + [e[a] for a in ATTR_NAMES], dim=1)
        q_raw = torch.sigmoid(self.quality_net(q_input))
        floor = float(self.text_floor)
        q = floor + (1.0 - floor) * q_raw
        q = q * dataset.text_mask.unsqueeze(1)
        w_t = torch.sigmoid(self.text_fuse_gate(torch.cat([p_attr, t], dim=1)))
        c_text = q * t
        # The description contribution has effective weight q²w_t.
        w_tilde = q * w_t
        p_final = p_attr * (1.0 - w_tilde) + c_text * w_tilde

        user_seq = dataset.pad_all_train_sessions[user_idx]
        seq_mask = (user_seq != self.num_pois).float()
        raw_seq_emb = self.poi_embedding(user_seq)
        raw_profile=(raw_seq_emb*seq_mask[:,:,None]).sum(1)/seq_mask.sum(1,keepdim=True).clamp_min(1)
        residual_budget=raw_profile.norm(dim=1,keepdim=True)
        semantic_catalog=torch.cat([F.normalize(p_final,dim=1),p_final.new_zeros(1,self.emb_dim)],0)
        seq_emb = semantic_catalog[user_seq]
        causal_dir, has_succ = self._compute_causal_dir(user_seq, seq_mask, p_str, dataset)
        residual, routes, personal_main = self.personal_spectrum(seq_emb,seq_mask,u_f_base,causal_dir,budget=residual_budget,anchor=raw_profile)
        low_g,mid_g,high_g = routes[:,0:1],routes[:,1:2],routes[:,2:3]
        u_f = u_f_base + self.spectral_scale * residual
        loss_seq_cl = poi_init.new_zeros(())
        if compute_loss and self.aug_mask_rate > 0 and self.lambda_seq_cl > 0:
            aug_mask=(torch.rand_like(seq_mask)>self.aug_mask_rate).float()*seq_mask
            aug_residual,_,_=self.personal_spectrum(seq_emb*aug_mask[:,:,None],aug_mask,u_f_base,causal_dir,support=seq_mask,budget=residual_budget,anchor=raw_profile)
            u_f_aug=u_f_base+self.spectral_scale*aug_residual
            loss_seq_cl=self.cal_loss_seq_simclr(u_f,u_f_aug)

        prediction = (u_f @ p_final.T) / self.rec_tau

        loss_anti_shortcut = poi_init.new_zeros(())
        if compute_loss:
            target = batch["label"].to(poi_init.device)
            loss_anti_shortcut = self.cal_loss_anti_shortcut(prediction, target, p_final)

        loss_aux = poi_init.new_zeros(())
        if compute_loss:
            loss_aux = self.cal_loss_aux(p_final[poi_batch],
                                         {a: dataset.attr_ids[a][poi_batch] for a in ATTR_NAMES})

        loss_cl_text = poi_init.new_zeros(())
        align_cos = 0.0
        if compute_loss:
            loss_align = self.cal_loss_text_align(t[poi_batch], p_str[poi_batch])
            loss_attr = self.cal_loss_text_attr(
                t[poi_batch],
                {a: dataset.attr_ids[a][poi_batch] for a in ATTR_NAMES})
            loss_cl_text = loss_align + 0.5 * loss_attr
            align_cos = float(F.cosine_similarity(
                t[poi_batch], p_str[poi_batch], dim=1).mean().detach())

        loss_cf = poi_init.new_zeros(())
        cf_delta_succ = 0.0
        cf_delta_ctrl = 0.0
        if compute_loss and self.lambda_cf > 0:
            seq_lengths = seq_mask.sum(dim=1).long()
            last_pos = (seq_lengths - 1).clamp(min=0)
            batch_idx = torch.arange(user_seq.size(0), device=user_seq.device)
            last_pois = user_seq[batch_idx, last_pos]
            user_seq_cf = user_seq.clone()
            user_seq_cf[batch_idx, last_pos] = self.num_pois
            cf_mask = (user_seq_cf != self.num_pois).float()
            cf_seq_emb=semantic_catalog[user_seq_cf]
            cf_raw=self.poi_embedding(user_seq_cf)
            cf_profile=(cf_raw*cf_mask[:,:,None]).sum(1)/cf_mask.sum(1,keepdim=True).clamp_min(1)
            cf_budget=cf_profile.norm(dim=1,keepdim=True)
            # Recompute successor context from the last remaining POI.
            cf_causal_dir,_=self._compute_causal_dir(user_seq_cf,cf_mask,p_str,dataset)
            cf_residual,_,_=self.personal_spectrum(cf_seq_emb,cf_mask,u_f_base,cf_causal_dir,budget=cf_budget,anchor=cf_profile)
            u_f_cf=u_f_base+self.spectral_scale*cf_residual
            prediction_cf = (u_f_cf @ p_final.T) / self.rec_tau
            loss_cf, cf_delta_succ, cf_delta_ctrl = self.cal_loss_causal(
                prediction, prediction_cf, last_pois, dataset)

        self.diagnostics = {
            **{"personal_"+key:value for key,value in personal_main.items()},
            "quality_mean": float(q.detach().mean()),
            "quality_std": float(q.detach().std(unbiased=False)),
            "alpha_mean": float(alpha.detach().mean()),
            "text_gate_mean": float(w_t.detach().mean()),
            "effective_text_weight_mean": float(w_tilde.detach().mean()),
            "text_align_cos": align_cos,
            "low_gate_mean": float(low_g.detach().mean()),
            "mid_gate_mean": float(mid_g.detach().mean()),
            "high_gate_mean": float(high_g.detach().mean()),
            "causal_cov": float(has_succ.mean().detach()),
            "causal_dir_norm": float(causal_dir.detach().norm(dim=1).mean()),
            "seq_cl_loss": float(loss_seq_cl.detach()) if loss_seq_cl.requires_grad else 0.0,
            "cf_delta_succ": cf_delta_succ,
            "cf_delta_ctrl": cf_delta_ctrl,
            "cf_loss": float(loss_cf.detach()) if loss_cf.requires_grad else 0.0,
        }

        return prediction, loss_cl_user, loss_cl_poi, loss_cl_text, loss_aux, loss_anti_shortcut, loss_seq_cl, loss_cf
