"""Semantic-change-conditioned multiscale history encoder.

Frequency is measured per visit position, not elapsed time. DCT bands remain
sequences until nonlinear, query-conditioned readout. Every mode preserves the
same raw-history anchor and norm budget. No labels enter this module.
"""
import math
import torch
from torch import nn
import torch.nn.functional as F


class PersonalSpectrum(nn.Module):
    MODES = ('unsplit', 'shared', 'dynamic', 'anchor')

    def __init__(self, dim, window=64, mode='shared', temperature=.02):
        super().__init__()
        if mode not in self.MODES or window < 4 or temperature <= 0:
            raise ValueError('Invalid multiscale configuration')
        self.dim, self.window, self.mode, self.temperature = dim, window, mode, temperature
        self.minimum_width = .04
        prior = torch.tensor([.125, .25, .625])
        self.width_logits = nn.Parameter(((prior - .04) / .88).log())
        # Query explicitly includes recent-versus-long-term semantic change.
        self.query_net = nn.Sequential(nn.Linear(4*dim, dim, bias=False), nn.GELU(), nn.Linear(dim, dim, bias=False))
        nn.init.zeros_(self.query_net[-1].weight)
        self.query_mixture = nn.Linear(4, 3)
        nn.init.zeros_(self.query_mixture.weight)
        with torch.no_grad():self.query_mixture.bias.copy_(torch.tensor([1., 0., 0.]))
        self.boundary_net = nn.Sequential(nn.Linear(dim+2, 32), nn.GELU(), nn.Linear(32, 3))
        nn.init.zeros_(self.boundary_net[-1].weight)
        nn.init.zeros_(self.boundary_net[-1].bias)
        self.position = nn.Linear(2, dim, bias=False)
        nn.init.zeros_(self.position.weight)
        # Zero-preserving, band-specific nonlinear paths prevent a common MLP
        # bias from overwhelming variation and uniform routes from recombining
        # three nearly identical linear maps into the unsplit signal.
        self.token_nets = nn.ModuleList([nn.Sequential(nn.Linear(2*dim, dim, bias=False),
            nn.GELU(), nn.Linear(dim, dim, bias=False)) for _ in range(3)])
        for net in self.token_nets:nn.init.normal_(net[-1].weight, std=.001)
        self.key = nn.Linear(dim, dim, bias=False)
        self.query_key = nn.Linear(dim, dim, bias=False)
        nn.init.eye_(self.key.weight);nn.init.eye_(self.query_key.weight)
        self.attention = nn.Linear(dim, 1, bias=False)
        self.outputs = nn.ModuleList([nn.Linear(2*dim, dim, bias=False) for _ in range(3)])
        # Initialize the projection in the semantic coordinate system.
        for layer in self.outputs:
            with torch.no_grad():
                layer.weight.zero_()
                layer.weight[:, :dim].copy_(torch.eye(dim)*.5)
                layer.weight[:, dim:].copy_(torch.eye(dim)*.5)
        self.router = nn.Sequential(nn.Linear(2*dim+2, 48), nn.GELU(), nn.Linear(48, 1))
        self.mix = nn.Linear(3*dim, 1)
        nn.init.zeros_(self.mix.weight)
        nn.init.zeros_(self.mix.bias)
        self.last_state = {}

    def sequence(self, x, observed, support=None):
        support = observed if support is None else support
        if x.ndim != 3 or x.size(-1) != self.dim or observed.shape != x.shape[:2] or support.shape != observed.shape:
            raise ValueError('Invalid sequence/mask shape')
        if x.size(1) == 0 or torch.any(observed.bool() & ~support.bool()):
            raise ValueError('Invalid support')
        b, l, d = x.shape
        pos = torch.arange(l, device=x.device)
        end = torch.where(support.bool(), pos[None]+1, 0).amax(1)
        length = end.clamp(max=self.window)
        j = torch.arange(self.window, device=x.device)[None]
        indices = ((end-length)[:, None]+j).clamp(0, l-1)
        obs = observed.gather(1, indices)*(j < length[:, None])
        recent = x.gather(1, indices[:, :, None].expand(-1, -1, d))*obs[:, :, None]
        profile = (x*observed[:, :, None]).sum(1)/observed.sum(1, keepdim=True).clamp_min(1)
        center = recent.sum(1)/obs.sum(1, keepdim=True).clamp_min(1)
        return profile, recent, (recent-center[:, None])*obs[:, :, None], obs, length

    def basis(self, length, dtype):
        m = length.clamp_min(1).to(dtype)
        k = torch.arange(self.window, device=length.device, dtype=dtype)[None, :, None]
        n = torch.arange(self.window, device=length.device, dtype=dtype)[None, None, :]
        matrix = torch.cos(math.pi*k*(n+.5)/m[:, None, None])*(2/m).sqrt()[:, None, None]
        dc = torch.where(k == 0, torch.ones_like(k)/math.sqrt(2), torch.ones_like(k))
        matrix = matrix*dc*(k < length[:, None, None])*(n < length[:, None, None])
        return matrix, k.squeeze(-1)/(2*m[:, None])

    def masks(self, query, frequencies, length, count, reliability, change, cut_override=None):
        features = torch.cat([query, torch.log1p(count)[:, None]/5, change[:, None]], 1)
        offsets = .75*torch.tanh(self.boundary_net(features))*reliability[:, None]
        logits = self.width_logits[None].expand(len(query), -1)
        if self.mode == 'dynamic':
            logits = logits+offsets
        widths = .04+.88*logits.softmax(-1)
        cuts = .5*torch.stack([widths[:, 0], widths[:, 0]+widths[:, 1]], 1)
        if cut_override is not None:
            if cut_override.shape != cuts.shape or not torch.all((cut_override[:, 0] > 0) &
                    (cut_override[:, 0] < cut_override[:, 1]) & (cut_override[:, 1] < .5)):
                raise ValueError('Invalid cut override')
            cuts = cut_override
        low = torch.sigmoid((cuts[:, 0, None]-frequencies)/self.temperature)
        middle = torch.sigmoid((cuts[:, 1, None]-frequencies)/self.temperature)
        masks = torch.stack([low, middle-low, 1-middle], 1)
        # Sparse histories shrink toward the unsplit encoder, identically in
        # shared and dynamic modes. Reliability uses visible observations only.
        masks = reliability[:, None, None]*masks+(1-reliability[:, None, None])/3
        if self.mode in ('unsplit', 'anchor'):
            masks = torch.ones_like(masks)/3
        valid = torch.arange(self.window, device=length.device)[None] < length[:, None]
        return masks*valid[:, None], cuts

    def forward(self, x, observed, context, aux=None, support=None, cut_override=None, budget=None, anchor=None):
        del aux
        if cut_override is None:
            cut_override = getattr(self, 'override_cuts', None)
        work = x.float() if x.dtype in (torch.float16, torch.bfloat16) else x
        profile, recent, fluct, obs, length = self.sequence(work, observed, support)
        b = len(work)
        pos = torch.arange(self.window, device=x.device)[None].expand(b, -1)
        count = obs.sum(1)
        last_pos = torch.where(obs.bool(), pos, -1).amax(1)
        last = recent[torch.arange(b, device=x.device), last_pos.clamp_min(0)]
        # Select the last up-to-four observed visits even under mask augmentation.
        suffix_count = obs @ torch.ones(self.window, self.window, device=x.device, dtype=work.dtype).tril()
        recent_obs = obs*(suffix_count <= 4)
        recent_mean = (recent*recent_obs[:, :, None]).sum(1)/recent_obs.sum(1, keepdim=True).clamp_min(1)
        delta = recent_mean-profile
        change = delta.norm(dim=1)
        correction = self.query_net(torch.cat([F.normalize(profile, dim=1),
            F.normalize(last, dim=1), F.normalize(delta, dim=1),
            F.normalize(context.float(), dim=1)], 1))
        coherence = recent_mean.norm(dim=1)
        agreement = F.cosine_similarity(last, recent_mean, dim=1)
        mixture = self.query_mixture(torch.stack([change, coherence, agreement, torch.log1p(count)/5], 1)).softmax(1)
        semantic_query = mixture[:, 0:1]*profile+mixture[:, 1:2]*recent_mean+mixture[:, 2:3]*last
        query = F.normalize(semantic_query+.1*correction, dim=1)
        if getattr(self, 'override_query', None) is not None:
            query = self.override_query.to(query)
        reliability = (count-2).clamp_min(0)/(count+8)
        matrix, frequencies = self.basis(length, work.dtype)
        spectrum = torch.bmm(matrix, fluct)
        masks, cuts = self.masks(query, frequencies, length, count, reliability, change, cut_override)
        bands = torch.einsum('bkn,bgkd->bgnd', matrix, masks[:, :, :, None]*spectrum[:, None])
        relative = (pos.to(work.dtype)+1)/length.clamp_min(1)[:, None]
        age = ((last_pos[:, None]-pos).clamp_min(0).to(work.dtype)/length.clamp_min(1)[:, None])
        positional = 1+.1*torch.tanh(self.position(torch.stack([relative, age], -1)))
        # No per-band LayerNorm: relative amplitudes survive into token readout.
        token_input = bands*positional[:, None]
        q = query[:, None, None].expand(-1, 3, self.window, -1)
        features = torch.cat([token_input, token_input*torch.tanh(q)], -1)
        tokens = bands+torch.stack([net(features[:, i]) for i, net in enumerate(self.token_nets)], 1)
        keys = self.key(tokens)
        query_keys = self.query_key(q)
        attention_logits = F.cosine_similarity(keys, query_keys, dim=-1)/.2
        attention_logits = attention_logits+self.attention(torch.tanh(keys+query_keys)).squeeze(-1)
        attention_logits = attention_logits-2*age[:, None]
        attention_logits = attention_logits.masked_fill(obs[:, None] == 0, -1e4)
        weights = attention_logits.softmax(-1)*obs[:, None]
        weights = weights/weights.sum(-1, keepdim=True).clamp_min(1e-12)
        attended = (tokens*weights[:, :, :, None]).sum(2)
        last_token = tokens[torch.arange(b, device=x.device), :, last_pos.clamp_min(0)]
        readout = torch.cat([attended, last_token], -1)
        values = torch.stack([net(readout[:, i]) for i, net in enumerate(self.outputs)], 1)
        energy = (bands.square()*obs[:, None, :, None]).sum((2, 3))/(count[:, None].clamp_min(1)*self.dim)
        magnitude = (energy+1e-8).sqrt()-1e-4
        router_input = torch.cat([query[:, None].expand(-1, 3, -1), values,
                                 magnitude[:, :, None], reliability[:, None, None].expand(-1, 3, 1)], -1)
        semantic_relevance = F.cosine_similarity(values, query[:, None], dim=-1)/.2
        route = (self.router(router_input).squeeze(-1)+semantic_relevance).softmax(1)
        if getattr(self, 'override_route', None) is not None:
            route = self.override_route.to(route)
        detail = (route[:, :, None]*values).sum(1)
        historical_anchor = profile if anchor is None else anchor
        mix = torch.sigmoid(self.mix(torch.cat([F.normalize(context, dim=1), profile, query], 1)))
        variation = (fluct.square().sum((1, 2))/(count.clamp_min(1)*self.dim)+1e-8).sqrt()-1e-4
        mix = mix*(variation/(variation+.01))[:, None]
        unit = F.normalize(historical_anchor, dim=1)+mix*F.normalize(detail, dim=1)
        if self.mode == 'anchor':
            unit = historical_anchor
        target_norm = profile.norm(dim=1, keepdim=True) if budget is None else budget
        if target_norm.shape != (b, 1) or not torch.all(target_norm >= 0):
            raise ValueError('Invalid residual budget')
        residual = F.normalize(unit, dim=1)*target_norm*(observed.any(1, keepdim=True))
        self.last_state = {k: v.detach() for k, v in dict(cuts=cuts, route=route, query=query,
            profile=profile, residual=residual, length=length, observed_count=count,
            budget=target_norm, semantic_change=change, reliability=reliability,
            band_magnitude=magnitude, attention=weights, detail=detail, query_mixture=mixture).items()}
        diagnostics = {'cut_low_mean': float(cuts[:, 0].detach().mean()),
            'cut_mid_mean': float(cuts[:, 1].detach().mean()), 'mix_mean': float(mix.detach().mean()),
            'semantic_change_mean': float(change.detach().mean()),
            'reliability_mean': float(reliability.detach().mean()),
            'residual_profile_cos': float(F.cosine_similarity(residual.detach(), profile.detach()).mean()),
            'residual_norm_error': float((residual.detach().norm(dim=1)-target_norm.detach().squeeze(1)).abs().max())}
        return residual.to(x.dtype), route, diagnostics
