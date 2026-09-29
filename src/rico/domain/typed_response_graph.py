"""Typed residual messages with episode-safe response seeds and bounded AG features."""
from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F

RELATIONS = ('activation_up', 'activation_down', 'repression_up',
             'repression_down', 'unsigned_up', 'unsigned_down', 'depmap')


class RelationEpisodes:
    """Reuse FIT-only Family KNN; remove the query and every hidden donor."""
    def __init__(self, episode, bundle):
        self.base = episode
        self.assets = bundle
        self.n = episode.n
        self.values = episode.values
        self.neighbors = bundle['neighbors']
        self.text = bundle['text']
        self.row = episode.row
        self.similarity = episode.similarity
        self.roots = bundle['roots']
        self.ordinary_top = self.similarity.topk(17, dim=-1)

    def hide(self, idx, generator):
        return self.base.hide(idx, generator)

    def attach(self, graph, roots, hidden=None, values=None):
        values = self.values if values is None else values
        nodes = self.neighbors[roots]
        # Seventeen candidates suffice after removing one query. A shared hidden
        # mask is applied BEFORE top-k, including the entire retrieval minibatch.
        if hidden is None:
            top = self.ordinary_top
        else:
            top = self.similarity.masked_fill(hidden[None], -torch.inf).topk(17, dim=-1)
        candidates, scores = top.indices[nodes], top.values[nodes]
        query_rows = self.row[roots]
        valid = (candidates != query_rows[:, None, None]) | (query_rows[:, None, None] < 0)
        position = torch.arange(17, device=roots.device).expand_as(candidates)
        select = position.masked_fill(~valid, 18).topk(16, largest=False, sorted=True).indices
        donors = candidates.gather(-1, select)
        logits = scores.gather(-1, select)
        assert torch.isfinite(logits).all()
        assert not ((donors == query_rows[:, None, None]) & (query_rows[:, None, None] >= 0)).any()
        if hidden is not None:
            assert not hidden[donors].any()
        proxy = ((logits / .18).softmax(-1)[..., None] * values[donors]).sum(-2)
        row = self.row[nodes]
        observed = (row >= 0) & (row != query_rows[:, None])
        if hidden is not None:
            observed &= ~hidden[row.clamp_min(0)]
        seed = torch.where(observed[..., None], values[row.clamp_min(0)], proxy)
        return dict(graph, rel_roots=roots, rel_seed=seed,
                    rel_text=self.text[nodes] * (~observed)[..., None],
                    rel_observed=observed)

    def build(self, idx, hidden=None, values=None):
        return self.attach(self.base.build(idx, hidden, values), self.roots['fit'][idx], hidden, values)


class TypedResponseCore(nn.Module):
    """Existing graph64 plus seven independently parameterized graph64 residuals."""
    def __init__(self, base, assets, use_grn, use_depmap, use_ag, shuffle_ag=False):
        super().__init__()
        self.base = base
        self.assets = assets  # immutable tensors, restored from authenticated asset package
        self.use_ag = use_ag
        self.shuffle_ag = shuffle_ag
        active = [use_grn] * 6 + [use_depmap]
        self.projections = nn.ParameterList([
            nn.Parameter(base.graph_input.weight.new_zeros(64, 64), requires_grad=v)
            for v in active])
        self.eta = nn.Parameter(base.graph_input.weight.new_zeros(()), requires_grad=use_ag)
        self.active = active
        self.capture = False
        self.records = []
        self.watch = []

    @property
    def student(self):
        return self.base.student

    def graph_parameters(self):
        return self.base.graph_parameters() + [p for p in self.projections if p.requires_grad]

    def ag_features(self):
        raw = self.assets['ag_promoter']
        if self.capture:
            raw = raw.detach().requires_grad_(True)
        logged = torch.log1p(raw)
        standardized = (logged - self.assets['ag_mean']) / self.assets['ag_std']
        protein = standardized @ self.assets['ag_mapping']
        if self.shuffle_ag:
            protein = protein[:, self.assets['ag_shuffle']]
        return raw, logged, standardized, protein

    def forward(self, identity, graph):
        original = self.base.graph_state(graph)
        roots = graph['rel_roots']
        seed_diff = graph['rel_seed'] - graph['seed'][:, :1]
        # Root is always unobserved. Observed neighbors have no GenePT addition.
        text_diff = graph['rel_text'] - graph['text'][:, :1]
        if self.capture:
            seed_diff = seed_diff.detach().requires_grad_(True)
            text_diff = text_diff.detach().requires_grad_(True)
        base_weight = self.assets['weights'][roots]
        if self.use_ag:
            raw, logged, standardized, protein = self.ag_features()
            pair = self.assets['ag_pair'][roots]
            z = protein.flatten()[pair.clamp_min(0)]
            support = z.sigmoid() * (pair >= 0)
            multiplier = 1 + self.eta * support
            weight = base_weight * multiplier
        else:
            raw = logged = standardized = protein = support = multiplier = None
            weight = base_weight
        seed_message = torch.bmm(weight, seed_diff)
        text_message = torch.bmm(weight, text_diff)
        message = seed_message + F.linear(text_message, self.base.text_projection.weight)
        residuals = torch.stack([
            F.linear(message[:, i], matrix) if self.active[i] else torch.zeros_like(original)
            for i, matrix in enumerate(self.projections)], dim=1)
        combined = original + residuals.sum(1)
        if self.training:
            # Detach the cheap scalar watch on every batch, including batches
            # without the much larger per-feature sensitivity capture.
            with torch.no_grad():
                denom = original.detach().norm().clamp_min(1e-12)
                self.watch.append(dict(
                    residual_to_base=(residuals.detach().square().sum((0, 2)).sqrt()/denom).cpu().tolist(),
                    finite=bool(torch.isfinite(combined).all()),
                    AG_multiplier_max=float(multiplier.max()) if self.use_ag else 1.))
        hidden = self.base.student.body[0](identity) + self.base.graph_input(combined)
        for layer in list(self.base.student.body)[1:]:
            hidden = layer(hidden)
        prototype = F.normalize(self.base.student.proto(hidden), dim=1)
        router = torch.softmax(self.base.student.weight(hidden), dim=1)
        if self.capture:
            fields = dict(seed_contrast=seed_diff, text_contrast=text_diff,
                          seed_message=seed_message, text_message=text_message, message=message,
                          residual=residuals, original=original, combined=combined)
            if self.use_ag:
                fields.update(ag_promoter=raw, ag_log1p=logged, ag_standardized=standardized,
                              ag_protein=protein, ag_edge_logit=z, ag_available=(pair>=0)&(base_weight>0),
                              ag_support=support, ag_multiplier=multiplier)
            for value in fields.values():
                if value.requires_grad:
                    value.retain_grad()
            self.records.append(fields)
        return F.normalize(router * prototype, dim=1)

    @torch.no_grad()
    def constrain(self):
        # Projected optimization, not a zero-derivative ReLU parameterization.
        self.eta.clamp_(min=0)


def tensor_stats(value):
    x = value.detach().double()
    return dict(rms=float(x.square().mean().sqrt()), norm=float(x.norm()),
                abs_max=float(x.abs().max()), finite=bool(torch.isfinite(x).all()))
