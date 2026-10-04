"""Seed-conditional optional transmissions with an explicit null and gain budget.

Packed 1.5-entmax uses a threshold solve outside autograd and its analytic
Jacobian. Reference: Peters, Niculae & Martins (2019), ACL P19-1146,
https://github.com/deep-spin/entmax/blob/master/entmax/activations.py.
"""

import math

import numpy as np
import torch
from torch import nn

OPTIONAL_RELATIONS = frozenset(
    (
        "omnipath_signaling_positive",
        "omnipath_signaling_negative",
        "product_to_activator",
        "product_to_inhibitor",
        "product_state_to_activity_unknown",
        "gocam_activity_translation_unknown",
        "gocam_direct_positive",
        "gocam_direct_negative",
        "gocam_upstream_positive",
        "gocam_upstream_negative",
        "gocam_upstream_unknown",
        "mitochondrial_stress_engagement_unknown",
        "collision_engagement_unknown",
    )
)


def segment_sum(value, index, count):
    return value.new_zeros((len(value), count)).index_add(1, index, value)


class _SegmentEntmax15(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits, index, count):
        maximum = logits.new_full((len(logits), count), -torch.inf)
        maximum.scatter_reduce_(
            1,
            index[None].expand(len(logits), -1),
            logits,
            reduce="amax",
            include_self=True,
        )
        x = (logits - maximum.index_select(1, index)) / 2
        lo = x.new_full((len(x), count), -1.0)
        hi = torch.zeros_like(lo)
        # In shifted coordinates max(x)=0, so the unit-simplex root is in [-1,0].
        # Function.forward is outside autograd; solver iterates are never saved.
        for _ in range(48 if x.dtype == torch.float64 else 26):
            mid = (lo + hi) / 2
            mass = segment_sum(
                (x - mid.index_select(1, index)).clamp_min(0).square(), index, count
            )
            lo = torch.where(mass > 1, mid, lo)
            hi = torch.where(mass > 1, hi, mid)
        p = (x - ((lo + hi) / 2).index_select(1, index)).clamp_min(0).square()
        ctx.save_for_backward(p, index)
        ctx.count = count
        return p

    @staticmethod
    def backward(ctx, grad):
        p, index = ctx.saved_tensors
        root = p.sqrt()
        mean = segment_sum(grad * root, index, ctx.count) / segment_sum(
            root, index, ctx.count
        ).clamp_min(1e-20)
        return root * (grad - mean.index_select(1, index)), None, None


def segmented_probabilities(logits, index, count, mode):
    if mode == "entmax15":
        return _SegmentEntmax15.apply(logits, index, count)
    if mode != "softmax":
        raise ValueError(mode)
    maximum = logits.new_full((len(logits), count), -torch.inf)
    maximum.scatter_reduce_(
        1,
        index[None].expand(len(logits), -1),
        logits.detach(),
        reduce="amax",
        include_self=True,
    )
    numerator = (logits - maximum.index_select(1, index)).exp()
    return numerator / segment_sum(numerator, index, count).index_select(1, index)


def compile_features(graph):
    """Response-free topology features; membership counts include FIT only."""
    names = tuple(map(str, graph["relation_names"]))
    n = len(graph["state_ids"])
    r = len(names)
    features = np.zeros((n, 2 * r + 7 + 5), np.float32)
    source = []
    target = []
    role = []
    raw = []
    optional = []
    for i, name in enumerate(names):
        ix = graph[f"edge_{i}_index"]
        w = graph[f"edge_{i}_weight"]
        np.add.at(features[:, i], ix[0], 1)
        np.add.at(features[:, r + i], ix[1], 1)
        if name == "complex_required_component":
            continue
        source.append(ix[0])
        target.append(ix[1])
        raw.append(w)
        role.append(np.full(len(w), i, np.int64))
        optional.append(np.full(len(w), name in OPTIONAL_RELATIONS, bool))
    split = graph.get("splits", np.full(len(graph["hgnc_ids"]), "fit"))
    use = split[graph["seed_query"]] == "fit"
    np.add.at(
        features,
        (graph["seed_node"][use], 2 * r + graph["seed_role"][use]),
        np.abs(graph["seed_value"][use]),
    )
    kinds = np.zeros(n, np.int64)
    kinds[
        np.isin(graph["state_ids"], graph.get("process_ids", []))
        | (graph["process_group"] >= 0)
    ] = 1
    ids = np.asarray(graph["state_ids"]).astype(str)
    kinds[np.char.startswith(ids, "GOCAM:")] = 2
    kinds[np.char.startswith(ids, "COMPLEX:")] = 3
    kinds[np.char.startswith(ids, "STRESS:")] = 4
    features[:, : 2 * r + 7] = np.log1p(features[:, : 2 * r + 7])
    features[:, : 2 * r + 7] /= np.maximum(features[:, : 2 * r + 7].max(0), 1.0)
    features[np.arange(n), 2 * r + 7 + kinds] = 1.0
    return (
        features,
        kinds,
        *(np.concatenate(a) for a in (source, target, role, raw, optional)),
    )


class SelectiveProcessRouter(nn.Module):
    def __init__(
        self, graph, device="cuda", mode="softmax", randomized=False, width=16
    ):
        super().__init__()
        self.mode = mode
        self.randomized = randomized
        self.width = width
        self.names = tuple(map(str, graph["relation_names"]))
        self.n_states = len(graph["state_ids"])
        feature, kinds, source, target, role, raw, optional = compile_features(graph)
        selected = np.flatnonzero(optional)
        kept = np.flatnonzero(~optional)
        if not len(selected):
            raise ValueError("The optional relation whitelist has no edges")
        pairs, inverse = np.unique(
            np.stack((target[selected], role[selected]), 1), axis=0, return_inverse=True
        )
        self.n_pools = len(pairs)
        self.n_edges = len(selected)
        pool_count = np.bincount(pairs[:, 0], minlength=self.n_states)
        evidence = np.log1p(np.abs(raw[selected]))
        scale = np.ones(len(self.names), np.float32)
        np.maximum.at(scale, role[selected], evidence)
        evidence /= scale[role[selected]]
        edge_features = np.concatenate(
            (
                feature[source[selected]],
                feature[target[selected]],
                np.eye(len(self.names), dtype=np.float32)[role[selected]],
                evidence[:, None],
            ),
            1,
        )
        # Derange non-singleton destination/relation/source-kind strata once.
        # This changes gate assignment, retaining graph edges, signs and nulls.
        strata = inverse * 5 + kinds[source[selected]]
        order = np.argsort(strata, kind="stable")
        boundaries = np.r_[0, np.flatnonzero(np.diff(strata[order])) + 1, len(order)]
        permutation = np.arange(len(selected))
        rng = np.random.default_rng(730019)
        singletons = 0
        for start, stop in zip(boundaries[:-1], boundaries[1:]):
            idx = order[start:stop]
            if len(idx) == 1:
                singletons += 1
                continue
            shuffled = rng.permutation(idx)
            permutation[shuffled] = np.roll(shuffled, 1)

        def buf(name, value, dtype=None):
            self.register_buffer(
                name,
                torch.as_tensor(value, device=device, dtype=dtype),
                persistent=False,
            )

        for name, value in (
            ("features", feature),
            ("edge_features", edge_features),
            ("selected", selected),
            ("kept", kept),
            ("source", source[selected]),
            ("target", target[selected]),
            ("role", role[selected]),
            ("raw", raw[selected]),
            ("pool", inverse),
            ("pool_target", pairs[:, 0]),
            ("pool_role", pairs[:, 1]),
            ("pool_fraction", 1.0 / pool_count[pairs[:, 0]].astype(np.float32)),
            ("permutation", permutation),
            ("segment_index", np.r_[inverse, np.arange(len(pairs))]),
            ("archive/evidence", evidence),
        ):
            buf(name, value)
        components = np.zeros(self.n_states, np.float32)
        if "complex_required_component" in self.names:
            components[
                graph[f"edge_{self.names.index('complex_required_component')}_index"][1]
            ] = 0.5
        buf("component_budget", components)
        self.query = nn.Linear(feature.shape[1], width, bias=False, device=device)
        self.key = nn.Linear(edge_features.shape[1], width, bias=False, device=device)
        self.relation_bias = nn.Parameter(torch.zeros(len(self.names), device=device))
        self.null_bias = nn.Parameter(torch.zeros(len(self.names), device=device))
        self.source_seed_weight = nn.Parameter(torch.ones((), device=device))
        self.evidence_weight = nn.Parameter(torch.tensor(0.25, device=device))
        self.register_buffer("calibration", torch.ones((), device=device))
        self.receipt = dict(
            width=width,
            optional_edges=len(selected),
            retained_edges=len(kept),
            pools=len(pairs),
            singleton_randomization_strata=singletons,
            randomization_strata=len(boundaries) - 1,
            movable_edges=int((permutation != np.arange(len(selected))).sum()),
            optional_relations={
                name: int(((role == i) & optional).sum())
                for i, name in enumerate(self.names)
                if name in OPTIONAL_RELATIONS
            },
            retained_relations={
                name: int((role == i).sum())
                for i, name in enumerate(self.names)
                if name not in OPTIONAL_RELATIONS
            },
            feature_width=feature.shape[1],
            pool_semantics="destination and relation; control also preserves source kind",
            evidence_transform="log1p(abs(raw))/max(1,relation maximum log1p(abs(raw))); scorer covariate, not a calibrated probability",
            coefficient_transform="raw/(1+abs(raw)) times 2*bounded relation coefficient and existing unknown-source gain",
        )

    def edge_logits(self, seed):
        summary = (seed @ self.features) / seed.abs().sum(1, keepdim=True).clamp_min(
            1.0
        )
        query = self.query(summary).tanh()
        key = self.key(self.edge_features).tanh()
        logits = (query @ key.T) / math.sqrt(self.width)
        logits = (
            logits
            + self.relation_bias[self.role]
            + self.evidence_weight * self.evidence
        )
        logits = (
            logits
            + self.source_seed_weight * seed.index_select(1, self.source).abs().tanh()
        )
        return logits

    def probabilities(self, seed):
        logits = self.edge_logits(seed)
        null = self.null_bias[self.pool_role].expand(len(seed), -1)
        all_p = segmented_probabilities(
            torch.cat((logits, null), 1), self.segment_index, self.n_pools, self.mode
        )
        p, p0 = all_p[:, : self.n_edges], all_p[:, self.n_edges :]
        if self.randomized:
            p = p.index_select(1, self.permutation)
        return p, p0

    def coefficients(self, base):
        gain = base.coefficients()
        source_gain = base.source_gains()
        ordinary = (
            base.edge_weight
            * gain[base.edge_role]
            * torch.where(base.edge_unknown, source_gain[base.edge_source], 1.0)
        )
        keep = ordinary[self.kept]
        mass = keep.new_zeros(self.n_states).index_add(
            0, base.edge_target[self.kept], keep.abs()
        )
        # Optional coefficients are bounded separately; their magnitude survives
        # the routing operation, including when only one edge has nonzero mass.
        b = (
            self.raw
            / (1 + self.raw.abs())
            * (2 * gain[self.role])
            * torch.where(
                base.edge_unknown[self.selected], source_gain[self.source], 1.0
            )
        )
        budget = (
            (0.5 - mass).clamp_min(0)[self.pool_target]
            * self.pool_fraction
            * self.calibration
        )
        return keep, b, budget, mass

    def prepare(self, base, seed):
        p, p0 = self.probabilities(seed)
        keep, b, budget, mass = self.coefficients(base)
        routed = p * b * budget[self.pool]
        return dict(
            p=p, p0=p0, keep=keep, b=b, budget=budget, keep_mass=mass, routed=routed
        )

    def message(self, state, routed):
        return segment_sum(
            state.index_select(1, self.source) * routed, self.target, self.n_states
        )

    def bound(self, base, route):
        optional = segment_sum(
            (1 - route["p0"]) * route["budget"], self.pool_target, self.n_states
        )
        return (
            0.8
            * base.propagation_logit.sigmoid()
            * (route["keep_mass"] + optional + self.component_budget).amax(1)
        )

    def states(self, base, queries, seed, depth=None, observer=None, route=None):
        depth = base.depth if depth is None else depth
        state = seed.tanh()
        if observer is not None:
            observer(0, state)
        if depth == 0:
            return state
        route = self.prepare(base, seed) if route is None else route
        rho = 0.8 * base.propagation_logit.sigmoid()
        available = (base.query_nodes[queries, None] != base.stress_required[None]).to(
            seed.dtype
        )
        for step in range(depth):
            incoming = segment_sum(
                state[:, base.edge_source[self.kept]] * route["keep"],
                base.edge_target[self.kept],
                self.n_states,
            )
            incoming = incoming + self.message(state, route["routed"])
            component = state.new_zeros(state.shape).scatter_reduce(
                1,
                base.component_target[None].expand(len(queries), -1),
                state.index_select(1, base.component_source),
                reduce="amin",
                include_self=True,
            )
            state = (seed + rho * (incoming + 0.5 * component)).tanh()
            state = state.index_copy(
                1, base.stress_nodes, state[:, base.stress_nodes] * available
            )
            if observer is not None:
                observer(step + 1, state)
        return state
