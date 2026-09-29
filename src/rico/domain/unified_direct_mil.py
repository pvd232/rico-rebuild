"""One shared-metric graph student with explicit, response-free serving inputs.

Serving imports only PyTorch. The trained teacher is represented by its fixed
FIT key bank; neither cell bags nor evaluation labels are accepted here.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F


class SingleQuery(nn.Module):
    """State-compatible inference form of the selected DirectMILStudent."""

    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(240, 256), nn.SiLU(), nn.LayerNorm(256),
                                  nn.Linear(256, 256), nn.SiLU())
        self.proto = nn.Linear(256, 128)
        self.weight = nn.Linear(256, 1)

    def forward(self, x):
        h = self.body(x)
        return F.normalize(self.weight(h).softmax(1) * F.normalize(self.proto(h), dim=1), dim=1)


class GraphStudent(nn.Module):
    """Original two-hop operator; fixed topology, learned message and text maps."""

    def __init__(self):
        super().__init__()
        self.student = SingleQuery()
        self.msg = nn.Linear(64, 64, bias=False)
        self.text_projection = nn.Linear(64, 64, bias=False)
        self.alpha_logit = nn.Parameter(torch.tensor(math.log(.38 / .62)))

    def forward(self, x, graph):
        observed = graph['observed']
        seed = graph['seed'] + self.text_projection(graph['text']) * (~observed)[..., None]
        root, child = seed[:, 0], seed[:, 1:5]
        grandchildren = seed[:, 5:].reshape(-1, 4, 4, 64)
        alpha = self.alpha_logit.sigmoid()
        child_message = (graph['child_weight'][..., None] * grandchildren).sum(2)
        child_state = torch.where(observed[:, 1:5, None], child,
                                  child + alpha * self.msg(child_message - child))
        root_message = (graph['root_weight'][..., None] * child_state).sum(1)
        response = root + alpha * self.msg(root_message - root)
        return self.student(torch.cat((x, response), 1))


class UnifiedDirectMIL(nn.Module):
    def __init__(self, identity_projection=False):
        super().__init__()
        self.student = GraphStudent()
        self.matrix = nn.Parameter(torch.eye(192))
        self.log_temperature = nn.Parameter(torch.tensor(math.log(.115)))
        self.register_buffer('identity_matrix', torch.eye(192))
        self.identity_projection = identity_projection
        if identity_projection:
            self.biology = nn.Linear(176, 64, bias=False)
            origin = torch.zeros(64, 176); origin[:, :64] = torch.eye(64)
            self.register_buffer('biology_origin', origin)

    def embed(self, response, family):
        if self.identity_projection:
            family = self.biology(family)
        value = torch.cat((F.normalize(response, dim=1), F.normalize(family, dim=1)), 1)
        return F.normalize(F.linear(value, self.matrix), dim=1)

    def forward(self, features, graph, fit_family, keys, values, self_indices=None):
        if features.ndim != 2 or features.shape[1] != 176:
            raise ValueError('Expected non-interaction64 + interaction112 features')
        identity_width = 176 if self.identity_projection else 64
        if not (keys.shape == (len(values), 128) and fit_family.shape == (len(values), identity_width)
                and values.shape[1] == 210):
            raise ValueError('FIT donor axes or dimensions differ')
        query = self.student(features, graph)
        identity = features if self.identity_projection else features[:, :64]
        logits = self.embed(query, identity) @ self.embed(keys, fit_family).T
        logits = logits / self.log_temperature.exp()
        if self_indices is not None:
            logits = logits.scatter(1, self_indices[:, None], -torch.inf)
        weights = logits.softmax(1)
        return weights @ values, weights


def export_state(training_model):
    """Exclude training-only teacher, auxiliary head and optimizer state."""
    return {k: v.detach().cpu() for k, v in training_model.state_dict().items()
            if not k.startswith(('teacher.', 'auxiliary.'))}


def load_bundle(folder: Path, device='cpu'):
    manifest = json.loads((folder / 'manifest.json').read_text())
    if manifest['schema'] != 'rico.unified_direct_mil.catalog.v1':
        raise ValueError('Unknown serving contract')
    for name, expected in manifest['sha256'].items():
        digest = hashlib.sha256((folder / name).read_bytes()).hexdigest()
        if digest != expected:
            raise ValueError('Bundle hash mismatch: ' + name)
    model = UnifiedDirectMIL(manifest.get('identity_projection', False)).to(device)
    model.load_state_dict(torch.load(folder / 'student.pt', map_location=device, weights_only=True), strict=True)
    model.eval().requires_grad_(False)
    inputs = torch.load(folder / 'inputs.pt', map_location=device, weights_only=True)
    forbidden = {'teacher', 'bag', 'mask', 'truth', 'labels'}
    if forbidden.intersection(inputs):
        raise ValueError('Training or evaluation arrays entered serving bundle')
    return model, inputs, manifest


@torch.no_grad()
def predict_catalog(model, inputs, split, names=None):
    """Predict members of the pinned catalog; reject unsupported genes explicitly."""
    if split not in ('tune', 'hold'):
        raise ValueError('Deployment catalog contains tune and hold queries')
    axis = inputs['perts'][split]
    if names is None:
        indices = torch.arange(len(axis), device=inputs['memory'].device)
    else:
        lookup = {name: i for i, name in enumerate(axis)}
        missing = [name for name in names if name not in lookup]
        if missing:
            raise ValueError('Genes outside the validated catalog: ' + ', '.join(missing))
        indices = torch.tensor([lookup[name] for name in names], device=inputs['memory'].device)
    graph = {k: v[indices] for k, v in inputs['graphs'][split].items()}
    coefficients, weights = model(inputs['features'][split][indices], graph,
        inputs['fit_identity'] if model.identity_projection else inputs['fit_family'], inputs['keys'], inputs['memory'])
    prediction = coefficients @ inputs['decoder'].T + inputs['shifts'][split][indices]
    return {'coefficients': coefficients, 'gene_delta': prediction, 'weights': weights}
