"""Explicit bounded activity states on a witnessed directed process graph."""
import math

import torch
from torch import nn


def propagate_activity(seed, matrices, coefficients, rho, steps=2):
    state = seed.tanh()
    for _ in range(steps):
        incoming = torch.zeros_like(state)
        for matrix, coefficient in zip(matrices, coefficients):
            # Constant sparse matrices: backpropagate through states and shared
            # typed couplings without constructing a dense edge-gradient matrix.
            incoming = incoming + coefficient * torch.sparse.mm(matrix, state.T).T
        state = (seed + rho * incoming).tanh()
    return state


class DirectedProcessActivity(nn.Module):
    def __init__(self, graph, hidden_size, reference_norm, mode='directed', device='cuda'):
        super().__init__()
        self.mode, self.steps = mode, 2
        self.n_queries, self.n_states = len(graph['hgnc_ids']), len(graph['process_ids'])
        device = torch.device(device)
        def buffer(name, value, dtype=None):
            self.register_buffer(name, torch.as_tensor(value, device=device, dtype=dtype), persistent=False)
        for name in ('seed_query', 'seed_node', 'seed_role', 'seed_value', 'output_group'):
            buffer(name, graph[name])
        buffer('seed_flat', graph['seed_query'] * self.n_states + graph['seed_node'])
        source = torch.as_tensor(graph['edge_source'], device=device)
        roles = torch.as_tensor(graph['edge_role'], device=device)
        for arm, target_key, weight_key in [('real', 'edge_target', 'edge_weight'), ('null', 'null_target', 'null_weight')]:
            target = torch.as_tensor(graph[target_key], device=device)
            weight = torch.as_tensor(graph[weight_key], device=device)
            for role in range(4):
                take = roles == role
                matrix = torch.sparse_coo_tensor(torch.stack((target[take], source[take])), weight[take],
                                                (self.n_states, self.n_states), device=device).coalesce().to_sparse_csr()
                self.register_buffer(f'{arm}_adjacency_{role}', matrix, persistent=False)
        supported = self.output_group >= 0
        groups = self.output_group[supported]
        group_count = int(graph['output_group'].max()) + 1
        counts = torch.bincount(groups, minlength=group_count).float()
        nodes = torch.arange(self.n_states, device=device)[supported]
        pooling = torch.sparse_coo_tensor(torch.stack((groups, nodes)), 1. / counts[groups],
                                         (group_count, self.n_states), device=device).coalesce().to_sparse_csr()
        self.register_buffer('pooling', pooling, persistent=False)
        self.register_buffer('reference_norm', torch.tensor(reference_norm, device=device))
        self.register_buffer('calibration', torch.tensor(1., device=device))
        # Catalyst/activator loss lowers activity; inhibitor loss raises it.
        # Remaining seed-role signs are unknown and learned with tanh.
        self.seed_logits = nn.Parameter(torch.full((7,), math.atanh(-.1), device=device))
        self.seed_logits.data[:3] = 0.
        self.relation_logits = nn.Parameter(torch.zeros(4, device=device))
        self.relation_logits.data[0] = math.atanh(.1)
        self.propagation_logit = nn.Parameter(torch.zeros((), device=device))
        self.gain_logit = nn.Parameter(torch.tensor(math.log(.4 / .6), device=device))
        with torch.random.fork_rng(devices=[device] if device.type == 'cuda' else []):
            torch.manual_seed(63091)
            program = torch.randn(group_count, hidden_size, device=device)
            self.program = nn.Parameter(program / program.norm())
        self._cache = None
        self._cache_grad = None

    def clear_cache(self):
        self._cache = None
        self._cache_grad = None

    def set_mode(self, mode):
        assert mode in ('directed', 'rewired', 'direct')
        self.mode = mode
        self.clear_cache()

    def coefficients(self):
        return torch.cat((self.relation_logits[:1].tanh(),
                          self.relation_logits[1:3].sigmoid(),
                          -self.relation_logits[3:].sigmoid()))

    def seed_effects(self):
        # Role order matches the compiler's CHANNELS.
        return torch.cat((-self.seed_logits[:2].sigmoid(), self.seed_logits[2:3].sigmoid(),
                          self.seed_logits[3:].tanh()))

    def activity_states(self):
        seed = self.seed_value.new_zeros(self.n_queries * self.n_states).index_add(
            0, self.seed_flat, self.seed_value * self.seed_effects()[self.seed_role])
        seed = seed.reshape(self.n_queries, self.n_states)
        if self.mode == 'direct':
            return seed.tanh()
        prefix = 'null' if self.mode == 'rewired' else 'real'
        matrices = [getattr(self, f'{prefix}_adjacency_{r}') for r in range(4)]
        return propagate_activity(seed, matrices, self.coefficients(),
                                  .8 * self.propagation_logit.sigmoid(), self.steps)

    def raw_message(self):
        state = self.activity_states()
        grouped = torch.sparse.mm(self.pooling, state.T).T
        program = self.program / self.program.norm().clamp_min(1.)
        return grouped @ program

    @torch.no_grad()
    def calibrate(self, fit_rows, covered):
        raw = self.raw_message()
        norm = raw[fit_rows].norm(dim=1)
        # Opposing documented roles can cancel at the symmetric initialization.
        # Preserve that ambiguity and calibrate only numerically active FIT rows.
        selected = norm[covered[fit_rows] & (norm > 1e-8)]
        assert len(selected), 'No active FIT process message'
        self.calibration.copy_(selected.median().reciprocal())
        self.clear_cache()

    def all_messages(self):
        raw = self.calibration * self.raw_message()
        # Smooth bounded amplitude; small/large activity magnitudes remain
        # distinguishable. No per-query unit normalization or extra rank64 map.
        return (.1 * self.gain_logit.sigmoid() * self.reference_norm
                * raw / (1. + raw.norm(dim=1, keepdim=True)))

    def forward(self, rows):
        if self._cache is None or self._cache_grad != torch.is_grad_enabled():
            self._cache = self.all_messages()
            self._cache_grad = torch.is_grad_enabled()
        return self._cache[rows]

    @torch.no_grad()
    def constrain(self):
        self.program.div_(self.program.norm().clamp_min(1.))
        self.clear_cache()
