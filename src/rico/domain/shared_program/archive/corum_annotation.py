"""Mean complex-to-gene annotation messages from declared CORUM memberships."""
import numpy as np
import torch
from torch import nn


class CorumAnnotation(nn.Module):
    def __init__(self, data, env):
        super().__init__()
        graph = env.mechanism_graph
        ids = np.asarray(graph['state_ids']).astype(str)
        complexes = np.flatnonzero(np.char.startswith(ids, 'CORUM:'))
        if not len(complexes):
            raise ValueError('Declared graph has no authenticated CORUM complex IDs')
        columns = np.full(len(ids), -1, np.int64)
        columns[complexes] = np.arange(len(complexes))
        query = np.asarray(graph['seed_query'], np.int64)
        node = np.asarray(graph['seed_node'], np.int64)
        keep = columns[node] >= 0
        names = np.asarray(graph['perturbations']).astype(str)
        root_by_name = {str(name): int(root) for split in data.perturbations
                        for name, root in zip(data.perturbations[split], env.episodes.roots[split].cpu())}
        if len(root_by_name) != env.episodes.gene_count:
            raise ValueError('Response graph gene axis is not fully mapped')
        rows = np.asarray([root_by_name[str(name)] for name in names[query[keep]]])
        incidence = torch.zeros(env.episodes.gene_count + 1, len(complexes))
        # Duplicate source records are one membership; weights sum to one per gene.
        incidence[torch.as_tensor(rows), torch.as_tensor(columns[node[keep]])] = 1.
        degree = incidence.sum(1, keepdim=True)
        incidence /= degree.clamp_min(1.)
        self.register_buffer('incidence', incidence)
        # Zero messages preserve the exact baseline function and consume no RNG.
        self.embedding = nn.Parameter(torch.zeros(len(complexes), 64))
        self.complex_ids = ids[complexes].tolist()
        self.covered_genes = int((degree > 0).sum())
        self.memberships = int((incidence > 0).sum())

    def forward(self):
        return self.incidence @ self.embedding
