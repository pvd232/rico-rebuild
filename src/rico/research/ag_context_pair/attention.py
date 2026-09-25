"""Fixed-order CSR attention; avoids atomic scatter in inference reductions.

This is a numerical implementation change for NEW experiments only. Historical
checkpoints and recorded predictions are never replaced by these computations.
"""
import torch
from rico.research.matched_identity.encoder import AttentionLayer


def ordered_graph(graph, nodes):
    dst, src, features = graph
    order = torch.argsort(dst * nodes + src, stable=True)
    dst, src, features = dst[order], src[order], features[order]
    pair = dst * nodes + src
    if len(pair) > 1 and bool((pair[1:] == pair[:-1]).any()):
        raise ValueError('Duplicate graph pairs')
    lengths = torch.bincount(dst, minlength=nodes)
    if bool((lengths == 0).any()):
        raise ValueError('Every node requires its explicit self edge')
    return dst, src, features, lengths


class OrderedAttention(AttentionLayer):
    def forward(self, h, graph):
        dst, src, feature, lengths = graph
        n = len(h)
        q = self.q(h).view(n, 4, 16)
        k = self.k(h).view(n, 4, 16)
        v = self.v(h).view(n, 4, 16)
        ek = self.edge_k(feature).view(-1, 4, 16)
        eb = self.edge_b(feature)
        parts = []
        for head in range(4):
            score = (q[dst, head] * k[src, head] * ek[:, head]).sum(-1) / 4
            score = score + eb[:, head]
            maximum = torch.segment_reduce(score, 'max', lengths=lengths)
            mass = (score - maximum[dst]).exp()
            total = torch.segment_reduce(mass, 'sum', lengths=lengths)
            probability = mass / total[dst].clamp_min(1e-12)
            message = probability[:, None] * v[src, head]
            parts.append(torch.segment_reduce(message, 'sum', lengths=lengths))
        h = self.n1(h + self.out(torch.cat(parts, -1)))
        return self.n2(h + self.ff(h))
