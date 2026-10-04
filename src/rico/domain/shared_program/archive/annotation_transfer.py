"""Typed GO/HGNC annotation-node messages into the existing response heterograph."""
import torch
from torch import nn


class TypedAnnotationMessages(nn.Module):
    def __init__(self, data, inputs, source):
        super().__init__()
        if inputs['source'] != source or inputs['schema_version'] != 1:
            raise ValueError('Annotation source schema mismatch')
        if list(inputs['gene_hgnc_ids']) != list(data.episodes.regulatory['hgnc_ids']):
            raise ValueError('Annotation and response-graph gene axes differ')
        for split, rows in data.split_rows.items():
            torch.testing.assert_close(inputs['catalog_to_gene'][rows], data.episodes.roots[split], rtol=0, atol=0)
        values = inputs['values'].float()
        if values.shape != (data.episodes.gene_count, len(inputs['terms'])):
            raise ValueError('Annotation incidence dimensions differ')
        if not bool(((values == 0) | (values == 1)).all()):
            raise ValueError('Expected binary annotation membership')
        degree = values.sum(1, keepdim=True)
        incidence = values / degree.clamp_min(1.)
        incidence = torch.cat((incidence, incidence.new_zeros(1, incidence.shape[1])))
        self.register_buffer('incidence', incidence)
        self.embedding = nn.Parameter(values.new_zeros(values.shape[1], 64))
        self.covered_genes = int((degree > 0).sum())
        self.memberships = int(values.sum())

    def forward(self):
        return self.incidence @ self.embedding
