"""Retrieval query projection and resident response-context encoder."""

import torch
from torch import nn
from torch.nn import functional as F


class RetrievalQuery(nn.Module):
    def __init__(self, input_dim=176, hidden_dim=256, latent_dim=128):
        super().__init__()
        self.latent_dim = latent_dim
        self.body = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.SiLU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
        )
        self.query_projection = nn.Linear(hidden_dim, latent_dim)

    def project(self, hidden):
        return F.normalize(self.query_projection(hidden), dim=1)

    def forward(self, identity):
        return self.project(self.body(identity))
