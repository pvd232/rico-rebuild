"""Inference from one shared perturbation identity and explicit frozen inputs.

This module does not load experiment roots, older Family64 arrays, control
models, response truth, or source caches. Identity construction and the
control-shift prediction are separate FIT-fitted producers.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from rico.domain.archive.direct_mil import DirectMILStudent


class SharedIdentityStudent(nn.Module):
    """One176-D identity feeds the student and its explicit similarity head."""

    def __init__(self) -> None:
        super().__init__()
        self.student = DirectMILStudent(176)
        self.metric = nn.Linear(176, 64, bias=False)
        # Retained for exact compatibility with FIT training checkpoints.
        self.register_buffer("metric_origin", torch.zeros(64, 176))

    def forward(self, identity: torch.Tensor) -> torch.Tensor:
        return self.student(identity)


def load_student(path: Path, device: torch.device | str = "cuda") -> SharedIdentityStudent:
    """Load complete weights; no training initialization is reconstructed."""
    state = torch.load(path, map_location=device, weights_only=True)
    model = SharedIdentityStudent().to(device)
    model.load_state_dict(state["state_dict"], strict=True)
    model.eval().requires_grad_(False)
    return model


@torch.no_grad()
def predict_coefficients(
    model: SharedIdentityStudent,
    query_identity: torch.Tensor,
    fit_identity: torch.Tensor,
    raw_teacher_keys: torch.Tensor,
    donor_coefficients: torch.Tensor,
    *,
    temperature: float,
    family_weight: float,
    fit_self_indices: torch.Tensor | None = None,
) -> dict[str, np.ndarray]:
    """Retrieve from all ordered FIT donors using the same identity producer.

    Pass keys from the archived keys file; normalization is performed once
    here. FIT diagnostics supply each query's donor index for exclusion.
    TUNE/HOLD inference supplies no self indices and requires no response truth.
    """
    if query_identity.ndim != 2 or query_identity.shape[1] != 176:
        raise ValueError("query_identity must have176 coordinates")
    if fit_identity.ndim != 2 or fit_identity.shape[1] != 176:
        raise ValueError("fit_identity must use the same176-coordinate contract")
    if not (len(fit_identity) == len(raw_teacher_keys) == len(donor_coefficients)):
        raise ValueError("FIT identity, teacher keys and donor values must share an ordered axis")
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    query = model(query_identity)
    identity = model.metric(query_identity)
    identity_fit = model.metric(fit_identity)
    keys = F.normalize(raw_teacher_keys, dim=1)
    response = F.normalize(query, dim=1) @ keys.T / temperature
    family = family_weight * (F.normalize(identity, dim=1) @ F.normalize(identity_fit, dim=1).T)
    logits = response + family
    query_logits = response.clone()
    if fit_self_indices is not None:
        rows = torch.arange(len(query), device=query.device)
        logits[rows, fit_self_indices] = -torch.inf
        query_logits[rows, fit_self_indices] = -torch.inf
    coefficients = (torch.softmax(logits, 1) @ donor_coefficients).cpu().numpy().astype(np.float32)
    query_coefficients = (torch.softmax(query_logits, 1) @ donor_coefficients).cpu().numpy().astype(np.float32)
    return {
        "coefficients": coefficients,
        "coefficients_q_only": query_coefficients,
        "student_query": query.cpu().numpy(),
        "identity_z": identity.cpu().numpy(),
    }


def decode_coefficients(
    coefficients: np.ndarray, decoder: np.ndarray, predicted_gene_shift: np.ndarray
) -> np.ndarray:
    """Apply the pinned response decoder and independently predicted control shift."""
    return np.asarray(coefficients @ decoder.T + predicted_gene_shift, np.float32)
