"""Cleaned Supervised Contrastive Encoder and Neural Completion on GRN Targets.

This module reproduces the legacy neural completion pipeline (v1565 SupCon -> v1588 Completion)
in a strictly canonical, leak-free manner without double-counted or circular inputs.
The multi-task encoder is trained purely on static functional priors (HGNC gene families,
subcellular compartments, and domain architecture) to produce a 256D shared representation,
which is then used to impute missing GRN diffusion operators across non-TF genes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import Ridge
from sklearn.utils.extmath import randomized_svd

from rico.hashing import array_bytes_sha256


@dataclass(frozen=True, slots=True)
class CompletedGRNResult:
    """Completed 256D graph operator embeddings imputed via supervised multi-task representations."""

    ppr_src: np.ndarray  # Shape: (N, 256)
    ppr_snk: np.ndarray  # Shape: (N, 256)
    ripple: np.ndarray  # Shape: (N, 256)
    genes: tuple[str, ...]
    dim: int


class SupConEncoder(nn.Module):
    """Multi-layer MLP encoder with L2-normalized metric projection."""

    def __init__(self, in_features: int, hidden_dim: int = 512, out_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.net(x)
        return F.normalize(h, p=2, dim=-1)


def supervised_contrastive_loss(
    features: torch.Tensor,
    labels: torch.Tensor,
    temperature: float = 0.07,
) -> torch.Tensor:
    """Compute Supervised Contrastive Loss (Khosla et al., NeurIPS 2020)."""
    # features: (N, D), labels: (N,)
    sim = torch.matmul(features, features.t()) / temperature
    # Mask out self-contrast
    logits_mask = torch.scatter(
        torch.ones_like(sim),
        1,
        torch.arange(sim.shape[0], device=sim.device).view(-1, 1),
        0,
    )
    # Positive mask: pair has same class label and is not self
    labels_eq = torch.eq(labels.unsqueeze(1), labels.unsqueeze(0)).float()
    mask = labels_eq * logits_mask
    
    # Compute log-sum-exp over negatives
    exp_logits = torch.exp(sim) * logits_mask
    log_prob = sim - torch.log(exp_logits.sum(1, keepdim=True) + 1e-8)
    
    # Mean of log-likelihood over positive pairs
    pos_count = mask.sum(1)
    mean_log_prob_pos = torch.where(
        pos_count > 0,
        (mask * log_prob).sum(1) / torch.clamp(pos_count, min=1.0),
        torch.zeros_like(pos_count),
    )
    loss = -mean_log_prob_pos.mean()
    return loss


def train_clean_supcon_encoder(
    base_features: np.ndarray,
    class_labels: np.ndarray,
    hidden_dim: int = 512,
    out_dim: int = 256,
    epochs: int = 150,
    lr: float = 1e-3,
    temperature: float = 0.07,
    device: str | torch.device = "cpu",
) -> np.ndarray:
    """Train leak-free SupCon multi-task encoder on canonical static priors."""
    device = torch.device(device)
    x = torch.from_numpy(base_features).to(device=device, dtype=torch.float32)
    y = torch.from_numpy(class_labels).to(device=device, dtype=torch.long)
    
    model = SupConEncoder(in_features=x.shape[1], hidden_dim=hidden_dim, out_dim=out_dim).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    
    model.train()
    for _ in range(epochs):
        optimizer.zero_grad()
        embeddings = model(x)
        loss = supervised_contrastive_loss(embeddings, y, temperature=temperature)
        loss.backward()
        optimizer.step()
        scheduler.step()
        
    model.eval()
    with torch.no_grad():
        final_embeddings = model(x).detach().cpu().numpy().astype(np.float32)
    return final_embeddings


def complete_target_matrix_ridge(
    encoder_features: np.ndarray,
    target_matrix: np.ndarray,
    covered_mask: np.ndarray,
    alpha: float = 10.0,
) -> np.ndarray:
    """Impute missing rows of a target matrix using closed-form Ridge regression on SupCon representations."""
    x_train = encoder_features[covered_mask].astype(np.float64)
    y_train = target_matrix[covered_mask].astype(np.float64)
    
    # Append bias column
    x_train_aug = np.concatenate([x_train, np.ones((x_train.shape[0], 1), dtype=np.float64)], axis=1)
    x_all_aug = np.concatenate([encoder_features.astype(np.float64), np.ones((encoder_features.shape[0], 1), dtype=np.float64)], axis=1)
    
    d = x_train_aug.shape[1]
    reg = alpha * np.eye(d, dtype=np.float64)
    reg[-1, -1] = 0.0  # Unpenalized intercept
    
    gram = x_train_aug.T @ x_train_aug + reg
    beta = np.linalg.solve(gram, x_train_aug.T @ y_train)
    y_pred = (x_all_aug @ beta).astype(np.float32)
    
    completed = target_matrix.copy().astype(np.float32)
    completed[~covered_mask] = y_pred[~covered_mask]
    return completed


def compute_completed_grn_operators(
    gene_list: Sequence[str],
    base_features: np.ndarray,
    class_labels: np.ndarray,
    raw_ppr_src: np.ndarray,
    raw_ppr_snk: np.ndarray,
    raw_ripple: np.ndarray,
    covered_mask: np.ndarray,
    alpha_ridge: float = 10.0,
    svd_dim: int = 256,
    device: str | torch.device = "cpu",
) -> CompletedGRNResult:
    """Run full cleaned SupCon -> Ridge Neural Completion on GRN operators."""
    # 1. Train clean SupCon encoder
    supcon_emb = train_clean_supcon_encoder(
        base_features=base_features,
        class_labels=class_labels,
        hidden_dim=512,
        out_dim=256,
        epochs=120,
        device=device,
    )
    
    # 2. Impute missing rows for each operator
    completed_src = complete_target_matrix_ridge(supcon_emb, raw_ppr_src, covered_mask, alpha=alpha_ridge)
    completed_snk = complete_target_matrix_ridge(supcon_emb, raw_ppr_snk, covered_mask, alpha=alpha_ridge)
    completed_rip = complete_target_matrix_ridge(supcon_emb, raw_ripple, covered_mask, alpha=alpha_ridge)
    
    # 3. Project completed operators to 256D low-rank coordinates if needed
    def project_or_truncate(mat: np.ndarray) -> np.ndarray:
        if mat.shape[1] == svd_dim:
            return mat.astype(np.float32)
        mat_t = torch.from_numpy(mat).float()
        q = min(svd_dim, mat.shape[0], mat.shape[1])
        torch.manual_seed(42)
        u, s, _ = torch.svd_lowrank(mat_t, q=q, niter=5)
        res = (u[:, :q] * s[:q]).detach().cpu().numpy().astype(np.float32)
        for col in range(res.shape[1]):
            pivot = int(np.argmax(np.abs(res[:, col])))
            if res[pivot, col] < 0:
                res[:, col] *= -1
        return res
        
    return CompletedGRNResult(
        ppr_src=project_or_truncate(completed_src),
        ppr_snk=project_or_truncate(completed_snk),
        ripple=project_or_truncate(completed_rip),
        genes=tuple(gene_list),
        dim=svd_dim,
    )
