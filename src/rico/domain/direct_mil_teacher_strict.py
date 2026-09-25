"""Strict FIT-trained privileged MIL teacher for historical Direct MIL.

This module reconstructs the historical treated-cell teacher while enforcing
the publication information contract: all fitted geometry and teacher weights
use FIT only; TUNE is used only to select the teacher checkpoint; HOLD is not
accepted as an input.
"""

from __future__ import annotations

import copy
import hashlib
import io
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.cluster import SpectralClustering
from torch import nn

from rico.config import Response40Config, ResponseBlockConfig
from rico.domain.archive.response40 import _components, _mapper, _retrieve, _standardize
from rico.domain.archive.response_blocks import (
    _cluster_graph,
    _fit_varimax,
    _semantic_map,
    _signed_poles,
    _similarity_graph,
)
from rico.domain.hopfield.model import configure_reproducible_torch


TEACHER_SEED = 123_460
TEACHER_HIDDEN_DIM = 256
TEACHER_LATENT_DIM = 128
TEACHER_EPOCHS = 48
TEACHER_BATCH_SIZE = 128
TEACHER_EVAL_EVERY = 8
TEACHER_LR = 1.0e-3
TEACHER_WEIGHT_DECAY = 1.0e-4
TEACHER_GRAD_CLIP = 5.0
TEACHER_GENE_LOSS_WEIGHT = 1.0
TEACHER_CORR_LOSS_WEIGHT = 0.0
TEACHER_CONTEXT_HEADS = 4
CELLS_PER_PERT = 192
CORE_TAIL_DIM = 64
RESPONSE40_DIM = 40


@dataclass(frozen=True, slots=True)
class StrictTeacherResult:
    """Selected FIT-trained teacher identities and audit metadata."""

    teacher_fit: np.ndarray
    teacher_tune: np.ndarray
    metadata: dict[str, Any]


class StrictMILTeacher(nn.Module):
    """Historical self-attention MIL teacher over treated-cell bags."""

    def __init__(self, cell_dim: int, query_dim: int, coeff_dim: int) -> None:
        super().__init__()
        self.cell = nn.Sequential(
            nn.Linear(int(cell_dim), TEACHER_HIDDEN_DIM),
            nn.SiLU(),
            nn.LayerNorm(TEACHER_HIDDEN_DIM),
            nn.Linear(TEACHER_HIDDEN_DIM, TEACHER_LATENT_DIM),
        )
        self.query = nn.Sequential(
            nn.Linear(int(query_dim), TEACHER_HIDDEN_DIM),
            nn.SiLU(),
            nn.Linear(TEACHER_HIDDEN_DIM, TEACHER_LATENT_DIM),
        )
        self.attn_v = nn.Linear(TEACHER_LATENT_DIM, TEACHER_LATENT_DIM)
        self.attn_w = nn.Linear(TEACHER_LATENT_DIM, 1, bias=False)
        self.context = nn.MultiheadAttention(
            embed_dim=TEACHER_LATENT_DIM,
            num_heads=TEACHER_CONTEXT_HEADS,
            batch_first=True,
        )
        self.context_ln = nn.LayerNorm(TEACHER_LATENT_DIM)
        self.head = nn.Sequential(
            nn.LayerNorm(TEACHER_LATENT_DIM),
            nn.Linear(TEACHER_LATENT_DIM, TEACHER_HIDDEN_DIM),
            nn.SiLU(),
            nn.Linear(TEACHER_HIDDEN_DIM, int(coeff_dim)),
        )

    def forward(
        self,
        bag: torch.Tensor,
        mask: torch.Tensor,
        query: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        cell_h = self.cell(bag)
        query_h = self.query(query)
        value_h = cell_h + query_h[:, None, :]
        context, _weights = self.context(
            value_h,
            value_h,
            value_h,
            key_padding_mask=~mask,
            need_weights=False,
        )
        value_h = self.context_ln(value_h + context)
        logits = self.attn_w(torch.tanh(self.attn_v(value_h))).squeeze(-1)
        logits = logits.masked_fill(~mask, -1.0e9)
        weights = torch.softmax(logits, dim=1)
        pooled = torch.sum(weights[:, :, None] * value_h, dim=1)
        return F.normalize(pooled, dim=1), self.head(pooled)


def _state_sha256(state: dict[str, Any]) -> str:
    buffer = io.BytesIO()
    torch.save({str(k): v for k, v in sorted(state.items())}, buffer)
    return hashlib.sha256(buffer.getvalue()).hexdigest()


def _rowcorr_torch(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    x = left - left.mean(dim=1, keepdim=True)
    y = right - right.mean(dim=1, keepdim=True)
    denom = torch.clamp(
        torch.linalg.vector_norm(x, dim=1) * torch.linalg.vector_norm(y, dim=1),
        min=1.0e-8,
    )
    return torch.sum(x * y, dim=1) / denom


def _select_even_rows(rows: np.ndarray, limit: int = CELLS_PER_PERT) -> np.ndarray:
    values = np.asarray(rows, dtype=np.int64).reshape(-1)
    if values.shape[0] <= int(limit):
        return values
    positions = np.linspace(0, values.shape[0] - 1, int(limit), dtype=np.float64)
    return values[np.unique(np.rint(positions).astype(np.int64))]


def _strict_core_rows(
    coefficient_fit: np.ndarray,
    coefficient_tune: np.ndarray,
    ctrl_fit: np.ndarray,
    ctrl_tune: np.ndarray,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Build a FIT-only analogue of historical core83 for teacher selection."""
    ctrl_ref = np.asarray(ctrl_fit, dtype=np.float32)
    ctrl_mean = ctrl_ref.mean(axis=0, keepdims=True)
    ctrl_std = np.maximum(ctrl_ref.std(axis=0, keepdims=True), 1.0e-6)
    ctrl_rows = {
        "fit": ((ctrl_ref - ctrl_mean) / ctrl_std).astype(np.float32),
        "tune": (
            (np.asarray(ctrl_tune, dtype=np.float32) - ctrl_mean) / ctrl_std
        ).astype(np.float32),
    }

    coeff_ref = np.asarray(coefficient_fit, dtype=np.float64)
    coeff_mean = coeff_ref.mean(axis=0, keepdims=True)
    centered = coeff_ref - coeff_mean
    _u, singular_values, vt = np.linalg.svd(centered, full_matrices=False)
    components = vt[:CORE_TAIL_DIM].astype(np.float32)
    fit_scores = ((coeff_ref - coeff_mean) @ components.T).astype(np.float32)
    score_mean = fit_scores.mean(axis=0, keepdims=True)
    score_std = np.maximum(fit_scores.std(axis=0, keepdims=True), 1.0e-6)
    threshold = max(float(singular_values[0]) * 1.0e-6, 1.0e-8)
    active = (singular_values[:CORE_TAIL_DIM] > threshold).astype(np.float32)[None, :]

    tail = {}
    for split, coeff in (
        ("fit", coefficient_fit),
        ("tune", coefficient_tune),
    ):
        score = (
            (np.asarray(coeff, dtype=np.float64) - coeff_mean) @ components.T
        ).astype(np.float32)
        tail[split] = (((score - score_mean) / score_std) * active).astype(np.float32)

    rows = {
        split: np.concatenate((ctrl_rows[split], tail[split]), axis=1).astype(
            np.float32
        )
        for split in ("fit", "tune")
    }
    return rows, {
        "fit_scope": "FIT only",
        "control_width": int(ctrl_ref.shape[1]),
        "tail_width": CORE_TAIL_DIM,
        "output_width": int(rows["fit"].shape[1]),
        "active_tail_dimensions": int(active.sum()),
    }


def _strict_response40_rows(
    coefficient_fit: np.ndarray,
    family_fit: np.ndarray,
    family_tune: np.ndarray,
    response_basis: np.ndarray,
    *,
    device: str,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Build historical response40 using FIT-only block geometry and FIT retrieval."""
    block_config = ResponseBlockConfig(refit_scope="fit_only")
    response40_config = Response40Config()
    rotation = _fit_varimax(
        np.asarray(response_basis, dtype=np.float32),
        block_config,
        device=device,
    )
    signed = _signed_poles(np.asarray(coefficient_fit, dtype=np.float32), rotation)
    graph = _similarity_graph(signed, block_config)
    hard_labels = _cluster_graph(graph, block_config)
    hard_mapper = _mapper(hard_labels, block_config.block_count)
    semantic_mapper = _semantic_map(hard_labels, block_config.block_count)
    spectral_labels = SpectralClustering(
        n_clusters=response40_config.spectral_block_count,
        affinity="precomputed",
        assign_labels="kmeans",
        random_state=response40_config.spectral_random_seed,
        n_init=response40_config.spectral_initializations,
    ).fit_predict(np.asarray(graph, dtype=np.float64))
    spectral_mapper = _mapper(
        np.asarray(spectral_labels, dtype=np.int64),
        response40_config.spectral_block_count,
    )

    fit_components = _components(
        coefficient_fit,
        rotation,
        hard_mapper,
        semantic_mapper,
        spectral_mapper,
    )
    tune_components = {
        name: _retrieve(
            np.asarray(family_fit, dtype=np.float32),
            np.asarray(family_tune, dtype=np.float32),
            values,
            response40_config,
        )
        for name, values in fit_components.items()
    }
    rows = {
        "fit": _standardize(fit_components, fit_components, response40_config),
        "tune": _standardize(fit_components, tune_components, response40_config),
    }
    return rows, {
        "fit_scope": "FIT only",
        "tune_mode": "FIT-family retrieval only",
        "output_width": RESPONSE40_DIM,
        "block_count": int(block_config.block_count),
        "spectral_block_count": int(response40_config.spectral_block_count),
        "minimum_hard_block_size": int(
            np.bincount(hard_labels, minlength=block_config.block_count).min()
        ),
    }


def _build_teacher_query(
    coefficient_fit: np.ndarray,
    coefficient_tune: np.ndarray,
    ctrl_fit: np.ndarray,
    ctrl_tune: np.ndarray,
    family_fit: np.ndarray,
    family_tune: np.ndarray,
    response_basis: np.ndarray,
    *,
    device: str,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    core, core_meta = _strict_core_rows(
        coefficient_fit,
        coefficient_tune,
        ctrl_fit,
        ctrl_tune,
    )
    response40, response_meta = _strict_response40_rows(
        coefficient_fit,
        family_fit,
        family_tune,
        response_basis,
        device=device,
    )
    query = {
        split: np.concatenate((core[split], response40[split]), axis=1).astype(
            np.float32
        )
        for split in ("fit", "tune")
    }
    return query, {
        "source": "strict_core_response",
        "fit_scope": "FIT only",
        "tune_privileged_coefficients_used_for_checkpoint_selection_only": True,
        "query_width": int(query["fit"].shape[1]),
        "historical_query_width": 123,
        "current_control_width_delta": int(ctrl_fit.shape[1]) - 19,
        "core": core_meta,
        "response40": response_meta,
    }


def _build_cell_bags(
    *,
    matched_summary_path: Path,
    matched_cells_path: Path,
    control_state_path: Path,
    expected_fit_perts: np.ndarray,
    expected_tune_perts: np.ndarray,
    expected_response_gene_ids: np.ndarray,
    response_mean: np.ndarray,
    response_basis: np.ndarray,
    device: torch.device,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, Any]]:
    with np.load(matched_summary_path, allow_pickle=False) as z:
        cell_ids = np.asarray(z["residual_cell_ids"]).astype(str)
        labels = np.asarray(z["residual_cell_perturbation_labels"]).astype(str)
        split_labels = np.asarray(z["residual_cell_split_labels"]).astype(str)
        gene_ids = np.asarray(z["response_gene_ids"]).astype(str)
    if not np.array_equal(gene_ids, np.asarray(expected_response_gene_ids).astype(str)):
        raise ValueError("teacher cell residual gene axis differs from response bundle")
    if not (
        cell_ids.shape == labels.shape == split_labels.shape
        and cell_ids.shape[0] > 0
    ):
        raise ValueError("teacher cell residual axes differ")

    with np.load(control_state_path, allow_pickle=False) as z:
        control_cell_ids = np.asarray(z["cell_ids"]).astype(str)
        control_coefficients = np.asarray(z["coefficients"], dtype=np.float32)
    control_index = {
        value: idx for idx, value in enumerate(control_cell_ids.tolist())
    }
    try:
        control_rows = np.asarray(
            control_coefficients[
                np.asarray([control_index[value] for value in cell_ids.tolist()], dtype=np.int64)
            ],
            dtype=np.float32,
        )
    except KeyError as exc:
        raise ValueError(f"control state lacks residual cell id {exc.args[0]}") from exc

    cell_residuals = np.load(matched_cells_path, mmap_mode="r")
    if cell_residuals.shape != (cell_ids.shape[0], response_basis.shape[0]):
        raise ValueError(
            "teacher cell residual matrix shape differs from residual/gene axes: "
            f"{cell_residuals.shape}"
        )

    # Project every FIT/TUNE cell into the current strict FIT-only response basis.
    basis_t = torch.as_tensor(
        np.asarray(response_basis, dtype=np.float32),
        dtype=torch.float32,
        device=device,
    )
    mean_t = torch.as_tensor(
        np.asarray(response_mean, dtype=np.float32),
        dtype=torch.float32,
        device=device,
    )
    projected = np.empty(
        (cell_ids.shape[0], response_basis.shape[1]),
        dtype=np.float32,
    )
    chunk = 4096
    with torch.no_grad():
        for start in range(0, cell_ids.shape[0], chunk):
            end = min(start + chunk, cell_ids.shape[0])
            block = torch.as_tensor(
                np.asarray(cell_residuals[start:end], dtype=np.float32),
                dtype=torch.float32,
                device=device,
            )
            projected[start:end] = (
                (block - mean_t) @ basis_t
            ).detach().cpu().numpy().astype(np.float32)
    del basis_t, mean_t, cell_residuals
    torch.cuda.empty_cache()

    cell_rows = np.concatenate((projected, control_rows), axis=1).astype(np.float32)
    index: dict[tuple[str, str], list[int]] = {}
    for idx, (split, label) in enumerate(zip(split_labels.tolist(), labels.tolist())):
        key = (str(split), str(label))
        index.setdefault(key, []).append(idx)

    bags: dict[str, np.ndarray] = {}
    masks: dict[str, np.ndarray] = {}
    selected_counts: dict[str, list[int]] = {}
    for split, perts in (
        ("fit", np.asarray(expected_fit_perts).astype(str)),
        ("tune", np.asarray(expected_tune_perts).astype(str)),
    ):
        bag = np.zeros(
            (perts.shape[0], CELLS_PER_PERT, cell_rows.shape[1]),
            dtype=np.float32,
        )
        mask = np.zeros((perts.shape[0], CELLS_PER_PERT), dtype=bool)
        counts: list[int] = []
        for row, pert in enumerate(perts.tolist()):
            raw = index.get((split, str(pert)))
            if raw is None:
                raise ValueError(f"teacher bag has no cells for {split}:{pert}")
            chosen = _select_even_rows(np.asarray(raw, dtype=np.int64))
            bag[row, : chosen.shape[0]] = cell_rows[chosen]
            mask[row, : chosen.shape[0]] = True
            counts.append(int(chosen.shape[0]))
        bags[split] = bag
        masks[split] = mask
        selected_counts[split] = counts

    # Historical behavior: FIT moments include zero padding in the full bag tensor.
    flat_fit = bags["fit"].reshape(-1, bags["fit"].shape[-1])
    bag_mean = flat_fit.mean(axis=0, keepdims=True)
    bag_std = np.maximum(flat_fit.std(axis=0, keepdims=True), 1.0e-6)
    bags = {
        split: ((value - bag_mean) / bag_std).astype(np.float32)
        for split, value in bags.items()
    }
    return bags, masks, {
        "bag_mode": "matched_response_coeff_control_program",
        "fit_scope": "FIT-only response projection and FIT bag normalization",
        "cells_per_perturbation_limit": CELLS_PER_PERT,
        "response_coefficient_width": int(response_basis.shape[1]),
        "control_program_width": int(control_rows.shape[1]),
        "cell_width": int(cell_rows.shape[1]),
        "residual_cell_count": int(cell_ids.shape[0]),
        "selected_cells": {
            split: {
                "minimum": int(min(counts)),
                "maximum": int(max(counts)),
                "mean": float(np.mean(counts)),
                "total": int(np.sum(counts)),
            }
            for split, counts in selected_counts.items()
        },
        "padding_included_in_fit_standardization": True,
    }


def train_strict_privileged_teacher(
    *,
    matched_summary_path: Path,
    matched_cells_path: Path,
    control_state_path: Path,
    coefficient_fit: np.ndarray,
    coefficient_tune: np.ndarray,
    matched_fit: np.ndarray,
    matched_tune: np.ndarray,
    ctrl_fit: np.ndarray,
    ctrl_tune: np.ndarray,
    family_fit: np.ndarray,
    family_tune: np.ndarray,
    response_mean: np.ndarray,
    response_basis: np.ndarray,
    fit_perts: np.ndarray,
    tune_perts: np.ndarray,
    response_gene_ids: np.ndarray,
    device: torch.device,
) -> StrictTeacherResult:
    """Train the historical privileged teacher on FIT and select on TUNE."""
    if device.type != "cuda":
        raise RuntimeError("strict privileged teacher requires CUDA")

    query, query_meta = _build_teacher_query(
        coefficient_fit,
        coefficient_tune,
        ctrl_fit,
        ctrl_tune,
        family_fit,
        family_tune,
        response_basis,
        device=str(device),
    )
    bags, masks, bag_meta = _build_cell_bags(
        matched_summary_path=matched_summary_path,
        matched_cells_path=matched_cells_path,
        control_state_path=control_state_path,
        expected_fit_perts=fit_perts,
        expected_tune_perts=tune_perts,
        expected_response_gene_ids=response_gene_ids,
        response_mean=response_mean,
        response_basis=response_basis,
        device=device,
    )

    configure_reproducible_torch(TEACHER_SEED, device)
    model = StrictMILTeacher(
        cell_dim=bags["fit"].shape[2],
        query_dim=query["fit"].shape[1],
        coeff_dim=coefficient_fit.shape[1],
    ).to(device)
    initial_state_sha256 = _state_sha256(model.state_dict())
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=TEACHER_LR,
        weight_decay=TEACHER_WEIGHT_DECAY,
        fused=True,
    )
    generator = torch.Generator(device=device)
    generator.manual_seed(TEACHER_SEED)

    bag_fit = torch.as_tensor(bags["fit"], dtype=torch.float32, device=device)
    mask_fit = torch.as_tensor(masks["fit"], dtype=torch.bool, device=device)
    query_fit = torch.as_tensor(query["fit"], dtype=torch.float32, device=device)
    coeff_fit_t = torch.as_tensor(
        coefficient_fit, dtype=torch.float32, device=device
    )
    truth_fit_t = torch.as_tensor(
        np.asarray(matched_fit, dtype=np.float32) - np.asarray(response_mean, dtype=np.float32),
        dtype=torch.float32,
        device=device,
    )
    decoder_t = torch.as_tensor(
        response_basis, dtype=torch.float32, device=device
    )

    bag_tune = torch.as_tensor(bags["tune"], dtype=torch.float32, device=device)
    mask_tune = torch.as_tensor(masks["tune"], dtype=torch.bool, device=device)
    query_tune = torch.as_tensor(query["tune"], dtype=torch.float32, device=device)
    coeff_tune_t = torch.as_tensor(
        coefficient_tune, dtype=torch.float32, device=device
    )

    best_score = -1.0e9
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    history: list[dict[str, float]] = []
    n = int(coeff_fit_t.shape[0])

    for epoch in range(1, TEACHER_EPOCHS + 1):
        order = torch.randperm(n, generator=generator, device=device)
        model.train()
        for start in range(0, n, TEACHER_BATCH_SIZE):
            idx = order[start : start + TEACHER_BATCH_SIZE]
            _z, pred = model(bag_fit[idx], mask_fit[idx], query_fit[idx])
            pred_gene = pred @ decoder_t.T
            loss_coeff = F.mse_loss(pred, coeff_fit_t[idx])
            loss_gene = F.mse_loss(pred_gene, truth_fit_t[idx])
            loss_corr = 1.0 - _rowcorr_torch(pred, coeff_fit_t[idx]).mean()
            loss = (
                loss_coeff
                + TEACHER_GENE_LOSS_WEIGHT * loss_gene
                + TEACHER_CORR_LOSS_WEIGHT * loss_corr
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), TEACHER_GRAD_CLIP)
            optimizer.step()

        if epoch == 1 or epoch % TEACHER_EVAL_EVERY == 0:
            model.eval()
            with torch.no_grad():
                _z_tune, pred_tune = model(bag_tune, mask_tune, query_tune)
                score = float(
                    _rowcorr_torch(pred_tune, coeff_tune_t).mean().detach().cpu()
                )
            history.append(
                {
                    "epoch": float(epoch),
                    "tune_coeff_rowcorr": score,
                }
            )
            print(
                "STRICT_DIRECT_MIL_TEACHER "
                f"epoch={epoch} tune_coeff_rowcorr={score:.12f}",
                flush=True,
            )
            if score > best_score:
                best_score = score
                best_epoch = epoch
                best_state = {
                    key: value.detach().cpu().clone()
                    for key, value in model.state_dict().items()
                }

    if best_state is None:
        raise RuntimeError("strict privileged teacher selected no checkpoint")
    selected_state_sha256 = _state_sha256(best_state)
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        teacher_fit = (
            model(bag_fit, mask_fit, query_fit)[0]
            .detach()
            .cpu()
            .numpy()
            .astype(np.float32)
        )
        teacher_tune = (
            model(bag_tune, mask_tune, query_tune)[0]
            .detach()
            .cpu()
            .numpy()
            .astype(np.float32)
        )

    metadata = {
        "architecture": "historical MILTeacher self_attention/additive",
        "fit_scope": "FIT weights only",
        "selection_scope": "TUNE checkpoint only",
        "refit_after_selection": False,
        "hold_rows_read": 0,
        "seed": TEACHER_SEED,
        "epochs": TEACHER_EPOCHS,
        "batch_size": TEACHER_BATCH_SIZE,
        "learning_rate": TEACHER_LR,
        "weight_decay": TEACHER_WEIGHT_DECAY,
        "gene_loss_weight": TEACHER_GENE_LOSS_WEIGHT,
        "corr_loss_weight": TEACHER_CORR_LOSS_WEIGHT,
        "best_epoch": int(best_epoch),
        "best_tune_coeff_rowcorr": float(best_score),
        "initial_state_sha256": initial_state_sha256,
        "selected_state_sha256": selected_state_sha256,
        "history": history,
        "query": query_meta,
        "bags": bag_meta,
        "teacher_fit_shape": list(teacher_fit.shape),
        "teacher_tune_shape": list(teacher_tune.shape),
    }
    return StrictTeacherResult(
        teacher_fit=teacher_fit,
        teacher_tune=teacher_tune,
        metadata=metadata,
    )
