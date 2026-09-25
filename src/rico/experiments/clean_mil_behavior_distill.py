"""Second clean MIL tranche: privileged retrieval-behavior distillation.

MIL-native design only:
- deployable query sees perturbation identity only;
- FIT memory key may see the same identity plus observed FIT response cells;
- privileged teacher behavior is the leave-one-out donor distribution induced by
  those response-conditioned memory keys;
- student learns that retrieval behavior and reconstructs direct coefficients;
- response geometry is FIT-only, uncentered, unrotated direct SVD64;
- no core83, response40, Hopfield encoder/objective/retrieval machinery;
- TUNE selects all checkpoints/configs; HOLD truth is not read until after the
  complete TUNE ranking is written.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from rico.eval.metrics import pearson_delta
from rico.experiments.clean_mil_ablation import (
    BATCH_SIZE,
    COEFF_ENCODER_RIDGE,
    DEFAULT_EXPERIMENT_ROOT,
    DEFAULT_SCORING,
    DEFAULT_STACK_ROOT,
    DEFAULT_TEACHER_ROOT,
    DIRECT_SVD_DIM,
    GRAD_CLIP,
    HIDDEN_DIM,
    INFERENCE_SUPPORTS,
    INFERENCE_TEMPERATURES,
    LR,
    MAX_CELLS,
    SEED,
    WEIGHT_DECAY,
    _fit_standardize,
    _ridge_predict,
    _rowcorr_np,
    _rowcorr_torch,
    _seed,
    _select_even_rows,
    _sha256_file,
    _write_json,
)

DEFAULT_OUTPUT = DEFAULT_EXPERIMENT_ROOT / "clean_mil_behavior_distill"
EPOCHS = 80
EVAL_EVERY = 10


@dataclass(frozen=True)
class Arm:
    name: str
    response_mode: Literal["concat", "residual", "gated_residual", "none"] = "concat"
    latent_dim: int = 128
    teacher_distribution_temperature: float = 0.08
    student_train_temperature: float = 0.10
    behavior_distill_weight: float = 1.0
    embedding_distill_weight: float = 0.0
    retrieval_corr_weight: float = 0.20
    teacher_coeff_weight: float = 1.0
    teacher_corr_weight: float = 0.20
    teacher_gene_weight: float = 0.0
    teacher_retrieval_weight: float = 0.0
    cell_limit: int = 192


ARMS: tuple[Arm, ...] = (
    Arm(name="cosine_repro", behavior_distill_weight=0.0, embedding_distill_weight=1.0),
    Arm(name="behavior_base"),
    Arm(name="behavior_t004", teacher_distribution_temperature=0.04),
    Arm(name="behavior_t012", teacher_distribution_temperature=0.12),
    Arm(name="behavior_t020", teacher_distribution_temperature=0.20),
    Arm(name="behavior_w025", behavior_distill_weight=0.25),
    Arm(name="behavior_w2", behavior_distill_weight=2.0),
    Arm(name="behavior_plus_cos025", embedding_distill_weight=0.25),
    Arm(name="behavior_lat64", latent_dim=64),
    Arm(name="behavior_lat96", latent_dim=96),
    Arm(name="response_residual", response_mode="residual"),
    Arm(name="response_gated", response_mode="gated_residual"),
    Arm(name="teacher_gene025", teacher_gene_weight=0.25),
    Arm(name="teacher_gene1", teacher_gene_weight=1.0),
    Arm(name="teacher_retr025", teacher_retrieval_weight=0.25),
    Arm(name="teacher_retr1", teacher_retrieval_weight=1.0),
    Arm(name="behavior_cells64", cell_limit=64),
    Arm(name="identity_only_behavior", response_mode="none"),
)


@dataclass
class DataBundle:
    identity: dict[str, np.ndarray]
    coeff: dict[str, np.ndarray]
    decoder: np.ndarray
    matched_fit: np.ndarray
    shift_fit: np.ndarray
    shift_tune_truth: np.ndarray
    shift_tune_pred: np.ndarray
    shift_hold_pred: np.ndarray
    perts: dict[str, np.ndarray]
    truth_tune: np.ndarray
    scoring_path: Path
    bags_fit: np.ndarray
    masks_fit: np.ndarray
    coefficient_mean: np.ndarray
    coefficient_std: np.ndarray
    diagnostics: dict[str, Any]


def _load_data(
    *,
    stack_root: Path,
    scoring_path: Path,
    teacher_root: Path,
    max_cells: int,
    device: torch.device,
) -> DataBundle:
    family_path = stack_root / "family64.npz"
    targets_path = stack_root / "response_target_bundle.npz"
    ctrl_path = stack_root / "ctrl19_holdout.npz"
    teacher_summary = (
        teacher_root
        / "build_matched_control_residuals/matched_control_residuals/responses/matched_control_residuals.npz"
    )
    teacher_cells = (
        teacher_root
        / "build_matched_control_residuals/matched_control_residual_cells/responses/matched_control_residual_cells.npy"
    )
    for path in (family_path, targets_path, ctrl_path, scoring_path, teacher_summary, teacher_cells):
        if not path.exists():
            raise FileNotFoundError(path)

    with np.load(family_path, allow_pickle=False) as z:
        family = {
            "fit": np.asarray(z["family64_fit"], dtype=np.float32),
            "tune": np.asarray(z["family64_tune"], dtype=np.float32),
            "hold": np.asarray(
                z["family64_hold_proxy"] if "family64_hold_proxy" in z.files else z["family64_hold"],
                dtype=np.float32,
            ),
        }
        family_perts = {
            "fit": np.asarray(z["perts_fit"]).astype(str),
            "tune": np.asarray(z["perts_tune"]).astype(str),
            "hold": np.asarray(
                z["perts_hold_proxy"] if "perts_hold_proxy" in z.files else z["perts_hold"]
            ).astype(str),
        }
    identity_fit, identity_tune, identity_hold = _fit_standardize(
        family["fit"], family["tune"], family["hold"]
    )
    identity = {"fit": identity_fit, "tune": identity_tune, "hold": identity_hold}

    with np.load(targets_path, allow_pickle=False) as z:
        coeff_fit = np.asarray(z["coefficient_targets_fit"], dtype=np.float32)
        coeff_tune = np.asarray(z["coefficient_targets_tune"], dtype=np.float32)
        decoder = np.asarray(z["response_decoder"], dtype=np.float32)
        matched_fit = np.asarray(z["matched_delta_fit"], dtype=np.float32)
        shift_fit = np.asarray(z["gene_shift_fit"], dtype=np.float32)
        shift_tune_truth = np.asarray(z["gene_shift_tune"], dtype=np.float32)
        target_perts = {
            "fit": np.asarray(z["perts_fit"]).astype(str),
            "tune": np.asarray(z["perts_tune"]).astype(str),
            "hold": np.asarray(z["perts_hold"]).astype(str),
        }
        response_gene_ids = np.asarray(z["response_gene_ids"]).astype(str)
    for split in ("fit", "tune", "hold"):
        if not np.array_equal(family_perts[split], target_perts[split]):
            raise ValueError(f"family/target perturbation order differs: {split}")

    # Uncentered FIT-only direct SVD of current response coefficients.
    _u, singular, vh = np.linalg.svd(np.asarray(coeff_fit, dtype=np.float64), full_matrices=False)
    response_basis = np.asarray(vh[:DIRECT_SVD_DIM].T, dtype=np.float32)
    response_fit = np.asarray(coeff_fit @ response_basis, dtype=np.float32)

    # Direct gene residual -> coefficient -> direct-SVD64 projection.
    gram = np.asarray(decoder.T @ decoder, dtype=np.float64)
    reg = gram + COEFF_ENCODER_RIDGE * np.eye(gram.shape[0], dtype=np.float64)
    coefficient_encoder = (np.asarray(decoder, dtype=np.float64) @ np.linalg.inv(reg)).astype(np.float32)
    gene_to_response64 = np.asarray(coefficient_encoder @ response_basis, dtype=np.float32)

    with np.load(teacher_summary, allow_pickle=False) as z:
        cell_ids = np.asarray(z["residual_cell_ids"]).astype(str)
        labels = np.asarray(z["residual_cell_perturbation_labels"]).astype(str)
        split_labels = np.asarray(z["residual_cell_split_labels"]).astype(str)
        residual_gene_ids = np.asarray(z["response_gene_ids"]).astype(str)
    if not np.array_equal(residual_gene_ids, response_gene_ids):
        raise ValueError("teacher residual gene axis differs from target bundle")

    residuals = np.load(teacher_cells, mmap_mode="r")
    if residuals.shape != (cell_ids.shape[0], decoder.shape[0]):
        raise ValueError(f"teacher residual shape differs: {residuals.shape}")
    projected = np.empty((cell_ids.shape[0], DIRECT_SVD_DIM), dtype=np.float32)
    projection_t = torch.as_tensor(gene_to_response64, dtype=torch.float32, device=device)
    with torch.no_grad():
        for start in range(0, cell_ids.shape[0], 4096):
            end = min(start + 4096, cell_ids.shape[0])
            block = torch.as_tensor(
                np.asarray(residuals[start:end], dtype=np.float32),
                dtype=torch.float32,
                device=device,
            )
            projected[start:end] = (block @ projection_t).cpu().numpy().astype(np.float32)
    del residuals, projection_t
    torch.cuda.empty_cache()

    # Column scaling only; no row centering and no response-basis rotation.
    response_mean = response_fit.mean(axis=0, keepdims=True)
    response_std = np.maximum(response_fit.std(axis=0, keepdims=True), 1.0e-6)
    projected = ((projected - response_mean) / response_std).astype(np.float32)
    response_fit_z = ((response_fit - response_mean) / response_std).astype(np.float32)

    index: dict[tuple[str, str], list[int]] = {}
    for row, (split, pert) in enumerate(zip(split_labels.tolist(), labels.tolist(), strict=True)):
        index.setdefault((str(split), str(pert)), []).append(row)

    bags = np.zeros((target_perts["fit"].shape[0], max_cells, DIRECT_SVD_DIM), dtype=np.float32)
    masks = np.zeros((target_perts["fit"].shape[0], max_cells), dtype=bool)
    counts: list[int] = []
    for row, pert in enumerate(target_perts["fit"].tolist()):
        raw = index.get(("fit", str(pert)))
        if raw is None:
            raise ValueError(f"no FIT response cells for {pert}")
        chosen = _select_even_rows(np.asarray(raw, dtype=np.int64), max_cells)
        bags[row, : chosen.size] = projected[chosen]
        masks[row, : chosen.size] = True
        counts.append(int(chosen.size))

    with np.load(ctrl_path, allow_pickle=False) as z:
        ctrl_fit = np.asarray(z["ctrl19_fit"], dtype=np.float32)
        ctrl_decoder = np.asarray(z["cluster_decoder"], dtype=np.float32)
        pred_ctrl_tune = (
            np.asarray(z["cluster_probability_tune"], dtype=np.float32) @ ctrl_decoder
        ).astype(np.float32)
        pred_ctrl_hold = (
            np.asarray(z["cluster_probability_hold"], dtype=np.float32) @ ctrl_decoder
        ).astype(np.float32)
        ctrl_perts = {
            "fit": np.asarray(z["perts_fit"]).astype(str),
            "tune": np.asarray(z["perts_tune"]).astype(str),
            "hold": np.asarray(z["perts_hold"]).astype(str),
        }
    for split in ("fit", "tune", "hold"):
        if not np.array_equal(ctrl_perts[split], target_perts[split]):
            raise ValueError(f"ctrl/target perturbation order differs: {split}")

    shift_rows = []
    for penalty in (0.1, 1.0, 10.0, 100.0, 1_000.0, 10_000.0, 100_000.0):
        pred = _ridge_predict(ctrl_fit, shift_fit, pred_ctrl_tune, penalty)
        shift_rows.append({"penalty": float(penalty), "tune_rowcorr": _rowcorr_np(pred, shift_tune_truth)})
    shift_best = max(shift_rows, key=lambda row: row["tune_rowcorr"])
    shift_tune_pred = _ridge_predict(
        ctrl_fit, shift_fit, pred_ctrl_tune, float(shift_best["penalty"])
    )
    shift_hold_pred = _ridge_predict(
        ctrl_fit, shift_fit, pred_ctrl_hold, float(shift_best["penalty"])
    )

    # TUNE only. HOLD truth is intentionally not read here.
    with np.load(scoring_path, allow_pickle=False) as z:
        truth_tune = np.asarray(z["global_delta_tune"], dtype=np.float32)
        scoring_fit = np.asarray(z["perts_fit"]).astype(str)
        scoring_tune = np.asarray(z["perts_tune"]).astype(str)
    if not np.array_equal(scoring_fit, target_perts["fit"]):
        raise ValueError("scoring FIT order differs")
    if not np.array_equal(scoring_tune, target_perts["tune"]):
        raise ValueError("scoring TUNE order differs")

    coefficient_mean = coeff_fit.mean(axis=0, keepdims=True).astype(np.float32)
    coefficient_std = np.maximum(coeff_fit.std(axis=0, keepdims=True), 1.0e-6).astype(np.float32)

    aggregate_projection = np.asarray(matched_fit @ gene_to_response64, dtype=np.float32)
    diagnostics = {
        "contract": {
            "query": "perturbation identity only",
            "fit_memory_key": "identity plus observed FIT response cells",
            "tune_hold_observed_response": False,
            "direct_svd_centered": False,
            "response_basis_rotation": False,
            "core83": False,
            "response40": False,
            "hold_truth_read_during_load": False,
        },
        "source_sha256": {
            "family64": _sha256_file(family_path),
            "response_target_bundle": _sha256_file(targets_path),
            "ctrl19_holdout": _sha256_file(ctrl_path),
            "scoring_truth": _sha256_file(scoring_path),
            "teacher_summary": _sha256_file(teacher_summary),
            "teacher_cells": _sha256_file(teacher_cells),
        },
        "direct_svd": {
            "rank": DIRECT_SVD_DIM,
            "centered": False,
            "rotated": False,
            "leading_singular_value": float(singular[0]),
            "aggregate_response64_rowcorr": _rowcorr_np(aggregate_projection, response_fit),
            "aggregate_response64_rmse": float(np.sqrt(np.mean((aggregate_projection - response_fit) ** 2))),
        },
        "bags": {
            "max_cells": max_cells,
            "minimum": int(min(counts)),
            "maximum": int(max(counts)),
            "mean": float(np.mean(counts)),
        },
        "shift_selection": {"selected": shift_best, "candidates": shift_rows},
    }
    return DataBundle(
        identity=identity,
        coeff={"fit": coeff_fit, "tune": coeff_tune},
        decoder=decoder,
        matched_fit=matched_fit,
        shift_fit=shift_fit,
        shift_tune_truth=shift_tune_truth,
        shift_tune_pred=shift_tune_pred,
        shift_hold_pred=shift_hold_pred,
        perts=target_perts,
        truth_tune=truth_tune,
        scoring_path=scoring_path,
        bags_fit=bags,
        masks_fit=masks,
        coefficient_mean=coefficient_mean,
        coefficient_std=coefficient_std,
        diagnostics=diagnostics,
    )


class BehavioralMIL(nn.Module):
    """Privileged memory-key teacher plus identity-only deployable query."""

    def __init__(self, identity_dim: int, arm: Arm) -> None:
        super().__init__()
        self.arm = arm
        self.query_trunk = nn.Sequential(
            nn.Linear(identity_dim, HIDDEN_DIM),
            nn.SiLU(),
            nn.LayerNorm(HIDDEN_DIM),
            nn.Linear(HIDDEN_DIM, HIDDEN_DIM),
            nn.SiLU(),
        )
        # Separate key path was the strongest architecture in tranche 1.
        self.key_trunk = copy.deepcopy(self.query_trunk)
        self.response_encoder = nn.Sequential(
            nn.Linear(DIRECT_SVD_DIM, HIDDEN_DIM),
            nn.SiLU(),
            nn.LayerNorm(HIDDEN_DIM),
            nn.Linear(HIDDEN_DIM, HIDDEN_DIM),
        )
        self.attn_v = nn.Linear(HIDDEN_DIM, HIDDEN_DIM)
        self.attn_w = nn.Linear(HIDDEN_DIM, 1, bias=False)
        self.response_to_identity = nn.Linear(HIDDEN_DIM, HIDDEN_DIM)
        self.gate = nn.Linear(HIDDEN_DIM * 2, HIDDEN_DIM)

        key_width = HIDDEN_DIM * 2 if arm.response_mode == "concat" else HIDDEN_DIM
        self.key_head = nn.Linear(key_width, arm.latent_dim)
        self.query_head = nn.Linear(HIDDEN_DIM, arm.latent_dim)
        self.teacher_coeff_head = nn.Sequential(
            nn.LayerNorm(arm.latent_dim),
            nn.Linear(arm.latent_dim, HIDDEN_DIM),
            nn.SiLU(),
            nn.Linear(HIDDEN_DIM, 210),
        )

    def query(self, identity: torch.Tensor) -> torch.Tensor:
        hidden = self.query_trunk(identity)
        return F.normalize(self.query_head(hidden), dim=1)

    def key(
        self,
        identity: torch.Tensor,
        bag: torch.Tensor,
        mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        identity_h = self.key_trunk(identity)
        if self.arm.response_mode == "none":
            response_h = torch.zeros_like(identity_h)
        else:
            cell_h = self.response_encoder(bag)
            conditioned = cell_h + identity_h[:, None, :]
            logits = self.attn_w(torch.tanh(self.attn_v(conditioned))).squeeze(-1)
            logits = logits.masked_fill(~mask, -1.0e9)
            weights = torch.softmax(logits, dim=1)
            response_h = (weights[:, :, None] * cell_h).sum(dim=1)

        if self.arm.response_mode == "concat":
            key_input = torch.cat((identity_h, response_h), dim=1)
        elif self.arm.response_mode == "residual":
            key_input = identity_h + self.response_to_identity(response_h)
        elif self.arm.response_mode == "gated_residual":
            response_delta = self.response_to_identity(response_h)
            gate = torch.sigmoid(self.gate(torch.cat((identity_h, response_h), dim=1)))
            key_input = identity_h + gate * response_delta
        elif self.arm.response_mode == "none":
            key_input = identity_h
        else:
            raise ValueError(self.arm.response_mode)

        key = F.normalize(self.key_head(key_input), dim=1)
        coeff_z = self.teacher_coeff_head(key)
        return key, coeff_z


def _full_key_bank(
    model: BehavioralMIL,
    identity_fit: torch.Tensor,
    bags_fit: torch.Tensor,
    masks_fit: torch.Tensor,
    *,
    cell_limit: int,
) -> torch.Tensor:
    model.eval()
    rows = []
    with torch.no_grad():
        for start in range(0, identity_fit.shape[0], 256):
            end = min(start + 256, identity_fit.shape[0])
            key, _ = model.key(
                identity_fit[start:end],
                bags_fit[start:end, :cell_limit],
                masks_fit[start:end, :cell_limit],
            )
            rows.append(key)
    return torch.cat(rows, dim=0)


def _distribution(
    query: torch.Tensor,
    key_bank: torch.Tensor,
    *,
    temperature: float,
    support: int,
    self_indices: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    logits = query @ key_bank.T
    if self_indices is not None:
        rows = torch.arange(logits.shape[0], device=logits.device)
        logits = logits.clone()
        # Use a large finite mask rather than -inf so zero-target KL terms
        # cannot form 0 * inf -> NaN on the leave-one-out diagonal.
        logits[rows, self_indices] = -1.0e9

    if support > 0 and support < logits.shape[1]:
        top = torch.topk(logits, k=support, dim=1)
        local = torch.softmax(top.values / float(temperature), dim=1)
        dense = torch.zeros_like(logits)
        dense.scatter_(1, top.indices, local)
        return dense, logits

    dense = torch.softmax(logits / float(temperature), dim=1)
    return dense, logits


def _tune_grid(
    model: BehavioralMIL,
    data: DataBundle,
    arm: Arm,
    *,
    device: torch.device,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    identity_fit = torch.as_tensor(data.identity["fit"], device=device)
    identity_tune = torch.as_tensor(data.identity["tune"], device=device)
    bags_fit = torch.as_tensor(data.bags_fit, device=device)
    masks_fit = torch.as_tensor(data.masks_fit, device=device)
    memory = torch.as_tensor(data.coeff["fit"], device=device)
    keys = _full_key_bank(
        model, identity_fit, bags_fit, masks_fit, cell_limit=arm.cell_limit
    )
    model.eval()
    with torch.no_grad():
        query = model.query(identity_tune)

    rows = []
    best = None
    for temperature in INFERENCE_TEMPERATURES:
        for support in INFERENCE_SUPPORTS:
            with torch.no_grad():
                weights, _ = _distribution(
                    query,
                    keys,
                    temperature=float(temperature),
                    support=int(support),
                )
                pred_coeff = weights @ memory
            coeff_np = pred_coeff.cpu().numpy().astype(np.float32)
            gene = (coeff_np @ data.decoder.T + data.shift_tune_pred).astype(np.float32)
            row = {
                "temperature": float(temperature),
                "support": int(support),
                "tune_coeff_rowcorr": _rowcorr_np(coeff_np, data.coeff["tune"]),
                "tune_PearsonDelta": float(pearson_delta(gene, data.truth_tune)),
            }
            rows.append(row)
            if best is None or row["tune_PearsonDelta"] > best["tune_PearsonDelta"]:
                best = dict(row)
    if best is None:
        raise RuntimeError("TUNE grid produced no candidate")
    return best, rows


def _train_arm(
    data: DataBundle,
    arm: Arm,
    *,
    device: torch.device,
    epochs: int,
) -> dict[str, Any]:
    _seed(SEED)
    model = BehavioralMIL(data.identity["fit"].shape[1], arm).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LR,
        weight_decay=WEIGHT_DECAY,
        fused=device.type == "cuda",
    )

    identity_fit = torch.as_tensor(data.identity["fit"], device=device)
    bags_fit = torch.as_tensor(data.bags_fit, device=device)
    masks_fit = torch.as_tensor(data.masks_fit, device=device)
    coeff_fit = torch.as_tensor(data.coeff["fit"], device=device)
    coeff_mean = torch.as_tensor(data.coefficient_mean, device=device)
    coeff_std = torch.as_tensor(data.coefficient_std, device=device)
    coeff_z = (coeff_fit - coeff_mean) / coeff_std
    decoder = torch.as_tensor(data.decoder, device=device)
    matched_fit = torch.as_tensor(data.matched_fit, device=device)

    generator = torch.Generator(device=device)
    generator.manual_seed(SEED + 41)
    n = identity_fit.shape[0]
    best_state = None
    best_tune = None
    best_grid = None
    best_epoch = 0
    history = []

    for epoch in range(1, int(epochs) + 1):
        key_bank = _full_key_bank(
            model, identity_fit, bags_fit, masks_fit, cell_limit=arm.cell_limit
        ).detach()
        model.train()
        order = torch.randperm(n, generator=generator, device=device)
        running = 0.0
        batches = 0

        for start in range(0, n, BATCH_SIZE):
            idx = order[start : start + BATCH_SIZE]
            key, teacher_coeff_z = model.key(
                identity_fit[idx],
                bags_fit[idx, : arm.cell_limit],
                masks_fit[idx, : arm.cell_limit],
            )
            query = model.query(identity_fit[idx])

            teacher_coeff = teacher_coeff_z * coeff_std + coeff_mean
            teacher_coeff_loss = F.mse_loss(teacher_coeff_z, coeff_z[idx])
            teacher_corr_loss = 1.0 - _rowcorr_torch(
                teacher_coeff, coeff_fit[idx]
            ).mean()
            teacher_gene = teacher_coeff @ decoder.T
            teacher_gene_loss = F.mse_loss(teacher_gene, matched_fit[idx])

            # Privileged teacher retrieval behavior: each current FIT key queries
            # the epoch-lagged privileged FIT key bank, leave-one-out.
            teacher_weights, teacher_logits = _distribution(
                key,
                key_bank,
                temperature=float(arm.teacher_distribution_temperature),
                support=0,
                self_indices=idx,
            )
            teacher_retrieved = teacher_weights @ coeff_fit
            teacher_retrieval_loss = F.mse_loss(
                (teacher_retrieved - coeff_mean) / coeff_std,
                coeff_z[idx],
            )

            # Deployable student behavior over the exact same fixed key bank.
            _student_weights_unused, student_logits = _distribution(
                query,
                key_bank,
                temperature=float(arm.student_train_temperature),
                support=0,
                self_indices=idx,
            )
            rows = torch.arange(idx.shape[0], device=device)
            self_mask = torch.ones_like(student_logits, dtype=torch.bool)
            self_mask[rows, idx] = False

            student_scaled = student_logits / float(arm.student_train_temperature)
            teacher_scaled = teacher_logits.detach() / float(arm.teacher_distribution_temperature)
            student_scaled = student_scaled.masked_fill(~self_mask, -1.0e9)
            teacher_scaled = teacher_scaled.masked_fill(~self_mask, -1.0e9)

            student_logprob = F.log_softmax(student_scaled, dim=1)
            teacher_prob = torch.softmax(teacher_scaled, dim=1)
            safe_student_logprob = torch.where(
                self_mask, student_logprob, torch.zeros_like(student_logprob)
            )
            safe_teacher_prob = torch.where(
                self_mask, teacher_prob, torch.zeros_like(teacher_prob)
            )
            behavior_loss = F.kl_div(
                safe_student_logprob,
                safe_teacher_prob,
                reduction="batchmean",
            )

            student_weights = torch.softmax(student_scaled, dim=1)
            pred_coeff = student_weights @ coeff_fit
            retrieval_mse = F.mse_loss(
                (pred_coeff - coeff_mean) / coeff_std,
                coeff_z[idx],
            )
            retrieval_corr = 1.0 - _rowcorr_torch(pred_coeff, coeff_fit[idx]).mean()
            embedding_distill = 1.0 - F.cosine_similarity(
                query,
                key.detach(),
                dim=1,
            ).mean()

            loss = (
                float(arm.teacher_coeff_weight) * teacher_coeff_loss
                + float(arm.teacher_corr_weight) * teacher_corr_loss
                + float(arm.teacher_gene_weight) * teacher_gene_loss
                + float(arm.teacher_retrieval_weight) * teacher_retrieval_loss
                + retrieval_mse
                + float(arm.retrieval_corr_weight) * retrieval_corr
                + float(arm.behavior_distill_weight) * behavior_loss
                + float(arm.embedding_distill_weight) * embedding_distill
            )
            if not torch.isfinite(loss):
                raise RuntimeError(
                    f"non-finite loss arm={arm.name} epoch={epoch} "
                    f"teacher_coeff={float(teacher_coeff_loss.detach().cpu())} "
                    f"teacher_corr={float(teacher_corr_loss.detach().cpu())} "
                    f"teacher_gene={float(teacher_gene_loss.detach().cpu())} "
                    f"teacher_retrieval={float(teacher_retrieval_loss.detach().cpu())} "
                    f"retrieval_mse={float(retrieval_mse.detach().cpu())} "
                    f"retrieval_corr={float(retrieval_corr.detach().cpu())} "
                    f"behavior={float(behavior_loss.detach().cpu())} "
                    f"embedding={float(embedding_distill.detach().cpu())}"
                )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            optimizer.step()
            running += float(loss.detach().cpu())
            batches += 1

        if epoch != 1 and epoch % EVAL_EVERY != 0 and epoch != int(epochs):
            continue
        tune_best, tune_grid = _tune_grid(model, data, arm, device=device)
        row = {
            "epoch": int(epoch),
            "loss": running / max(batches, 1),
            **tune_best,
        }
        history.append(row)
        print(
            "MIL_BEHAVIOR_TRAIN",
            json.dumps({"arm": arm.name, **row}, sort_keys=True),
            flush=True,
        )
        if best_tune is None or tune_best["tune_PearsonDelta"] > best_tune["tune_PearsonDelta"]:
            best_tune = dict(tune_best)
            best_grid = tune_grid
            best_epoch = int(epoch)
            best_state = {
                name: tensor.detach().cpu().clone()
                for name, tensor in model.state_dict().items()
            }

    if best_state is None or best_tune is None:
        raise RuntimeError(f"no selected checkpoint for {arm.name}")
    return {
        "arm": asdict(arm),
        "best_epoch": best_epoch,
        "best_tune": best_tune,
        "best_grid": best_grid,
        "history": history,
        "state_dict": best_state,
    }


def _open_hold_truth(data: DataBundle) -> np.ndarray:
    """The only function that reads global HOLD truth."""
    with np.load(data.scoring_path, allow_pickle=False) as z:
        truth_hold = np.asarray(z["global_delta_hold"], dtype=np.float32)
        perts_hold = np.asarray(z["perts_hold"]).astype(str)
    if not np.array_equal(perts_hold, data.perts["hold"]):
        raise ValueError("scoring HOLD order differs")
    return truth_hold


def _hold_score(
    trained: dict[str, Any],
    data: DataBundle,
    truth_hold: np.ndarray,
    *,
    device: torch.device,
) -> float:
    arm = Arm(**trained["arm"])
    model = BehavioralMIL(data.identity["fit"].shape[1], arm).to(device)
    model.load_state_dict(trained["state_dict"])
    model.eval()
    identity_fit = torch.as_tensor(data.identity["fit"], device=device)
    identity_hold = torch.as_tensor(data.identity["hold"], device=device)
    bags_fit = torch.as_tensor(data.bags_fit, device=device)
    masks_fit = torch.as_tensor(data.masks_fit, device=device)
    memory = torch.as_tensor(data.coeff["fit"], device=device)
    keys = _full_key_bank(
        model, identity_fit, bags_fit, masks_fit, cell_limit=arm.cell_limit
    )
    with torch.no_grad():
        query = model.query(identity_hold)
        weights, _ = _distribution(
            query,
            keys,
            temperature=float(trained["best_tune"]["temperature"]),
            support=int(trained["best_tune"]["support"]),
        )
        coeff = weights @ memory
    gene = (
        coeff.cpu().numpy().astype(np.float32) @ data.decoder.T
        + data.shift_hold_pred
    ).astype(np.float32)
    return float(pearson_delta(gene, truth_hold))


def execute(
    *,
    stack_root: Path,
    scoring_path: Path,
    teacher_root: Path,
    output_root: Path,
    epochs: int,
) -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("behavior-distillation MIL requires CUDA")
    device = torch.device("cuda")
    _seed(SEED)
    output_root.mkdir(parents=True, exist_ok=True)

    data = _load_data(
        stack_root=stack_root,
        scoring_path=scoring_path,
        teacher_root=teacher_root,
        max_cells=MAX_CELLS,
        device=device,
    )
    _write_json(output_root / "data_contract.json", data.diagnostics)
    print("MIL_BEHAVIOR_DATA", json.dumps(data.diagnostics, sort_keys=True), flush=True)

    trained_rows = []
    for index, arm in enumerate(ARMS):
        print(
            "MIL_BEHAVIOR_ARM_START",
            json.dumps({"index": index, "count": len(ARMS), "arm": asdict(arm)}, sort_keys=True),
            flush=True,
        )
        trained = _train_arm(data, arm, device=device, epochs=epochs)
        trained_rows.append(trained)
        print(
            "MIL_BEHAVIOR_ARM_TUNE",
            json.dumps(
                {
                    "arm": arm.name,
                    "best_epoch": trained["best_epoch"],
                    "best_tune": trained["best_tune"],
                },
                sort_keys=True,
            ),
            flush=True,
        )
        torch.cuda.empty_cache()

    order = sorted(
        range(len(trained_rows)),
        key=lambda i: trained_rows[i]["best_tune"]["tune_PearsonDelta"],
        reverse=True,
    )
    ranking = [
        {
            "rank": rank + 1,
            "arm": trained_rows[i]["arm"]["name"],
            "best_epoch": trained_rows[i]["best_epoch"],
            "best_tune": trained_rows[i]["best_tune"],
        }
        for rank, i in enumerate(order)
    ]
    _write_json(output_root / "tune_ranking.json", ranking)
    print(
        "MIL_BEHAVIOR_TUNE_FREEZE",
        json.dumps({"ranking": ranking}, sort_keys=True),
        flush=True,
    )

    # HOLD first becomes accessible here.
    truth_hold = _open_hold_truth(data)
    hold_rows = []
    for trained in trained_rows:
        score = _hold_score(trained, data, truth_hold, device=device)
        row = {
            "arm": trained["arm"],
            "best_epoch": trained["best_epoch"],
            "best_tune": trained["best_tune"],
            "hold_PearsonDelta": score,
        }
        hold_rows.append(row)
        print(
            "MIL_BEHAVIOR_HOLD",
            json.dumps(
                {
                    "arm": trained["arm"]["name"],
                    "hold_PearsonDelta": score,
                    "best_tune": trained["best_tune"],
                },
                sort_keys=True,
            ),
            flush=True,
        )

    selected = trained_rows[order[0]]
    winner = next(row for row in hold_rows if row["arm"]["name"] == selected["arm"]["name"])
    torch.save(
        {
            "schema_version": 1,
            "arm": selected["arm"],
            "best_epoch": selected["best_epoch"],
            "best_tune": selected["best_tune"],
            "state_dict": selected["state_dict"],
        },
        output_root / "selected_model.pt",
    )
    summary = {
        "schema_version": 1,
        "experiment": "clean_mil_behavior_distill",
        "selection": "TUNE only; HOLD opened after persisted global TUNE ranking",
        "winner_selected_on_tune": selected["arm"]["name"],
        "winner": winner,
        "tune_ranking": ranking,
        "ablation_results": hold_rows,
        "data_diagnostics": data.diagnostics,
    }
    _write_json(output_root / "summary.json", summary)
    print("MIL_BEHAVIOR_FINAL", json.dumps(summary, sort_keys=True), flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stack-root", type=Path, default=DEFAULT_STACK_ROOT)
    parser.add_argument("--scoring", type=Path, default=DEFAULT_SCORING)
    parser.add_argument("--teacher-root", type=Path, default=DEFAULT_TEACHER_ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    execute(
        stack_root=args.stack_root.resolve(),
        scoring_path=args.scoring.resolve(),
        teacher_root=args.teacher_root.resolve(),
        output_root=args.output.resolve(),
        epochs=int(args.epochs),
    )


if __name__ == "__main__":
    main()
