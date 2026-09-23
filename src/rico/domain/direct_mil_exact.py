"""Faithful Direct MIL replay on the current RICO response geometry.

This module ports the active v1952/v1953 one-slot Direct MIL computation:
a cell-bag attention teacher, a transformed-memory prototype student, and the
final Family64-anchored donor scorer. Historical artifacts are replaced by
current RICO inputs, but the active model/training equations are retained.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from rico.domain.hopfield.model import configure_reproducible_torch

SEED = 123_460
HIDDEN_DIM = 256
LATENT_DIM = 128
COEFF_DIM = 210
CELLS_PER_PERT = 192
BATCH_SIZE = 128
TEACHER_EPOCHS = 48
STUDENT_EPOCHS = 96
EVAL_EVERY = 8
LEARNING_RATE = 1.0e-3
WEIGHT_DECAY = 1.0e-4
GRAD_CLIP = 5.0
CORR_WEIGHT = 0.20
GENE_WEIGHT = 1.0
STUDENT_POOL_WEIGHT = 1.0
STUDENT_TRAIN_TEMP = 0.06
INFERENCE_TEMP = 0.10
INFERENCE_FAMILY_WEIGHT = 12.0
MODEL_SEED_OFFSET = 23
BATCH_SEED_OFFSET = 29
MEMORY_RIDGE = 1.0
MEMORY_NEIGHBOR_COUNT = 4
MEMORY_NEIGHBOR_BLEND = 0.30


class DirectMILExactError(ValueError):
    """Report one exact-replay contract violation."""


@dataclass(frozen=True, slots=True)
class ExactReplayInputs:
    """Current RICO arrays used by the exact live replay."""

    teacher_query: dict[str, np.ndarray]
    student_query: dict[str, np.ndarray]
    family: dict[str, np.ndarray]
    bags: dict[str, np.ndarray]
    bag_mask: dict[str, np.ndarray]
    coefficient: dict[str, np.ndarray]
    matched_truth: dict[str, np.ndarray]
    decoder: np.ndarray
    perturbations: dict[str, np.ndarray]


@dataclass(frozen=True, slots=True)
class TeacherTrainResult:
    """Selected live teacher and identity rows."""

    model: "MILTeacher"
    teacher_z: dict[str, np.ndarray]
    best_epoch: int
    best_score: float
    history: list[dict[str, float]]
    optimizer_state: dict[str, Any]


@dataclass(frozen=True, slots=True)
class StudentTrainResult:
    """Selected one-slot student and transformed coefficient memory."""

    model: "OneSlotPrototypeStudent"
    coefficient_memory: np.ndarray
    best_epoch: int
    best_score: float
    history: list[dict[str, float]]
    optimizer_state: dict[str, Any]


class MILTeacher(nn.Module):
    """Historical additive attention-MIL teacher over treated-cell bags."""

    def __init__(
        self,
        cell_dim: int,
        query_dim: int,
        hidden_dim: int = HIDDEN_DIM,
        latent_dim: int = LATENT_DIM,
        coeff_dim: int = COEFF_DIM,
    ) -> None:
        super().__init__()
        self.cell = nn.Sequential(
            nn.Linear(int(cell_dim), int(hidden_dim)),
            nn.SiLU(),
            nn.LayerNorm(int(hidden_dim)),
            nn.Linear(int(hidden_dim), int(latent_dim)),
        )
        self.query = nn.Sequential(
            nn.Linear(int(query_dim), int(hidden_dim)),
            nn.SiLU(),
            nn.Linear(int(hidden_dim), int(latent_dim)),
        )
        self.attn_v = nn.Linear(int(latent_dim), int(latent_dim))
        self.attn_w = nn.Linear(int(latent_dim), 1, bias=False)
        self.head = nn.Sequential(
            nn.LayerNorm(int(latent_dim)),
            nn.Linear(int(latent_dim), int(hidden_dim)),
            nn.SiLU(),
            nn.Linear(int(hidden_dim), int(coeff_dim)),
        )

    def forward(
        self,
        bag: torch.Tensor,
        mask: torch.Tensor,
        query: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return normalized teacher identity and coefficient prediction."""
        cell_h = self.cell(bag)
        query_h = self.query(query)
        value_h = cell_h + query_h[:, None, :]
        logits = self.attn_w(torch.tanh(self.attn_v(value_h))).squeeze(-1)
        logits = logits.masked_fill(~mask, -1.0e9)
        weights = torch.softmax(logits, dim=1)
        z = torch.sum(weights[:, :, None] * value_h, dim=1)
        return F.normalize(z, dim=1), self.head(z)


class OneSlotPrototypeStudent(nn.Module):
    """Historical one-slot proto4 student with no degenerate router head."""

    def __init__(
        self,
        query_dim: int,
        hidden_dim: int = HIDDEN_DIM,
        latent_dim: int = LATENT_DIM,
    ) -> None:
        super().__init__()
        self.query_dim = int(query_dim)
        self.hidden_dim = int(hidden_dim)
        self.latent_dim = int(latent_dim)
        self.body = nn.Sequential(
            nn.Linear(self.query_dim, self.hidden_dim),
            nn.SiLU(),
            nn.LayerNorm(self.hidden_dim),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.SiLU(),
        )
        self.proto = nn.Linear(self.hidden_dim, self.latent_dim)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        """Return the single normalized prototype; its mixture weight is exactly one."""
        return F.normalize(self.proto(self.body(value)), dim=1)


def row_correlation(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Return one Pearson correlation per row."""
    pred = prediction - prediction.mean(dim=1, keepdim=True)
    truth = target - target.mean(dim=1, keepdim=True)
    denominator = pred.norm(dim=1) * truth.norm(dim=1)
    return (pred * truth).sum(dim=1) / denominator.clamp_min(1.0e-8)


def rowwise_mean_correlation(
    prediction: np.ndarray | torch.Tensor,
    target: np.ndarray | torch.Tensor,
) -> float:
    """Return mean row-wise Pearson correlation."""
    pred = torch.as_tensor(prediction, dtype=torch.float32)
    truth = torch.as_tensor(target, dtype=torch.float32)
    return float(row_correlation(pred, truth).mean())


def _strings(archive: Any, *keys: str) -> np.ndarray:
    for key in keys:
        if key in archive.files:
            return np.asarray(archive[key]).astype(str)
    raise DirectMILExactError(f"missing string axis; tried {keys}")


def _read_family64(path: Path) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    with np.load(path, allow_pickle=False) as z:
        values = {
            "fit": np.asarray(z["family64_fit"], dtype=np.float32),
            "tune": np.asarray(z["family64_tune"], dtype=np.float32),
            "hold": np.asarray(z["family64_hold_proxy"], dtype=np.float32),
        }
        perts = {
            "fit": _strings(z, "perts_fit"),
            "tune": _strings(z, "perts_tune"),
            "hold": _strings(z, "perts_hold_proxy", "perts_hold"),
        }
    return values, perts


def _read_core_response(
    core83_path: Path,
    response40_path: Path,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    with np.load(core83_path, allow_pickle=False) as z:
        core = {
            "fit": np.asarray(z["core83_fit"], dtype=np.float32),
            "tune": np.asarray(z["core83_tune"], dtype=np.float32),
            "hold": np.asarray(z["core83_hold_proxy"], dtype=np.float32),
        }
        core_perts = {
            "fit": _strings(z, "perts_fit"),
            "tune": _strings(z, "perts_tune"),
            "hold": _strings(z, "perts_hold"),
        }
    with np.load(response40_path, allow_pickle=False) as z:
        response = {
            "fit": np.asarray(z["response40_fit"], dtype=np.float32),
            "tune": np.asarray(z["response40_tune"], dtype=np.float32),
            "hold": np.asarray(z["response40_hold_proxy"], dtype=np.float32),
        }
        response_perts = {
            "fit": _strings(z, "perts_fit"),
            "tune": _strings(z, "perts_tune"),
            "hold": _strings(z, "perts_hold"),
        }
    for split in ("fit", "tune", "hold"):
        if not np.array_equal(core_perts[split], response_perts[split]):
            raise DirectMILExactError(f"Core83 and Response40 axes differ: {split}")
    query = {
        split: np.concatenate([core[split], response[split]], axis=1).astype(np.float32)
        for split in ("fit", "tune", "hold")
    }
    return query, core_perts


def _read_coefficient_targets(
    path: Path,
) -> tuple[
    dict[str, np.ndarray],
    dict[str, np.ndarray],
    np.ndarray,
    dict[str, np.ndarray],
]:
    with np.load(path, allow_pickle=False) as z:
        coeff = {
            "fit": np.asarray(z["coefficient_targets_fit"], dtype=np.float32),
            "tune": np.asarray(z["coefficient_targets_tune"], dtype=np.float32),
        }
        matched = {
            "fit": np.asarray(z["matched_delta_fit"], dtype=np.float32),
            "tune": np.asarray(z["matched_delta_tune"], dtype=np.float32),
        }
        decoder = np.asarray(z["response_decoder"], dtype=np.float32)
        perts = {
            "fit": _strings(z, "perts_fit"),
            "tune": _strings(z, "perts_tune"),
            "hold": _strings(z, "perts_hold"),
        }
    if coeff["fit"].shape[1] != COEFF_DIM or coeff["tune"].shape[1] != COEFF_DIM:
        raise DirectMILExactError("live coefficient width differs from 210")
    return coeff, matched, decoder, perts


def _select_even_rows(rows: np.ndarray, limit: int) -> np.ndarray:
    arr = np.asarray(rows, dtype=np.int64).reshape(-1)
    if arr.shape[0] <= int(limit):
        return arr
    positions = np.linspace(0, arr.shape[0] - 1, int(limit), dtype=np.float64)
    return arr[np.unique(np.rint(positions).astype(np.int64))]


def _standardize_fit_tune_bags(
    fit: np.ndarray,
    tune: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    flat_fit = fit.reshape(-1, fit.shape[-1])
    mean = flat_fit.mean(axis=0, keepdims=True)
    std = np.maximum(flat_fit.std(axis=0, keepdims=True), 1.0e-6)
    return (
        ((fit - mean) / std).astype(np.float32),
        ((tune - mean) / std).astype(np.float32),
    )


def _build_live_cell_bags(
    response_coordinates_path: Path,
    control_state_path: Path,
    ordered_perts: dict[str, np.ndarray],
    decoder: np.ndarray,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Recreate historical matched-response-coeff + control-program cell bags."""
    with np.load(response_coordinates_path, allow_pickle=False) as z:
        required = {
            "coefficients",
            "decoder",
            "cell_ids",
            "perturbation_labels",
            "split_labels",
        }
        if not required.issubset(set(z.files)):
            raise DirectMILExactError("response-coordinate archive lacks teacher inputs")
        plain_decoder = np.asarray(z["decoder"], dtype=np.float32)
        if (
            "rotated_decoder" in z.files
            and "rotated_coefficients" in z.files
            and np.asarray(z["rotated_decoder"]).shape == decoder.shape
            and np.array_equal(
                np.asarray(z["rotated_decoder"], dtype=np.float32),
                decoder,
            )
        ):
            response_coeff = np.asarray(
                z["rotated_coefficients"], dtype=np.float32
            )
            response_decoder = np.asarray(
                z["rotated_decoder"], dtype=np.float32
            )
        elif (
            plain_decoder.shape == decoder.shape
            and np.array_equal(plain_decoder, decoder)
        ):
            response_coeff = np.asarray(z["coefficients"], dtype=np.float32)
            response_decoder = plain_decoder
        else:
            raise DirectMILExactError(
                "neither response-coordinate decoder surface matches coefficient targets"
            )
        response_cells = np.asarray(z["cell_ids"]).astype(str)
        response_labels = np.asarray(z["perturbation_labels"]).astype(str)
        response_splits = np.asarray(z["split_labels"]).astype(str)
    if response_coeff.shape[1] != COEFF_DIM:
        raise DirectMILExactError("response-coordinate width differs from 210")
    if not np.array_equal(response_decoder, decoder):
        raise DirectMILExactError("selected response-coordinate decoder differs from coefficient decoder")

    with np.load(control_state_path, allow_pickle=False) as z:
        required = {"coefficients", "cell_ids", "perturbation_labels", "split_labels"}
        if not required.issubset(set(z.files)):
            raise DirectMILExactError("control-state archive lacks teacher inputs")
        control_coeff = np.asarray(z["coefficients"], dtype=np.float32)
        control_cells = np.asarray(z["cell_ids"]).astype(str)
        control_labels = np.asarray(z["perturbation_labels"]).astype(str)
        control_splits = np.asarray(z["split_labels"]).astype(str)

    row_by_cell = {cell: row for row, cell in enumerate(control_cells.tolist())}
    try:
        control_rows = np.asarray(
            [row_by_cell[cell] for cell in response_cells.tolist()],
            dtype=np.int64,
        )
    except KeyError as exc:
        raise DirectMILExactError(f"control state lacks response cell {exc.args[0]}") from exc
    if not np.array_equal(control_labels[control_rows], response_labels):
        raise DirectMILExactError("response/control cell perturbation labels differ")
    if not np.array_equal(control_splits[control_rows], response_splits):
        raise DirectMILExactError("response/control cell split labels differ")

    cell_rows = np.concatenate(
        [response_coeff, control_coeff[control_rows]],
        axis=1,
    ).astype(np.float32)

    grouped: dict[tuple[str, str], list[int]] = {}
    for row, (split, perturbation) in enumerate(
        zip(response_splits.tolist(), response_labels.tolist(), strict=True)
    ):
        grouped.setdefault((str(split), str(perturbation)), []).append(row)

    bags: dict[str, np.ndarray] = {}
    masks: dict[str, np.ndarray] = {}
    for split in ("fit", "tune"):
        labels = ordered_perts[split].astype(str)
        bag = np.zeros(
            (labels.shape[0], CELLS_PER_PERT, cell_rows.shape[1]),
            dtype=np.float32,
        )
        mask = np.zeros((labels.shape[0], CELLS_PER_PERT), dtype=bool)
        for index, perturbation in enumerate(labels.tolist()):
            rows = np.asarray(
                grouped.get((split, perturbation), ()),
                dtype=np.int64,
            )
            if rows.size == 0:
                raise DirectMILExactError(
                    f"response coordinates lack {split} perturbation {perturbation}"
                )
            selected = _select_even_rows(rows, CELLS_PER_PERT)
            bag[index, : selected.shape[0]] = cell_rows[selected]
            mask[index, : selected.shape[0]] = True
        bags[split] = bag
        masks[split] = mask
    bags["fit"], bags["tune"] = _standardize_fit_tune_bags(
        bags["fit"], bags["tune"]
    )
    return bags, masks


def load_exact_replay_inputs(
    *,
    core83_path: Path,
    response40_path: Path,
    family64_path: Path,
    coefficient_targets_path: Path,
    response_coordinates_path: Path,
    control_state_path: Path,
) -> ExactReplayInputs:
    """Load current RICO artifacts under the historical active model contract."""
    family, family_perts = _read_family64(family64_path)
    teacher_query, query_perts = _read_core_response(core83_path, response40_path)
    coefficient, matched_truth, decoder, coefficient_perts = _read_coefficient_targets(
        coefficient_targets_path
    )
    for split in ("fit", "tune", "hold"):
        if not np.array_equal(family_perts[split], query_perts[split]):
            raise DirectMILExactError(f"Family64 and teacher-query axes differ: {split}")
        if not np.array_equal(family_perts[split], coefficient_perts[split]):
            raise DirectMILExactError(f"Family64 and coefficient axes differ: {split}")
    bags, masks = _build_live_cell_bags(
        response_coordinates_path,
        control_state_path,
        family_perts,
        decoder,
    )
    return ExactReplayInputs(
        teacher_query=teacher_query,
        student_query={split: family[split] for split in ("fit", "tune", "hold")},
        family=family,
        bags=bags,
        bag_mask=masks,
        coefficient=coefficient,
        matched_truth=matched_truth,
        decoder=decoder,
        perturbations=family_perts,
    )


def ridge_whiten_teacher_smooth(
    coefficient_fit: np.ndarray,
    teacher_fit: np.ndarray,
) -> np.ndarray:
    """Historical ridge-whiten memory transform plus four-neighbor teacher smoothing."""
    memory = np.asarray(coefficient_fit, dtype=np.float64)
    mean = memory.mean(axis=0, keepdims=True)
    std = np.maximum(memory.std(axis=0, keepdims=True), 1.0e-6)
    standardized = (memory - mean) / std
    covariance = (standardized.T @ standardized) / max(int(standardized.shape[0]) - 1, 1)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = np.maximum(eigenvalues[order], 0.0)
    eigenvectors = eigenvectors[:, order]
    shrink = np.sqrt(eigenvalues / (eigenvalues + MEMORY_RIDGE))
    transformed = (standardized @ eigenvectors * shrink) @ eigenvectors.T
    transformed = (transformed * std + mean).astype(np.float32)

    keys = np.asarray(teacher_fit, dtype=np.float32)
    keys = keys / np.maximum(np.linalg.norm(keys, axis=1, keepdims=True), 1.0e-8)
    similarity = keys @ keys.T
    np.fill_diagonal(similarity, -1.0e9)
    neighbors = np.argsort(-similarity, axis=1)[:, :MEMORY_NEIGHBOR_COUNT]
    selected = np.take_along_axis(similarity, neighbors, axis=1)
    weights = np.exp(selected - selected.max(axis=1, keepdims=True)).astype(np.float32)
    weights /= np.maximum(weights.sum(axis=1, keepdims=True), 1.0e-8)
    neighbor_mean = (weights[:, :, None] * transformed[neighbors]).sum(axis=1)
    return (
        (1.0 - MEMORY_NEIGHBOR_BLEND) * transformed
        + MEMORY_NEIGHBOR_BLEND * neighbor_mean
    ).astype(np.float32)


def _torch_generator(device: torch.device, seed: int) -> torch.Generator:
    generator = torch.Generator(device=device)
    generator.manual_seed(int(seed))
    return generator


def train_live_teacher(
    inputs: ExactReplayInputs,
    *,
    device: torch.device,
) -> TeacherTrainResult:
    """Train the historical additive MIL teacher on current cell-level geometry."""
    configure_reproducible_torch(SEED, device)
    teacher = MILTeacher(
        cell_dim=int(inputs.bags["fit"].shape[2]),
        query_dim=int(inputs.teacher_query["fit"].shape[1]),
    ).to(device)
    optimizer = torch.optim.AdamW(
        teacher.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
        fused=device.type == "cuda",
    )
    generator = _torch_generator(device, SEED)

    bag_fit = torch.as_tensor(inputs.bags["fit"], dtype=torch.float32, device=device)
    mask_fit = torch.as_tensor(inputs.bag_mask["fit"], dtype=torch.bool, device=device)
    query_fit = torch.as_tensor(inputs.teacher_query["fit"], dtype=torch.float32, device=device)
    coeff_fit = torch.as_tensor(inputs.coefficient["fit"], dtype=torch.float32, device=device)
    truth_fit = torch.as_tensor(inputs.matched_truth["fit"], dtype=torch.float32, device=device)
    decoder = torch.as_tensor(inputs.decoder, dtype=torch.float32, device=device)

    bag_tune = torch.as_tensor(inputs.bags["tune"], dtype=torch.float32, device=device)
    mask_tune = torch.as_tensor(inputs.bag_mask["tune"], dtype=torch.bool, device=device)
    query_tune = torch.as_tensor(inputs.teacher_query["tune"], dtype=torch.float32, device=device)
    coeff_tune = torch.as_tensor(inputs.coefficient["tune"], dtype=torch.float32, device=device)
    truth_tune = torch.as_tensor(inputs.matched_truth["tune"], dtype=torch.float32, device=device)

    best_score = -math.inf
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    history: list[dict[str, float]] = []
    n = int(query_fit.shape[0])

    for epoch in range(1, TEACHER_EPOCHS + 1):
        teacher.train()
        order = torch.randperm(n, generator=generator, device=device)
        epoch_loss = 0.0
        batches = 0
        for start in range(0, n, BATCH_SIZE):
            idx = order[start : start + BATCH_SIZE]
            _z, pred = teacher(bag_fit[idx], mask_fit[idx], query_fit[idx])
            loss_coeff = F.mse_loss(pred, coeff_fit[idx])
            loss_corr = 1.0 - row_correlation(pred, coeff_fit[idx]).mean()
            loss_gene = F.mse_loss(pred @ decoder.T, truth_fit[idx])
            loss = loss_coeff + CORR_WEIGHT * loss_corr + GENE_WEIGHT * loss_gene
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(teacher.parameters(), GRAD_CLIP)
            optimizer.step()
            epoch_loss += float(loss.detach().cpu())
            batches += 1

        if epoch != 1 and epoch % EVAL_EVERY != 0 and epoch != TEACHER_EPOCHS:
            continue
        teacher.eval()
        with torch.no_grad():
            _z_fit, pred_fit = teacher(bag_fit, mask_fit, query_fit)
            _z_tune, pred_tune = teacher(bag_tune, mask_tune, query_tune)
        fit_coeff_corr = float(row_correlation(pred_fit, coeff_fit).mean().cpu())
        tune_coeff_corr = float(row_correlation(pred_tune, coeff_tune).mean().cpu())
        fit_gene_corr = float(
            row_correlation(pred_fit @ decoder.T, truth_fit).mean().cpu()
        )
        tune_gene_corr = float(
            row_correlation(pred_tune @ decoder.T, truth_tune).mean().cpu()
        )
        history.append(
            {
                "epoch": float(epoch),
                "loss": epoch_loss / max(batches, 1),
                "fit_teacher_coeff_rowcorr": fit_coeff_corr,
                "tune_teacher_coeff_rowcorr": tune_coeff_corr,
                "fit_teacher_gene_PearsonDelta": fit_gene_corr,
                "tune_teacher_gene_PearsonDelta": tune_gene_corr,
            }
        )
        if tune_coeff_corr > best_score:
            best_score = tune_coeff_corr
            best_epoch = epoch
            best_state = {
                name: value.detach().cpu().clone()
                for name, value in teacher.state_dict().items()
            }

    if best_state is None:
        raise DirectMILExactError("teacher training emitted no checkpoint")
    optimizer_state = optimizer.state_dict()
    teacher.load_state_dict(best_state)
    teacher.eval()
    teacher_z: dict[str, np.ndarray] = {}
    with torch.no_grad():
        for split in ("fit", "tune"):
            bag = torch.as_tensor(inputs.bags[split], dtype=torch.float32, device=device)
            mask = torch.as_tensor(inputs.bag_mask[split], dtype=torch.bool, device=device)
            query = torch.as_tensor(inputs.teacher_query[split], dtype=torch.float32, device=device)
            z, _pred = teacher(bag, mask, query)
            teacher_z[split] = z.detach().cpu().numpy().astype(np.float32)
    return TeacherTrainResult(
        model=teacher,
        teacher_z=teacher_z,
        best_epoch=best_epoch,
        best_score=best_score,
        history=history,
        optimizer_state=optimizer_state,
    )


def _student_training_prediction(
    model: OneSlotPrototypeStudent,
    query: torch.Tensor,
    teacher_fit: torch.Tensor,
    memory: torch.Tensor,
    *,
    self_mask: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    prototype = model(query)
    logits = prototype @ teacher_fit.T / STUDENT_TRAIN_TEMP
    if self_mask:
        rows = torch.arange(logits.shape[0], device=logits.device)
        logits = logits.clone()
        logits[rows, rows] = -torch.inf
    prediction = torch.softmax(logits, dim=1) @ memory
    return prototype, prediction


def train_live_student(
    inputs: ExactReplayInputs,
    teacher_z: dict[str, np.ndarray],
    *,
    device: torch.device,
) -> StudentTrainResult:
    """Train the historical active one-slot objective on current Family64 rows."""
    memory_np = ridge_whiten_teacher_smooth(
        inputs.coefficient["fit"],
        teacher_z["fit"],
    )
    configure_reproducible_torch(SEED + MODEL_SEED_OFFSET, device)
    model = OneSlotPrototypeStudent(int(inputs.student_query["fit"].shape[1])).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
        fused=device.type == "cuda",
    )
    generator = _torch_generator(device, SEED + BATCH_SEED_OFFSET)

    query_fit = torch.as_tensor(inputs.student_query["fit"], dtype=torch.float32, device=device)
    query_tune = torch.as_tensor(inputs.student_query["tune"], dtype=torch.float32, device=device)
    teacher_fit = torch.as_tensor(teacher_z["fit"], dtype=torch.float32, device=device)
    coeff_fit = torch.as_tensor(inputs.coefficient["fit"], dtype=torch.float32, device=device)
    coeff_tune = torch.as_tensor(inputs.coefficient["tune"], dtype=torch.float32, device=device)
    memory = torch.as_tensor(memory_np, dtype=torch.float32, device=device)

    best_score = -math.inf
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    history: list[dict[str, float]] = []
    n = int(query_fit.shape[0])

    for epoch in range(1, STUDENT_EPOCHS + 1):
        model.train()
        order = torch.randperm(n, generator=generator, device=device)
        epoch_loss = 0.0
        batches = 0
        for start in range(0, n, BATCH_SIZE):
            idx = order[start : start + BATCH_SIZE]
            prototype = model(query_fit[idx])
            logits = prototype @ teacher_fit.T / STUDENT_TRAIN_TEMP
            logits = logits.clone()
            logits[torch.arange(idx.shape[0], device=device), idx] = -torch.inf
            prediction = torch.softmax(logits, dim=1) @ memory
            loss_pool = F.mse_loss(prototype, teacher_fit[idx])
            loss_coeff = F.mse_loss(prediction, coeff_fit[idx])
            loss_corr = 1.0 - row_correlation(prediction, coeff_fit[idx]).mean()
            loss = (
                STUDENT_POOL_WEIGHT * loss_pool
                + loss_coeff
                + CORR_WEIGHT * loss_corr
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            optimizer.step()
            epoch_loss += float(loss.detach().cpu())
            batches += 1

        if epoch != 1 and epoch % EVAL_EVERY != 0 and epoch != STUDENT_EPOCHS:
            continue
        model.eval()
        with torch.no_grad():
            _fit_z, fit_pred = _student_training_prediction(
                model, query_fit, teacher_fit, memory, self_mask=True
            )
            _tune_z, tune_pred = _student_training_prediction(
                model, query_tune, teacher_fit, memory, self_mask=False
            )
        fit_score = float(row_correlation(fit_pred, coeff_fit).mean().cpu())
        tune_score = float(row_correlation(tune_pred, coeff_tune).mean().cpu())
        history.append(
            {
                "epoch": float(epoch),
                "loss": epoch_loss / max(batches, 1),
                "fit_coeff_rowcorr": fit_score,
                "tune_coeff_rowcorr": tune_score,
            }
        )
        if tune_score > best_score:
            best_score = tune_score
            best_epoch = epoch
            best_state = {
                name: value.detach().cpu().clone()
                for name, value in model.state_dict().items()
            }

    if best_state is None:
        raise DirectMILExactError("student training emitted no checkpoint")
    optimizer_state = optimizer.state_dict()
    model.load_state_dict(best_state)
    model.eval()
    return StudentTrainResult(
        model=model,
        coefficient_memory=memory_np,
        best_epoch=best_epoch,
        best_score=best_score,
        history=history,
        optimizer_state=optimizer_state,
    )


def inference_logits(
    student_identity: torch.Tensor,
    teacher_fit: torch.Tensor,
    family_query: torch.Tensor,
    family_fit: torch.Tensor,
    *,
    self_mask: bool,
) -> torch.Tensor:
    """Exact selected final Step02 scorer: identity/0.10 + 12*Family64 cosine."""
    identity_logits = (
        F.normalize(student_identity, dim=1)
        @ F.normalize(teacher_fit, dim=1).T
    ) / INFERENCE_TEMP
    family_logits = INFERENCE_FAMILY_WEIGHT * (
        F.normalize(family_query, dim=1)
        @ F.normalize(family_fit, dim=1).T
    )
    logits = identity_logits + family_logits
    if self_mask:
        rows = torch.arange(logits.shape[0], device=logits.device)
        logits = logits.clone()
        logits[rows, rows] = -torch.inf
    return logits


def infer_live_exact(
    model: OneSlotPrototypeStudent,
    inputs: ExactReplayInputs,
    teacher_fit_np: np.ndarray,
    memory_np: np.ndarray,
    *,
    device: torch.device,
) -> tuple[dict[str, np.ndarray], dict[str, dict[str, float]]]:
    """Infer all splits with the exact final selected scorer."""
    teacher_fit = torch.as_tensor(teacher_fit_np, dtype=torch.float32, device=device)
    memory = torch.as_tensor(memory_np, dtype=torch.float32, device=device)
    family_fit = torch.as_tensor(inputs.family["fit"], dtype=torch.float32, device=device)
    predictions: dict[str, np.ndarray] = {}
    diagnostics: dict[str, dict[str, float]] = {}
    model.to(device)
    model.eval()
    with torch.no_grad():
        for split in ("fit", "tune", "hold"):
            query = torch.as_tensor(inputs.student_query[split], dtype=torch.float32, device=device)
            family_query = torch.as_tensor(inputs.family[split], dtype=torch.float32, device=device)
            identity = model(query)
            logits = inference_logits(
                identity,
                teacher_fit,
                family_query,
                family_fit,
                self_mask=split == "fit",
            )
            probability = torch.softmax(logits, dim=1)
            coefficient = probability @ memory
            predictions[f"identity_{split}"] = identity.cpu().numpy().astype(np.float32)
            predictions[f"coefficient_{split}"] = coefficient.cpu().numpy().astype(np.float32)
            entropy = -(probability * torch.log(probability.clamp_min(1.0e-30))).sum(dim=1)
            sorted_probability = torch.sort(probability, dim=1, descending=True).values
            diagnostics[split] = {
                "entropy_mean": float(entropy.mean().cpu()),
                "effective_donor_count_mean": float(torch.exp(entropy).mean().cpu()),
                "top1_mass_mean": float(sorted_probability[:, :1].sum(dim=1).mean().cpu()),
                "top4_mass_mean": float(sorted_probability[:, :4].sum(dim=1).mean().cpu()),
                "top16_mass_mean": float(sorted_probability[:, :16].sum(dim=1).mean().cpu()),
                "top64_mass_mean": float(sorted_probability[:, :64].sum(dim=1).mean().cpu()),
            }
    return predictions, diagnostics


def checkpoint_payload(
    teacher: TeacherTrainResult,
    student: StudentTrainResult,
) -> dict[str, Any]:
    """Persist the selected teacher/student states and live retrieval geometry."""
    return {
        "schema_version": 1,
        "seed": SEED,
        "teacher_best_epoch": int(teacher.best_epoch),
        "teacher_best_tune_coeff_rowcorr": float(teacher.best_score),
        "student_best_epoch": int(student.best_epoch),
        "student_best_tune_coeff_rowcorr": float(student.best_score),
        "student_input_dim": int(student.model.query_dim),
        "teacher_state_dict": {
            name: value.detach().cpu()
            for name, value in teacher.model.state_dict().items()
        },
        "student_state_dict": {
            name: value.detach().cpu()
            for name, value in student.model.state_dict().items()
        },
        "teacher_z_fit": torch.as_tensor(teacher.teacher_z["fit"], dtype=torch.float32),
        "teacher_z_tune": torch.as_tensor(teacher.teacher_z["tune"], dtype=torch.float32),
        "coefficient_memory": torch.as_tensor(
            student.coefficient_memory, dtype=torch.float32
        ),
    }


def load_student_checkpoint(
    path: Path,
    device: torch.device,
) -> tuple[dict[str, Any], OneSlotPrototypeStudent]:
    """Load the exact live replay checkpoint."""
    payload = torch.load(path, map_location=device, weights_only=True)
    if not isinstance(payload, dict):
        raise DirectMILExactError("exact replay checkpoint must be a mapping")
    model = OneSlotPrototypeStudent(int(payload["student_input_dim"])).to(device)
    model.load_state_dict(payload["student_state_dict"])
    model.eval()
    return payload, model
