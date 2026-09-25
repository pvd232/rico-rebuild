"""Direct MIL student replay on the current RICO coefficient and Family64 stack."""

from __future__ import annotations

import copy
import hashlib
import io
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as functional
from torch import nn

from rico.domain.hopfield.model import configure_reproducible_torch
from rico.identifiers import load_gene_catalog
from rico.priors.family64 import (
    Family64Config,
    assemble_family64,
    load_prior_build,
)

SEED = 123_460
MODEL_SEED_OFFSET = 23
BATCH_SEED_OFFSET = 29
HIDDEN_DIM = 256
LATENT_DIM = 128
EPOCHS = 96
BATCH_SIZE = 128
EVAL_EVERY = 8
LEARNING_RATE = 1.0e-3
WEIGHT_DECAY = 1.0e-4
GRAD_CLIP = 5.0
DONOR_TEMPERATURE = 0.10
TRAINING_TEMPERATURE = 0.06
TRAINING_FAMILY_WEIGHT = 0.0
INFERENCE_FAMILY_WEIGHT = 12.0
DONOR_SUPPORT = 1_427
COEFFICIENT_CORR_WEIGHT = 0.0
IDENTITY_MSE_WEIGHT = 1.0
MEMORY_RIDGE = 1.0
MEMORY_NEIGHBOR_COUNT = 4
MEMORY_NEIGHBOR_BLEND = 0.30
FAMILY_DIM = 64
NATIVE_FAMILY_SOURCES = (
    "gene_family",
    "protein_domains",
    "subcellular",
    "corum",
    "pathway_hallmark",
    "ppi_spectral",
    "joung_tfatlas",
)
NATIVE_FAMILY_PENALTIES = {
    "gene_family": 1.0,
    "protein_domains": 1.0,
    "subcellular": 1.0,
    "corum": 1.0,
    "pathway_hallmark": 1.0,
    "ppi_spectral": 0.25,
    "joung_tfatlas": 1.0,
}
NATIVE_FAMILY_RIDGE_SCALE = 10_000.0

LEGACY_STEP02_HOLD_PEARSON_DELTA = 0.5924883417873266


class DirectMILInputError(ValueError):
    """Report a Direct MIL input or shape contract violation."""


class DirectMILStudent(nn.Module):
    """Replay the selected one-slot MIL student on the live Family64 representation."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = HIDDEN_DIM,
        latent_dim: int = LATENT_DIM,
    ) -> None:
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.body = nn.Sequential(
            nn.Linear(int(input_dim), int(hidden_dim)),
            nn.SiLU(),
            nn.LayerNorm(int(hidden_dim)),
            nn.Linear(int(hidden_dim), int(hidden_dim)),
            nn.SiLU(),
        )
        self.proto = nn.Linear(int(hidden_dim), self.latent_dim)
        self.weight = nn.Linear(int(hidden_dim), 1)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        """Return the normalized single-slot retrieval identity."""
        hidden = self.body(value)
        prototype = functional.normalize(self.proto(hidden), dim=1)
        router = torch.softmax(self.weight(hidden), dim=1)
        return functional.normalize(router * prototype, dim=1)


@dataclass(frozen=True, slots=True)
class DirectMILArrays:
    """Prepared arrays used by Direct MIL training and inference."""

    student_feature: dict[str, np.ndarray]
    family_score: dict[str, np.ndarray]
    teacher_fit: np.ndarray
    coefficient_fit: np.ndarray
    coefficient_tune: np.ndarray
    coefficient_memory: np.ndarray
    decoder: np.ndarray
    hold_gene_shift: np.ndarray
    perturbations: dict[str, np.ndarray]


@dataclass(frozen=True, slots=True)
class DirectMILTrainResult:
    """Selected model and training history."""

    model: DirectMILStudent
    history: list[dict[str, float]]
    best_epoch: int
    best_score: float
    optimizer_state: dict[str, Any]
    audit: dict[str, Any]


def _torch_state_dict_sha256(state: dict[str, Any]) -> str:
    """Return the historical stable Torch state-dictionary digest."""
    buffer = io.BytesIO()
    torch.save({str(key): value for key, value in sorted(state.items())}, buffer)
    return hashlib.sha256(buffer.getvalue()).hexdigest()


def _torch_rng_state_sha256(device: torch.device) -> str:
    """Hash CPU/CUDA RNG state without advancing it."""
    digest = hashlib.sha256()
    digest.update(torch.get_rng_state().detach().cpu().numpy().tobytes())
    if torch.cuda.is_available():
        for state in torch.cuda.get_rng_state_all():
            digest.update(state.detach().cpu().numpy().tobytes())
    digest.update(str(torch.device(device)).encode("utf-8"))
    return digest.hexdigest()


def fit_standardize(reference: np.ndarray, value: np.ndarray) -> np.ndarray:
    """Standardize columns using FIT means and population standard deviations."""
    ref = np.asarray(reference, dtype=np.float32)
    arr = np.asarray(value, dtype=np.float32)
    mean = ref.mean(axis=0, keepdims=True)
    std = ref.std(axis=0, keepdims=True)
    std = np.where(std > 1.0e-6, std, 1.0)
    return np.nan_to_num((arr - mean) / std).astype(np.float32)


def normalized_dot(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    """Return row-wise cosine similarities for two matrices."""
    return functional.normalize(left, dim=1) @ functional.normalize(right, dim=1).T


def direct_mil_logits(
    query_identity: torch.Tensor,
    donor_identity: torch.Tensor,
    query_family: torch.Tensor,
    donor_family: torch.Tensor,
    *,
    family_weight: float,
    temperature: float = DONOR_TEMPERATURE,
    self_donor_index: torch.Tensor | None = None,
) -> torch.Tensor:
    """Build donor logits with independently specified train/inference temperature."""
    logits = normalized_dot(query_identity, donor_identity) / float(temperature)
    logits = logits + float(family_weight) * normalized_dot(query_family, donor_family)
    if self_donor_index is not None:
        rows = torch.arange(logits.shape[0], device=logits.device)
        logits = logits.clone()
        logits[rows, self_donor_index] = -torch.inf
    return logits


def coefficient_readout(
    logits: torch.Tensor,
    coefficient_memory: torch.Tensor,
) -> torch.Tensor:
    """Apply full-support softmax retrieval to the transformed coefficient memory."""
    if logits.shape[1] != coefficient_memory.shape[0]:
        raise DirectMILInputError("donor logits and coefficient memory row counts differ")
    return torch.softmax(logits, dim=1) @ coefficient_memory


def row_correlation(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Return one Pearson correlation per coefficient row."""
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


def coefficient_teacher_embedding(
    coefficient_fit: np.ndarray,
    *,
    dimensions: int = LATENT_DIM,
) -> np.ndarray:
    """Derive a deterministic live teacher identity from current FIT coefficients."""
    values = np.asarray(coefficient_fit, dtype=np.float64)
    if values.ndim != 2:
        raise DirectMILInputError("coefficient teacher source must be a matrix")
    centered = values - values.mean(axis=0, keepdims=True)
    rank = min(centered.shape)
    if dimensions > rank:
        raise DirectMILInputError(
            f"teacher dimensions {dimensions} exceed coefficient rank bound {rank}"
        )
    left, singular, _ = np.linalg.svd(centered, full_matrices=False)
    embedding = left[:, :dimensions] * singular[:dimensions]
    pivots = np.argmax(np.abs(embedding), axis=0)
    signs = np.sign(embedding[pivots, np.arange(dimensions)])
    signs = np.where(signs == 0.0, 1.0, signs)
    embedding = embedding * signs[None, :]
    embedding = embedding.astype(np.float32)
    norms = np.maximum(np.linalg.norm(embedding, axis=1, keepdims=True), 1.0e-8)
    return (embedding / norms).astype(np.float32)


def ridge_whiten_teacher_smooth(
    coefficient_fit: np.ndarray,
    teacher_fit: np.ndarray,
) -> np.ndarray:
    """Reproduce the selected ridge-whiten plus teacher-neighbor memory transform."""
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


def _strings(archive: Any, *keys: str) -> np.ndarray:
    for key in keys:
        if key in archive.files:
            return np.asarray(archive[key]).astype(str)
    raise DirectMILInputError(f"none of the perturbation keys exist: {keys}")


def prepare_native_direct_mil_arrays(
    *,
    gene_catalog_path: Path,
    split_identity_path: Path,
    coefficient_targets_path: Path,
    hold_gene_shift_path: Path,
    prior_paths: dict[str, Path],
) -> DirectMILArrays:
    """Build the replay entirely from the current Family64 and coefficient geometry."""
    catalog = load_gene_catalog(gene_catalog_path)
    blocks = {
        name: load_prior_build(prior_paths[name], catalog=catalog)
        for name in NATIVE_FAMILY_SOURCES
    }
    family = assemble_family64(
        catalog,
        blocks,
        split_identity_path,
        coefficient_targets_path,
        Family64Config(
            target_mode="coefficient_then_svd",
            dimensions=FAMILY_DIM,
            source_names=NATIVE_FAMILY_SOURCES,
            penalties=NATIVE_FAMILY_PENALTIES,
            ridge_scale=NATIVE_FAMILY_RIDGE_SCALE,
            compute_device="cuda" if torch.cuda.is_available() else "cpu",
        ),
    )

    family_raw = {
        "fit": np.asarray(family.features["fit"], dtype=np.float32),
        "tune": np.asarray(family.features["tune"], dtype=np.float32),
        "hold": np.asarray(family.features["hold_proxy"], dtype=np.float32),
    }
    family_score = {
        split: fit_standardize(family_raw["fit"], family_raw[split])
        for split in ("fit", "tune", "hold")
    }
    student_feature = {
        split: np.asarray(family_score[split], dtype=np.float32).copy()
        for split in ("fit", "tune", "hold")
    }
    if student_feature["fit"].shape[1] != FAMILY_DIM:
        raise DirectMILInputError(
            f"live Direct MIL student width differs from Family64: "
            f"{student_feature['fit'].shape[1]}"
        )

    with np.load(coefficient_targets_path, allow_pickle=False) as archive:
        coefficient_fit = np.asarray(
            archive[
                "C_fit" if "C_fit" in archive.files else "coefficient_targets_fit"
            ],
            dtype=np.float32,
        )
        coefficient_tune = np.asarray(
            archive[
                "C_tune" if "C_tune" in archive.files else "coefficient_targets_tune"
            ],
            dtype=np.float32,
        )
        decoder = np.asarray(
            archive["W" if "W" in archive.files else "response_decoder"],
            dtype=np.float32,
        )
        coefficient_perts = {
            "fit": _strings(archive, "perts_fit"),
            "tune": _strings(archive, "perts_tune"),
            "hold": _strings(archive, "perts_hold", "perts_hold_proxy"),
        }

    teacher_fit = coefficient_teacher_embedding(
        coefficient_fit,
        dimensions=LATENT_DIM,
    )

    with np.load(hold_gene_shift_path, allow_pickle=False) as archive:
        hold_gene_shift = np.asarray(
            archive[
                "gene_shift_hold"
                if "gene_shift_hold" in archive.files
                else "shift_gene_hold_proxy"
            ],
            dtype=np.float32,
        )
        hold_shift_perts = _strings(archive, "perts_hold", "perts_hold_proxy")

    perturbations = {
        "fit": np.asarray(family.labels["fit"]).astype(str),
        "tune": np.asarray(family.labels["tune"]).astype(str),
        "hold": np.asarray(family.labels["hold_proxy"]).astype(str),
    }
    for split in ("fit", "tune", "hold"):
        if not np.array_equal(perturbations[split], coefficient_perts[split]):
            raise DirectMILInputError(
                f"live Family64 and coefficient perturbation order differs: {split}"
            )
    if not np.array_equal(perturbations["hold"], hold_shift_perts):
        raise DirectMILInputError("live Family64 and HOLD shift perturbation order differs")
    if teacher_fit.shape != (coefficient_fit.shape[0], LATENT_DIM):
        raise DirectMILInputError(
            f"live coefficient teacher shape differs: {teacher_fit.shape}"
        )
    if coefficient_fit.shape[0] != DONOR_SUPPORT:
        raise DirectMILInputError(
            f"selected scorer requires {DONOR_SUPPORT} FIT donors, got {coefficient_fit.shape[0]}"
        )

    return DirectMILArrays(
        student_feature=student_feature,
        family_score=family_score,
        teacher_fit=teacher_fit,
        coefficient_fit=coefficient_fit,
        coefficient_tune=coefficient_tune,
        coefficient_memory=ridge_whiten_teacher_smooth(
            coefficient_fit,
            teacher_fit,
        ),
        decoder=decoder,
        hold_gene_shift=hold_gene_shift,
        perturbations=perturbations,
    )


def prepare_direct_mil_arrays(
    *,
    proto_identity_path: Path,
    student_features_path: Path,
    family64_path: Path,
    coefficient_targets_path: Path,
    hold_gene_shift_path: Path,
) -> DirectMILArrays:
    """Load exact selected files and build the transformed FIT donor memory."""
    with np.load(proto_identity_path, allow_pickle=True) as archive:
        teacher_fit = np.asarray(archive["teacher_z_fit"], dtype=np.float32)

    with np.load(student_features_path, allow_pickle=True) as archive:
        student_feature = {
            "fit": np.asarray(archive["student_feature_fit"], dtype=np.float32),
            "tune": np.asarray(archive["student_feature_tune"], dtype=np.float32),
            "hold": np.asarray(archive["student_feature_hold"], dtype=np.float32),
        }
        student_perts = {
            "fit": _strings(archive, "perts_fit"),
            "tune": _strings(archive, "perts_tune"),
            "hold": _strings(archive, "perts_hold", "perts_hold_proxy"),
        }

    with np.load(family64_path, allow_pickle=True) as archive:
        family_raw = {
            "fit": np.asarray(archive["family64_fit"], dtype=np.float32),
            "tune": np.asarray(archive["family64_tune"], dtype=np.float32),
            "hold": np.asarray(
                archive[
                    "family64_hold_proxy"
                    if "family64_hold_proxy" in archive.files
                    else "family64_hold"
                ],
                dtype=np.float32,
            ),
        }
        family_perts = {
            "fit": _strings(archive, "perts_fit"),
            "tune": _strings(archive, "perts_tune"),
            "hold": _strings(archive, "perts_hold_proxy", "perts_hold"),
        }

    with np.load(coefficient_targets_path, allow_pickle=True) as archive:
        coefficient_fit = np.asarray(archive["C_fit"], dtype=np.float32)
        coefficient_tune = np.asarray(archive["C_tune"], dtype=np.float32)
        decoder = np.asarray(archive["W"], dtype=np.float32)
        coefficient_perts = {
            "fit": _strings(archive, "perts_fit"),
            "tune": _strings(archive, "perts_tune"),
        }

    with np.load(hold_gene_shift_path, allow_pickle=True) as archive:
        hold_gene_shift = np.asarray(archive["shift_gene_hold_proxy"], dtype=np.float32)
        hold_shift_perts = _strings(archive, "perts_hold", "perts_hold_proxy")

    for split in ("fit", "tune", "hold"):
        if not np.array_equal(student_perts[split], family_perts[split]):
            raise DirectMILInputError(
                f"student and Family64 perturbation order differs: {split}"
            )
    for split in ("fit", "tune"):
        if not np.array_equal(student_perts[split], coefficient_perts[split]):
            raise DirectMILInputError(
                f"student and coefficient perturbation order differs: {split}"
            )
    if not np.array_equal(student_perts["hold"], hold_shift_perts):
        raise DirectMILInputError("student and HOLD shift perturbation order differs")
    if teacher_fit.shape != (student_feature["fit"].shape[0], LATENT_DIM):
        raise DirectMILInputError(f"teacher identity shape differs: {teacher_fit.shape}")
    if coefficient_fit.shape[0] != DONOR_SUPPORT:
        raise DirectMILInputError(
            f"selected scorer requires {DONOR_SUPPORT} FIT donors, got {coefficient_fit.shape[0]}"
        )

    family_score = {
        split: fit_standardize(family_raw["fit"], family_raw[split])
        for split in ("fit", "tune", "hold")
    }
    memory = ridge_whiten_teacher_smooth(coefficient_fit, teacher_fit)
    return DirectMILArrays(
        student_feature=student_feature,
        family_score=family_score,
        teacher_fit=teacher_fit,
        coefficient_fit=coefficient_fit,
        coefficient_tune=coefficient_tune,
        coefficient_memory=memory,
        decoder=decoder,
        hold_gene_shift=hold_gene_shift,
        perturbations=student_perts,
    )


def save_prepared_arrays(path: Path, arrays: DirectMILArrays) -> None:
    """Persist model-visible arrays without response truth."""
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        student_feature_fit=arrays.student_feature["fit"],
        student_feature_tune=arrays.student_feature["tune"],
        student_feature_hold=arrays.student_feature["hold"],
        family_score_fit=arrays.family_score["fit"],
        family_score_tune=arrays.family_score["tune"],
        family_score_hold=arrays.family_score["hold"],
        teacher_z_fit=arrays.teacher_fit,
        coefficient_fit=arrays.coefficient_fit,
        coefficient_tune=arrays.coefficient_tune,
        coefficient_memory=arrays.coefficient_memory,
        decoder=arrays.decoder,
        hold_gene_shift=arrays.hold_gene_shift,
        perts_fit=arrays.perturbations["fit"],
        perts_tune=arrays.perturbations["tune"],
        perts_hold=arrays.perturbations["hold"],
    )


def load_prepared_arrays(path: Path) -> DirectMILArrays:
    """Load the model-visible Direct MIL bundle."""
    with np.load(path, allow_pickle=False) as archive:
        return DirectMILArrays(
            student_feature={
                split: np.asarray(archive[f"student_feature_{split}"], dtype=np.float32)
                for split in ("fit", "tune", "hold")
            },
            family_score={
                split: np.asarray(archive[f"family_score_{split}"], dtype=np.float32)
                for split in ("fit", "tune", "hold")
            },
            teacher_fit=np.asarray(archive["teacher_z_fit"], dtype=np.float32),
            coefficient_fit=np.asarray(archive["coefficient_fit"], dtype=np.float32),
            coefficient_tune=np.asarray(archive["coefficient_tune"], dtype=np.float32),
            coefficient_memory=np.asarray(archive["coefficient_memory"], dtype=np.float32),
            decoder=np.asarray(archive["decoder"], dtype=np.float32),
            hold_gene_shift=np.asarray(archive["hold_gene_shift"], dtype=np.float32),
            perturbations={
                split: np.asarray(archive[f"perts_{split}"]).astype(str)
                for split in ("fit", "tune", "hold")
            },
        )


def _predict(
    model: DirectMILStudent,
    arrays: DirectMILArrays,
    split: str,
    *,
    family_weight: float,
    temperature: float = DONOR_TEMPERATURE,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    student = torch.as_tensor(
        arrays.student_feature[split], dtype=torch.float32, device=device
    )
    family = torch.as_tensor(
        arrays.family_score[split], dtype=torch.float32, device=device
    )
    donor_family = torch.as_tensor(
        arrays.family_score["fit"], dtype=torch.float32, device=device
    )
    teacher = torch.as_tensor(arrays.teacher_fit, dtype=torch.float32, device=device)
    memory = torch.as_tensor(
        arrays.coefficient_memory, dtype=torch.float32, device=device
    )
    identity = model(student)
    self_index = (
        torch.arange(identity.shape[0], device=device, dtype=torch.long)
        if split == "fit"
        else None
    )
    logits = direct_mil_logits(
        identity,
        teacher,
        family,
        donor_family,
        family_weight=family_weight,
        temperature=temperature,
        self_donor_index=self_index,
    )
    return identity, coefficient_readout(logits, memory)


def train_direct_mil_student(
    arrays: DirectMILArrays,
    *,
    training_family_weight: float,
    device: torch.device,
    record_score: Any,
) -> DirectMILTrainResult:
    """Train with the historical student scorer and TUNE-select its checkpoint."""
    configure_reproducible_torch(SEED + MODEL_SEED_OFFSET, device)
    pre_constructor_rng_sha256 = _torch_rng_state_sha256(device)
    model = DirectMILStudent(arrays.student_feature["fit"].shape[1]).to(device)
    initial_state_sha256 = _torch_state_dict_sha256(model.state_dict())
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
        fused=device.type == "cuda",
    )
    generator = torch.Generator(device=device)
    generator.manual_seed(SEED + BATCH_SEED_OFFSET)

    student_fit = torch.as_tensor(
        arrays.student_feature["fit"], dtype=torch.float32, device=device
    )
    family_fit = torch.as_tensor(
        arrays.family_score["fit"], dtype=torch.float32, device=device
    )
    teacher = torch.as_tensor(arrays.teacher_fit, dtype=torch.float32, device=device)
    memory = torch.as_tensor(
        arrays.coefficient_memory, dtype=torch.float32, device=device
    )
    target = torch.as_tensor(
        arrays.coefficient_fit, dtype=torch.float32, device=device
    )

    best_score = -math.inf
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    best_optimizer_state: dict[str, Any] | None = None
    history: list[dict[str, float]] = []
    n = int(student_fit.shape[0])

    for epoch in range(1, EPOCHS + 1):
        model.train()
        order = torch.randperm(n, generator=generator, device=device)
        epoch_loss = 0.0
        batch_count = 0
        for start in range(0, n, BATCH_SIZE):
            idx = order[start : start + BATCH_SIZE]
            identity = model(student_fit[idx])
            logits = direct_mil_logits(
                identity,
                teacher,
                family_fit[idx],
                family_fit,
                family_weight=training_family_weight,
                temperature=TRAINING_TEMPERATURE,
                self_donor_index=idx,
            )
            prediction = coefficient_readout(logits, memory)
            coefficient_mse = functional.mse_loss(prediction, target[idx])
            coefficient_corr = 1.0 - row_correlation(prediction, target[idx]).mean()
            identity_mse = functional.mse_loss(identity, teacher[idx])
            loss = (
                coefficient_mse
                + COEFFICIENT_CORR_WEIGHT * coefficient_corr
                + IDENTITY_MSE_WEIGHT * identity_mse
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            optimizer.step()
            epoch_loss += float(loss.detach().cpu())
            batch_count += 1

        if epoch != 1 and epoch % EVAL_EVERY != 0 and epoch != EPOCHS:
            continue
        model.eval()
        with torch.no_grad():
            _, fit_prediction = _predict(
                model,
                arrays,
                "fit",
                family_weight=training_family_weight,
                temperature=TRAINING_TEMPERATURE,
                device=device,
            )
            _, tune_prediction = _predict(
                model,
                arrays,
                "tune",
                family_weight=training_family_weight,
                temperature=TRAINING_TEMPERATURE,
                device=device,
            )
        fit_score = rowwise_mean_correlation(
            fit_prediction.detach().cpu(), arrays.coefficient_fit
        )
        tune_score = rowwise_mean_correlation(
            tune_prediction.detach().cpu(), arrays.coefficient_tune
        )
        measurement = record_score(tune_score, epoch=epoch, step=epoch)
        observed = float(measurement.value)
        history.append(
            {
                "epoch": float(epoch),
                "loss": epoch_loss / max(batch_count, 1),
                "fit_coeff_rowcorr": fit_score,
                "tune_coeff_rowcorr": observed,
            }
        )
        if observed > best_score:
            best_score = observed
            best_epoch = epoch
            best_state = {
                name: value.detach().cpu().clone()
                for name, value in model.state_dict().items()
            }
            best_optimizer_state = copy.deepcopy(optimizer.state_dict())

    if best_state is None or best_optimizer_state is None:
        raise DirectMILInputError("training emitted no selected checkpoint")
    optimizer_state = best_optimizer_state
    selected_state_sha256 = _torch_state_dict_sha256(best_state)
    selected_optimizer_state_sha256 = _torch_state_dict_sha256(best_optimizer_state)
    model.load_state_dict(best_state)
    model.eval()
    return DirectMILTrainResult(
        model=model,
        history=history,
        best_epoch=best_epoch,
        best_score=best_score,
        optimizer_state=optimizer_state,
        audit={
            "pre_constructor_rng_sha256": pre_constructor_rng_sha256,
            "initial_state_sha256": initial_state_sha256,
            "selected_state_sha256": selected_state_sha256,
            "selected_optimizer_state_sha256": selected_optimizer_state_sha256,
            "training_temperature": TRAINING_TEMPERATURE,
            "training_family_weight": float(training_family_weight),
            "coefficient_corr_weight": COEFFICIENT_CORR_WEIGHT,
        },
    )


def infer_direct_mil(
    model: DirectMILStudent,
    arrays: DirectMILArrays,
    *,
    device: torch.device,
) -> dict[str, np.ndarray]:
    """Predict all splits with the live Direct MIL retrieval scorer."""
    model.to(device)
    model.eval()
    output: dict[str, np.ndarray] = {}
    with torch.no_grad():
        for split in ("fit", "tune", "hold"):
            identity, coefficient = _predict(
                model,
                arrays,
                split,
                family_weight=INFERENCE_FAMILY_WEIGHT,
                device=device,
            )
            output[f"identity_{split}"] = (
                identity.detach().cpu().numpy().astype(np.float32)
            )
            output[f"coefficient_{split}"] = (
                coefficient.detach().cpu().numpy().astype(np.float32)
            )
    return output


def checkpoint_payload(
    model: DirectMILStudent,
    *,
    training_family_weight: float,
    best_epoch: int,
) -> dict[str, Any]:
    """Build the selected Direct MIL checkpoint."""
    return {
        "schema_version": 1,
        "input_dim": int(model.body[0].in_features),
        "hidden_dim": HIDDEN_DIM,
        "latent_dim": int(model.latent_dim),
        "seed": SEED,
        "best_epoch": int(best_epoch),
        "training_family_weight": float(training_family_weight),
        "inference_family_weight": INFERENCE_FAMILY_WEIGHT,
        "state_dict": {
            name: value.detach().cpu() for name, value in model.state_dict().items()
        },
    }


def load_checkpoint(
    path: Path, device: torch.device
) -> tuple[dict[str, Any], DirectMILStudent]:
    """Load one Direct MIL checkpoint."""
    payload = torch.load(path, map_location=device, weights_only=True)
    if not isinstance(payload, dict):
        raise DirectMILInputError("Direct MIL checkpoint must be a mapping")
    model = DirectMILStudent(
        int(payload["input_dim"]),
        int(payload["hidden_dim"]),
        int(payload["latent_dim"]),
    ).to(device)
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return payload, model
