"""Strict, deployment-faithful one-student Direct MIL preparation.

All response-derived geometry is fit on FIT rows only. TUNE is reserved for
checkpoint/config selection and HOLD response truth is never read here.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from rico.domain.direct_mil import (
    DONOR_SUPPORT,
    LATENT_DIM,
    DirectMILArrays,
    DirectMILInputError,
    fit_standardize,
    ridge_whiten_teacher_smooth,
)
from rico.domain.direct_mil_teacher_strict import train_strict_privileged_teacher


FAMILY_DIM = 64
INTERACTION_DIM = 112
FAMILY_INTERACTION_DIM = 256
REGULATORY_DIM = 512
FAMILY_RIDGE_SCALE = 10_000.0
FAMILY_SOURCE_NAMES = (
    "corum",
    "ppi_spectral",
    "grn_ppr_src",
    "grn_ppr_snk",
    "grn_ripple",
    "regulatory_no_corum",
    "interaction",
)
FAMILY_PENALTIES = {
    "corum": 1.0,
    "ppi_spectral": 0.25,
    "grn_ppr_src": 1.0,
    "grn_ppr_snk": 1.0,
    "grn_ripple": 1.0,
    "regulatory_no_corum": 1.0,
    "interaction": 1.0,
}
STUDENT_DIM = FAMILY_DIM + INTERACTION_DIM
SHIFT_RIDGE_PENALTIES = (0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0, 100000.0)


@dataclass(frozen=True, slots=True)
class StrictPrepareResult:
    arrays: DirectMILArrays
    response_mean: np.ndarray
    response_basis: np.ndarray
    predicted_ctrl_tune: np.ndarray
    predicted_ctrl_hold: np.ndarray
    selected_shift_penalty: float
    selected_shift_tune_rowcorr: float
    descriptor_metadata: dict[str, Any]


def _strings(archive: Any, *keys: str) -> np.ndarray:
    for key in keys:
        if key in archive.files:
            return np.asarray(archive[key]).astype(str)
    raise DirectMILInputError(f"none of the perturbation keys exist: {keys}")


def _stable_pca(
    fit: np.ndarray,
    values: dict[str, np.ndarray],
    dimensions: int,
) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]:
    """Fit one deterministic centered PCA basis on FIT and project all splits."""
    fit64 = np.asarray(fit, dtype=np.float64)
    if fit64.ndim != 2 or dimensions <= 0 or dimensions > min(fit64.shape):
        raise DirectMILInputError(
            f"invalid PCA request: shape={fit64.shape}, dimensions={dimensions}"
        )
    mean = fit64.mean(axis=0, keepdims=True)
    centered = fit64 - mean

    # Use the smaller Gram matrix for the 5K-gene response surface.
    if centered.shape[0] <= centered.shape[1]:
        gram = centered @ centered.T
        eigvals, eigvecs = np.linalg.eigh(gram)
        order = np.argsort(eigvals)[::-1][:dimensions]
        singular = np.sqrt(np.maximum(eigvals[order], 1.0e-12))
        basis = centered.T @ eigvecs[:, order]
        basis /= singular[None, :]
    else:
        covariance = centered.T @ centered
        eigvals, eigvecs = np.linalg.eigh(covariance)
        order = np.argsort(eigvals)[::-1][:dimensions]
        basis = eigvecs[:, order]

    # Stabilize signs so the byte-level result does not depend on LAPACK sign choice.
    pivots = np.argmax(np.abs(basis), axis=0)
    signs = np.sign(basis[pivots, np.arange(dimensions)])
    signs = np.where(signs == 0.0, 1.0, signs)
    basis = basis * signs[None, :]

    projected = {
        split: np.asarray(
            (np.asarray(matrix, dtype=np.float64) - mean) @ basis,
            dtype=np.float32,
        )
        for split, matrix in values.items()
    }
    return projected, mean.astype(np.float32), basis.astype(np.float32)


def _ridge_predict(
    train_x: np.ndarray,
    train_y: np.ndarray,
    predict_x: np.ndarray,
    penalty: float,
) -> np.ndarray:
    x = np.asarray(train_x, dtype=np.float64)
    y = np.asarray(train_y, dtype=np.float64)
    p = np.asarray(predict_x, dtype=np.float64)
    xa = np.concatenate((x, np.ones((x.shape[0], 1), dtype=np.float64)), axis=1)
    pa = np.concatenate((p, np.ones((p.shape[0], 1), dtype=np.float64)), axis=1)
    reg = np.eye(xa.shape[1], dtype=np.float64) * float(penalty)
    reg[-1, -1] = 0.0
    beta = np.linalg.solve(xa.T @ xa + reg, xa.T @ y)
    return np.asarray(pa @ beta, dtype=np.float32)


def _rowcorr_mean(left: np.ndarray, right: np.ndarray) -> float:
    a = np.asarray(left, dtype=np.float64)
    b = np.asarray(right, dtype=np.float64)
    ac = a - a.mean(axis=1, keepdims=True)
    bc = b - b.mean(axis=1, keepdims=True)
    denom = np.maximum(
        np.linalg.norm(ac, axis=1) * np.linalg.norm(bc, axis=1),
        1.0e-12,
    )
    return float(np.mean(np.sum(ac * bc, axis=1) / denom))


def _load_graph(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with np.load(path, allow_pickle=False) as z:
        matrix = np.asarray(z["E"], dtype=np.float32)
        ids = np.asarray(z["hgnc_ids"]).astype(str)
    if matrix.ndim != 2 or matrix.shape[0] != ids.shape[0]:
        raise DirectMILInputError(f"invalid graph prior: {path}")
    return matrix, ids


def _split_graph_rows(
    matrix: np.ndarray,
    graph_ids: np.ndarray,
    split_ids: dict[str, np.ndarray],
) -> dict[str, np.ndarray]:
    row_by_id = {str(value): index for index, value in enumerate(graph_ids.tolist())}
    output: dict[str, np.ndarray] = {}
    for split, ids in split_ids.items():
        try:
            rows = np.asarray([row_by_id[str(value)] for value in ids.tolist()], dtype=np.int64)
        except KeyError as exc:
            raise DirectMILInputError(
                f"graph prior lacks split HGNC id: {exc.args[0]}"
            ) from exc
        output[split] = np.asarray(matrix[rows], dtype=np.float32)
    return output



def _l2_rows(matrix: np.ndarray) -> np.ndarray:
    x = np.asarray(matrix, dtype=np.float32)
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    return np.asarray(x / np.maximum(norm, 1.0e-12), dtype=np.float32)


def _fit_standardized_pca(
    rows: dict[str, np.ndarray],
    dimensions: int,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Historical Family64 PCA: FIT z-score + seeded torch.pca_lowrank(niter=2)."""
    fit = np.asarray(rows["fit"], dtype=np.float32)
    mean = fit.mean(axis=0, keepdims=True)
    scale = fit.std(axis=0, keepdims=True)
    scale = np.where(scale > 1.0e-6, scale, 1.0).astype(np.float32)
    standardized = {
        split: np.nan_to_num(
            (np.asarray(value, dtype=np.float32) - mean) / scale
        ).astype(np.float32)
        for split, value in rows.items()
    }

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(0)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    x_fit = torch.as_tensor(standardized["fit"], dtype=torch.float32, device=device)
    q = min(int(dimensions), int(x_fit.shape[0]) - 1, int(x_fit.shape[1]))
    torch.manual_seed(0)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(0)
    _u, _s, basis = torch.pca_lowrank(
        x_fit,
        q=q,
        center=False,
        niter=2,
    )
    basis = basis[:, :q].clone()
    for col in range(q):
        pivot = int(torch.argmax(torch.abs(basis[:, col])).item())
        if float(basis[pivot, col].item()) < 0.0:
            basis[:, col] = -basis[:, col]

    projected = {
        split: (
            torch.as_tensor(value, dtype=torch.float32, device=device) @ basis
        ).detach().cpu().numpy().astype(np.float32)
        for split, value in standardized.items()
    }
    return projected, basis.detach().cpu().numpy().astype(np.float32)


def _historical_family64(
    *,
    coefficient_fit: np.ndarray,
    sources: dict[str, dict[str, np.ndarray]],
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Reproduce the v1938 seven-block grouped-ridge Family64 contract with FIT-only fitting."""
    parts: dict[str, list[np.ndarray]] = {
        split: [] for split in ("fit", "tune", "hold")
    }
    ranges: list[tuple[str, int, int]] = []
    cursor = 0
    for name in FAMILY_SOURCE_NAMES:
        width = int(sources[name]["fit"].shape[1])
        ranges.append((name, cursor, cursor + width))
        cursor += width
        for split in parts:
            parts[split].append(np.asarray(sources[name][split], dtype=np.float32))
    features = {
        split: np.concatenate(parts[split], axis=1).astype(np.float32)
        for split in parts
    }
    fit = np.asarray(features["fit"], dtype=np.float64)
    mean = fit.mean(axis=0, keepdims=True)
    scale = fit.std(axis=0, keepdims=True)
    scale = np.where(scale > 1.0e-6, scale, 1.0)
    z = {
        split: np.nan_to_num((np.asarray(value, dtype=np.float64) - mean) / scale)
        for split, value in features.items()
    }
    xa = np.concatenate(
        (z["fit"], np.ones((z["fit"].shape[0], 1), dtype=np.float64)), axis=1
    )
    diag = np.ones((xa.shape[1],), dtype=np.float64)
    for name, start, end in ranges:
        diag[start:end] = FAMILY_PENALTIES[name]
    diag[-1] = 0.0
    beta = np.linalg.solve(
        xa.T @ xa + np.diag(diag * FAMILY_RIDGE_SCALE),
        xa.T @ np.asarray(coefficient_fit, dtype=np.float64),
    )
    predicted: dict[str, np.ndarray] = {}
    for split, value in z.items():
        x = np.concatenate(
            (value, np.ones((value.shape[0], 1), dtype=np.float64)), axis=1
        )
        predicted[split] = np.asarray(x @ beta, dtype=np.float32)

    pred_fit = np.asarray(predicted["fit"], dtype=np.float64)
    pred_mean = pred_fit.mean(axis=0, keepdims=True)
    pred_scale = pred_fit.std(axis=0, keepdims=True)
    pred_scale = np.where(pred_scale > 1.0e-6, pred_scale, 1.0)
    pred_z = {
        split: np.nan_to_num((np.asarray(value, dtype=np.float64) - pred_mean) / pred_scale)
        for split, value in predicted.items()
    }
    fit_center = pred_z["fit"] - pred_z["fit"].mean(axis=0, keepdims=True)
    _u, _s, vt = np.linalg.svd(fit_center, full_matrices=False)
    basis = vt[:FAMILY_DIM].T
    family = {
        split: np.asarray(
            (value - pred_z["fit"].mean(axis=0, keepdims=True)) @ basis,
            dtype=np.float32,
        )
        for split, value in pred_z.items()
    }
    return family, {
        "source_names": list(FAMILY_SOURCE_NAMES),
        "penalties": FAMILY_PENALTIES,
        "ridge_scale": FAMILY_RIDGE_SCALE,
        "source_widths": {
            name: int(sources[name]["fit"].shape[1]) for name in FAMILY_SOURCE_NAMES
        },
        "basis_shape": list(basis.shape),
    }


def prepare_strict_direct_mil_arrays(
    *,
    family_axes_path: Path,
    gene_family_path: Path,
    protein_domains_path: Path,
    subcellular_path: Path,
    corum_path: Path,
    pathway_hallmark_path: Path,
    ppi_spectral_path: Path,
    ppi_union_path: Path,
    ppr_src_path: Path,
    ppr_snk_path: Path,
    ripple_path: Path,
    response_bundle_path: Path,
    ctrl19_path: Path,
    teacher_matched_summary_path: Path,
    teacher_matched_cells_path: Path,
    teacher_control_state_path: Path,
) -> StrictPrepareResult:
    """Build the 176-D strict student query and all FIT-only response geometry."""

    # The pinned Family64 artifact is used only for immutable split/HGNC axes.
    # Its response-informed feature values are intentionally never read.
    with np.load(family_axes_path, allow_pickle=False) as z:
        split_ids = {
            "fit": np.asarray(z["hgnc_ids_fit"]).astype(str),
            "tune": np.asarray(z["hgnc_ids_tune"]).astype(str),
            "hold": np.asarray(z["hgnc_ids_hold_proxy"]).astype(str),
        }
        family_perts = {
            "fit": _strings(z, "perts_fit"),
            "tune": _strings(z, "perts_tune"),
            "hold": _strings(z, "perts_hold_proxy", "perts_hold"),
        }

    prior_paths = {
        "gene_family": gene_family_path,
        "protein_domains": protein_domains_path,
        "subcellular": subcellular_path,
        "corum": corum_path,
        "pathway_hallmark": pathway_hallmark_path,
        "ppi_spectral": ppi_spectral_path,
        "ppi_union": ppi_union_path,
        "grn_ppr_src": ppr_src_path,
        "grn_ppr_snk": ppr_snk_path,
        "grn_ripple": ripple_path,
    }
    loaded: dict[str, np.ndarray] = {}
    graph_ids: np.ndarray | None = None
    for name, path in prior_paths.items():
        matrix, ids = _load_graph(path)
        if graph_ids is None:
            graph_ids = ids
        elif not np.array_equal(graph_ids, ids):
            raise DirectMILInputError(f"prior HGNC axes differ at {name}")
        loaded[name] = matrix
    assert graph_ids is not None

    split_rows = {
        name: _split_graph_rows(matrix, graph_ids, split_ids)
        for name, matrix in loaded.items()
    }
    regulatory_raw = {
        split: np.concatenate(
            tuple(
                _l2_rows(split_rows[name][split])
                for name in (
                    "gene_family",
                    "protein_domains",
                    "subcellular",
                    "pathway_hallmark",
                )
            ),
            axis=1,
        ).astype(np.float32)
        for split in ("fit", "tune", "hold")
    }
    regulatory, regulatory_basis = _fit_standardized_pca(
        regulatory_raw, REGULATORY_DIM
    )
    interaction_raw = {
        split: _l2_rows(split_rows["ppi_union"][split])
        for split in ("fit", "tune", "hold")
    }
    family_interaction, family_interaction_basis = _fit_standardized_pca(
        interaction_raw, FAMILY_INTERACTION_DIM
    )
    student_interaction, student_interaction_basis = _fit_standardized_pca(
        interaction_raw, INTERACTION_DIM
    )

    biological_sources = {
        "corum": split_rows["corum"],
        "ppi_spectral": split_rows["ppi_spectral"],
        "grn_ppr_src": {
            split: _l2_rows(split_rows["grn_ppr_src"][split])
            for split in ("fit", "tune", "hold")
        },
        "grn_ppr_snk": {
            split: _l2_rows(split_rows["grn_ppr_snk"][split])
            for split in ("fit", "tune", "hold")
        },
        # Historical builder preserved ripple raw rather than row-normalizing it.
        "grn_ripple": split_rows["grn_ripple"],
        "regulatory_no_corum": regulatory,
        "interaction": family_interaction,
    }

    # Rebuild the 210-D response geometry from FIT matched responses only.

    with np.load(response_bundle_path, allow_pickle=False) as z:
        matched_fit = np.asarray(z["matched_delta_fit"], dtype=np.float32)
        matched_tune = np.asarray(z["matched_delta_tune"], dtype=np.float32)
        gene_shift_fit = np.asarray(z["gene_shift_fit"], dtype=np.float32)
        gene_shift_tune = np.asarray(z["gene_shift_tune"], dtype=np.float32)
        response_perts = {
            "fit": _strings(z, "perts_fit"),
            "tune": _strings(z, "perts_tune"),
            "hold": _strings(z, "perts_hold"),
        }
        response_gene_ids = np.asarray(z["response_gene_ids"]).astype(str)
    response_values = {"fit": matched_fit, "tune": matched_tune}
    response_coeff, response_mean, response_basis = _stable_pca(
        matched_fit, response_values, 210
    )
    coefficient_fit = response_coeff["fit"]
    coefficient_tune = response_coeff["tune"]

    family, family_meta = _historical_family64(
        coefficient_fit=coefficient_fit,
        sources=biological_sources,
    )
    family_score = {
        split: fit_standardize(family["fit"], family[split])
        for split in ("fit", "tune", "hold")
    }
    interaction_score = {
        split: fit_standardize(student_interaction["fit"], student_interaction[split])
        for split in ("fit", "tune", "hold")
    }
    student_feature = {
        split: np.concatenate(
            (family_score[split], interaction_score[split]), axis=1
        ).astype(np.float32)
        for split in ("fit", "tune", "hold")
    }
    if student_feature["fit"].shape[1] != STUDENT_DIM:
        raise DirectMILInputError(
            f"strict Direct MIL student width is {student_feature['fit'].shape[1]}, "
            f"expected {STUDENT_DIM}"
        )

    for split in ("fit", "tune", "hold"):
        if not np.array_equal(family_perts[split], response_perts[split]):
            raise DirectMILInputError(
                f"family/response perturbation order differs: {split}"
            )
    if coefficient_fit.shape[0] != DONOR_SUPPORT:
        raise DirectMILInputError(
            f"strict scorer requires {DONOR_SUPPORT} FIT donors, got "
            f"{coefficient_fit.shape[0]}"
        )

    # Deployment-faithful control state: FIT observed, TUNE/HOLD predicted.
    with np.load(ctrl19_path, allow_pickle=False) as z:
        ctrl_fit = np.asarray(z["ctrl19_fit"], dtype=np.float32)
        decoder = np.asarray(z["cluster_decoder"], dtype=np.float32)
        pred_ctrl_tune = (
            np.asarray(z["cluster_probability_tune"], dtype=np.float32) @ decoder
        ).astype(np.float32)
        pred_ctrl_hold = (
            np.asarray(z["cluster_probability_hold"], dtype=np.float32) @ decoder
        ).astype(np.float32)
        ctrl_perts = {
            "fit": _strings(z, "perts_fit"),
            "tune": _strings(z, "perts_tune"),
            "hold": _strings(z, "perts_hold"),
        }
    for split in ("fit", "tune", "hold"):
        if not np.array_equal(ctrl_perts[split], response_perts[split]):
            raise DirectMILInputError(
                f"ctrl19/response perturbation order differs: {split}"
            )

    teacher = train_strict_privileged_teacher(
        matched_summary_path=teacher_matched_summary_path,
        matched_cells_path=teacher_matched_cells_path,
        control_state_path=teacher_control_state_path,
        coefficient_fit=coefficient_fit,
        coefficient_tune=coefficient_tune,
        matched_fit=matched_fit,
        matched_tune=matched_tune,
        ctrl_fit=ctrl_fit,
        ctrl_tune=pred_ctrl_tune,
        family_fit=family["fit"],
        family_tune=family["tune"],
        response_mean=response_mean,
        response_basis=response_basis,
        fit_perts=response_perts["fit"],
        tune_perts=response_perts["tune"],
        response_gene_ids=response_gene_ids,
        device=torch.device("cuda"),
    )
    teacher_fit = teacher.teacher_fit
    if teacher_fit.shape != (DONOR_SUPPORT, LATENT_DIM):
        raise DirectMILInputError(
            f"strict teacher FIT shape differs: {teacher_fit.shape}"
        )
    memory = ridge_whiten_teacher_smooth(coefficient_fit, teacher_fit)

    best_penalty = SHIFT_RIDGE_PENALTIES[0]
    best_score = -np.inf
    for penalty in SHIFT_RIDGE_PENALTIES:
        tune_shift = _ridge_predict(
            ctrl_fit, gene_shift_fit, pred_ctrl_tune, penalty
        )
        score = _rowcorr_mean(tune_shift, gene_shift_tune)
        if score > best_score:
            best_score = score
            best_penalty = penalty

    # Crucially, do not refit on TUNE after selection.
    hold_shift = _ridge_predict(
        ctrl_fit, gene_shift_fit, pred_ctrl_hold, best_penalty
    )

    arrays = DirectMILArrays(
        student_feature=student_feature,
        family_score=family_score,
        teacher_fit=teacher_fit,
        coefficient_fit=coefficient_fit,
        coefficient_tune=coefficient_tune,
        coefficient_memory=memory,
        decoder=response_basis,
        hold_gene_shift=hold_shift,
        perturbations=response_perts,
    )
    return StrictPrepareResult(
        arrays=arrays,
        response_mean=response_mean,
        response_basis=response_basis,
        predicted_ctrl_tune=pred_ctrl_tune,
        predicted_ctrl_hold=pred_ctrl_hold,
        selected_shift_penalty=float(best_penalty),
        selected_shift_tune_rowcorr=float(best_score),
        descriptor_metadata={
            "student_width": STUDENT_DIM,
            "family_width": FAMILY_DIM,
            "interaction_width": INTERACTION_DIM,
            "family_source": "historical seven-block grouped-ridge Family64; all fitting FIT-only",
            "interaction_source": "FIT-only PCA112(row-L2 ppi_union)",
            "family_builder": family_meta,
            "regulatory_basis_shape": list(regulatory_basis.shape),
            "family_interaction_basis_shape": list(family_interaction_basis.shape),
            "interaction_basis_shape": list(student_interaction_basis.shape),
            "response_geometry": "FIT-only centered PCA210(matched_delta_fit)",
            "teacher_geometry": "FIT-trained privileged treated-cell MIL teacher; TUNE checkpoint selection only",
            "teacher": teacher.metadata,
            "donor_memory": "FIT-only ridge_whiten_rho1 + 4-neighbor teacher smoothing 0.30",
        },
    )
