"""Strict, deployment-faithful one-student Direct MIL preparation.

All response-derived geometry is fit on FIT rows only. TUNE is reserved for
checkpoint/config selection and HOLD response truth is never read here.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from rico.domain.direct_mil import (
    DONOR_SUPPORT,
    LATENT_DIM,
    DirectMILArrays,
    DirectMILInputError,
    coefficient_teacher_embedding,
    fit_standardize,
    ridge_whiten_teacher_smooth,
)


FAMILY_DIM = 64
INTERACTION_DIM = 112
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


def prepare_strict_direct_mil_arrays(
    *,
    family_axes_path: Path,
    ppr_src_path: Path,
    ppr_snk_path: Path,
    ripple_path: Path,
    response_bundle_path: Path,
    ctrl19_path: Path,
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

    ppr_src, graph_ids = _load_graph(ppr_src_path)
    ppr_snk, graph_ids_snk = _load_graph(ppr_snk_path)
    ripple, graph_ids_ripple = _load_graph(ripple_path)
    if not np.array_equal(graph_ids, graph_ids_snk) or not np.array_equal(
        graph_ids, graph_ids_ripple
    ):
        raise DirectMILInputError("multiplex graph prior HGNC axes differ")

    src = _split_graph_rows(ppr_src, graph_ids, split_ids)
    snk = _split_graph_rows(ppr_snk, graph_ids, split_ids)
    rip = _split_graph_rows(ripple, graph_ids, split_ids)

    # Strict current-stack analogue of historical family64_raw_interaction:
    # a 64-D biological-family block from sink+ripple context plus a distinct
    # 112-D source-interaction block. Both projection bases are FIT-only.
    family_raw = {
        split: np.concatenate((snk[split], rip[split]), axis=1).astype(np.float32)
        for split in ("fit", "tune", "hold")
    }
    family, _, family_basis = _stable_pca(
        family_raw["fit"], family_raw, FAMILY_DIM
    )
    interaction, _, interaction_basis = _stable_pca(
        src["fit"], src, INTERACTION_DIM
    )
    family_score = {
        split: fit_standardize(family["fit"], family[split])
        for split in ("fit", "tune", "hold")
    }
    interaction_score = {
        split: fit_standardize(interaction["fit"], interaction[split])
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
    response_values = {"fit": matched_fit, "tune": matched_tune}
    response_coeff, response_mean, response_basis = _stable_pca(
        matched_fit, response_values, 210
    )
    coefficient_fit = response_coeff["fit"]
    coefficient_tune = response_coeff["tune"]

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

    teacher_fit = coefficient_teacher_embedding(
        coefficient_fit, dimensions=LATENT_DIM
    )
    memory = ridge_whiten_teacher_smooth(coefficient_fit, teacher_fit)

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
            "family_source": "FIT-only PCA64([multiplex_ppr_snk, multiplex_ripple])",
            "interaction_source": "FIT-only PCA112(multiplex_ppr_src)",
            "family_basis_shape": list(family_basis.shape),
            "interaction_basis_shape": list(interaction_basis.shape),
            "response_geometry": "FIT-only centered PCA210(matched_delta_fit)",
            "teacher_geometry": "FIT-only coefficient SVD128",
            "donor_memory": "FIT-only ridge_whiten_rho1 + 4-neighbor teacher smoothing 0.30",
        },
    )
