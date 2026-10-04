"""Clean asymmetric MIL ablation on the current RICO response geometry.

This experiment is intentionally MIL-native.  It does not reuse the Hopfield
encoder, Hopfield objective, retrieval target, or adaptive retrieval policy.

Contract:
- perturbation identity is the only deployable query input;
- FIT memory keys may additionally consume observed FIT response;
- observed TUNE/HOLD response is never used;
- the response coordinate system is an uncentered FIT-only direct SVD;
- no response-basis rotation, response40, or core83 features are used;
- all model fitting uses FIT; TUNE selects checkpoints and retrieval settings;
- HOLD is opened only after the full TUNE ranking is frozen.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from rico.eval.metrics import pearson_delta


DEFAULT_EXPERIMENT_ROOT = Path("/home/machina/rico-controlstate-stopping-experiment")
DEFAULT_STACK_ROOT = DEFAULT_EXPERIMENT_ROOT / "family64_compact_retune" / "r1e5_p0125"
DEFAULT_SCORING = DEFAULT_EXPERIMENT_ROOT / "strict_fit_only_1500" / "global_control_scoring_truth.npz"
DEFAULT_TEACHER_ROOT = Path(
    "/home/machina/rico/experiments/k562_response_reconstruction_from_control_bank/"
    "runs/canonical/01M2VMC3EJJR13BQ5588WJY86C/artifacts"
)
DEFAULT_OUTPUT = DEFAULT_EXPERIMENT_ROOT / "clean_asymmetric_mil_ablation"

SEED = 123_460
DIRECT_SVD_DIM = 64
HIDDEN_DIM = 256
BATCH_SIZE = 128
COEFF_ENCODER_RIDGE = 1.0e-3
GRAD_CLIP = 5.0
LR = 1.0e-3
WEIGHT_DECAY = 1.0e-4
EPOCHS = 60
EVAL_EVERY = 10
MAX_CELLS = 192

INFERENCE_TEMPERATURES = (0.04, 0.06, 0.08, 0.10, 0.14, 0.20)
INFERENCE_SUPPORTS = (0, 256, 512, 1024)  # 0 means full support.


@dataclass(frozen=True)
class Arm:
    name: str
    use_response_key: bool = True
    shared_trunk: bool = True
    pool: Literal["attention", "mean"] = "attention"
    latent_dim: int = 128
    cell_limit: int = 192
    train_temperature: float = 0.10
    distill_weight: float = 1.0
    retrieval_corr_weight: float = 0.20
    teacher_weight: float = 1.0
    teacher_corr_weight: float = 0.20
    memory_mode: Literal["raw", "ridge_whiten"] = "raw"


ARMS: tuple[Arm, ...] = (
    Arm(name="identity_only", use_response_key=False),
    Arm(name="privileged_base"),
    Arm(name="mean_pool", pool="mean"),
    Arm(name="separate_trunks", shared_trunk=False),
    Arm(name="distill_0", distill_weight=0.0),
    Arm(name="distill_025", distill_weight=0.25),
    Arm(name="distill_2", distill_weight=2.0),
    Arm(name="retr_corr_0", retrieval_corr_weight=0.0),
    Arm(name="retr_corr_05", retrieval_corr_weight=0.50),
    Arm(name="train_tau_005", train_temperature=0.05),
    Arm(name="train_tau_020", train_temperature=0.20),
    Arm(name="latent_64", latent_dim=64),
    Arm(name="latent_256", latent_dim=256),
    Arm(name="teacher_025", teacher_weight=0.25),
    Arm(name="teacher_2", teacher_weight=2.0),
    Arm(name="cells_64", cell_limit=64),
    Arm(name="ridge_whiten_memory", memory_mode="ridge_whiten"),
)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _seed(seed: int) -> None:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def _rowcorr_torch(pred: torch.Tensor, truth: torch.Tensor) -> torch.Tensor:
    p = pred - pred.mean(dim=1, keepdim=True)
    y = truth - truth.mean(dim=1, keepdim=True)
    return (p * y).sum(dim=1) / (
        p.norm(dim=1) * y.norm(dim=1)
    ).clamp_min(1.0e-8)


def _rowcorr_np(pred: np.ndarray, truth: np.ndarray) -> float:
    p = np.asarray(pred, dtype=np.float64)
    y = np.asarray(truth, dtype=np.float64)
    pc = p - p.mean(axis=1, keepdims=True)
    yc = y - y.mean(axis=1, keepdims=True)
    denom = np.maximum(np.linalg.norm(pc, axis=1) * np.linalg.norm(yc, axis=1), 1.0e-12)
    return float(np.mean(np.sum(pc * yc, axis=1) / denom))


def _fit_standardize(
    fit: np.ndarray,
    *others: np.ndarray,
) -> tuple[np.ndarray, ...]:
    f = np.asarray(fit, dtype=np.float32)
    mean = f.mean(axis=0, keepdims=True)
    std = np.maximum(f.std(axis=0, keepdims=True), 1.0e-6)
    return tuple(
        np.nan_to_num((np.asarray(x, dtype=np.float32) - mean) / std).astype(np.float32)
        for x in (fit, *others)
    )


def _ridge_predict(
    train_x: np.ndarray,
    train_y: np.ndarray,
    pred_x: np.ndarray,
    penalty: float,
) -> np.ndarray:
    x = np.asarray(train_x, dtype=np.float64)
    y = np.asarray(train_y, dtype=np.float64)
    p = np.asarray(pred_x, dtype=np.float64)
    xa = np.concatenate((x, np.ones((x.shape[0], 1), dtype=np.float64)), axis=1)
    pa = np.concatenate((p, np.ones((p.shape[0], 1), dtype=np.float64)), axis=1)
    reg = np.eye(xa.shape[1], dtype=np.float64) * float(penalty)
    reg[-1, -1] = 0.0
    beta = np.linalg.solve(xa.T @ xa + reg, xa.T @ y)
    return np.asarray(pa @ beta, dtype=np.float32)


def _ridge_whiten_memory(values: np.ndarray, ridge: float = 1.0) -> np.ndarray:
    """Shrink unstable coefficient directions while returning to raw coordinates."""
    x = np.asarray(values, dtype=np.float64)
    mean = x.mean(axis=0, keepdims=True)
    std = np.maximum(x.std(axis=0, keepdims=True), 1.0e-6)
    z = (x - mean) / std
    covariance = (z.T @ z) / max(z.shape[0] - 1, 1)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = np.maximum(eigenvalues[order], 0.0)
    eigenvectors = eigenvectors[:, order]
    shrink = np.sqrt(eigenvalues / (eigenvalues + float(ridge)))
    transformed = (z @ eigenvectors * shrink) @ eigenvectors.T
    return (transformed * std + mean).astype(np.float32)


def _select_even_rows(rows: np.ndarray, limit: int) -> np.ndarray:
    values = np.asarray(rows, dtype=np.int64).reshape(-1)
    if values.size <= int(limit):
        return values
    positions = np.linspace(0, values.size - 1, int(limit), dtype=np.float64)
    return values[np.unique(np.rint(positions).astype(np.int64))]


@dataclass
class DataBundle:
    identity: dict[str, np.ndarray]
    coeff: dict[str, np.ndarray]
    decoder: np.ndarray
    matched_fit: np.ndarray
    matched_tune: np.ndarray
    shift_fit: np.ndarray
    shift_tune_truth: np.ndarray
    shift_tune_pred: np.ndarray
    shift_hold_pred: np.ndarray
    perts: dict[str, np.ndarray]
    truth_tune: np.ndarray
    truth_hold: np.ndarray
    bags_fit: np.ndarray
    masks_fit: np.ndarray
    response64_fit: np.ndarray
    response64_basis: np.ndarray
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
        matched_tune = np.asarray(z["matched_delta_tune"], dtype=np.float32)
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

    # Uncentered FIT-only direct SVD.  This is deliberately not PCA.
    _u, singular, vh = np.linalg.svd(
        np.asarray(coeff_fit, dtype=np.float64),
        full_matrices=False,
    )
    response64_basis = np.asarray(vh[:DIRECT_SVD_DIM].T, dtype=np.float32)
    response64_fit = np.asarray(coeff_fit @ response64_basis, dtype=np.float32)

    # Decode gene residuals -> current coefficient coordinates -> unrotated direct-SVD64.
    gram = np.asarray(decoder.T @ decoder, dtype=np.float64)
    reg = gram + COEFF_ENCODER_RIDGE * np.eye(gram.shape[0], dtype=np.float64)
    coefficient_encoder = (
        np.asarray(decoder, dtype=np.float64) @ np.linalg.inv(reg)
    ).astype(np.float32)
    gene_to_response64 = np.asarray(
        coefficient_encoder @ response64_basis,
        dtype=np.float32,
    )

    with np.load(teacher_summary, allow_pickle=False) as z:
        cell_ids = np.asarray(z["residual_cell_ids"]).astype(str)
        labels = np.asarray(z["residual_cell_perturbation_labels"]).astype(str)
        split_labels = np.asarray(z["residual_cell_split_labels"]).astype(str)
        residual_gene_ids = np.asarray(z["response_gene_ids"]).astype(str)
    if not np.array_equal(residual_gene_ids, response_gene_ids):
        raise ValueError("teacher residual gene axis differs from current target bundle")

    residuals = np.load(teacher_cells, mmap_mode="r")
    if residuals.shape != (cell_ids.shape[0], decoder.shape[0]):
        raise ValueError(
            f"teacher residual shape differs: {residuals.shape} vs "
            f"{(cell_ids.shape[0], decoder.shape[0])}"
        )

    # Project once; no row centering, no rotated response basis.
    projected = np.empty((cell_ids.shape[0], DIRECT_SVD_DIM), dtype=np.float32)
    projection_t = torch.as_tensor(gene_to_response64, device=device)
    chunk = 4096
    with torch.no_grad():
        for start in range(0, cell_ids.shape[0], chunk):
            end = min(start + chunk, cell_ids.shape[0])
            x = torch.as_tensor(
                np.asarray(residuals[start:end], dtype=np.float32),
                device=device,
            )
            projected[start:end] = (x @ projection_t).cpu().numpy().astype(np.float32)
    del residuals, projection_t
    torch.cuda.empty_cache()

    # Column scaling only.  There is no row-centering operation.
    response_mean = response64_fit.mean(axis=0, keepdims=True)
    response_std = np.maximum(response64_fit.std(axis=0, keepdims=True), 1.0e-6)
    projected = ((projected - response_mean) / response_std).astype(np.float32)
    response64_fit_z = ((response64_fit - response_mean) / response_std).astype(np.float32)

    index: dict[tuple[str, str], list[int]] = {}
    for row, (split, pert) in enumerate(zip(split_labels.tolist(), labels.tolist(), strict=True)):
        index.setdefault((str(split), str(pert)), []).append(row)

    bags = np.zeros(
        (target_perts["fit"].shape[0], int(max_cells), DIRECT_SVD_DIM),
        dtype=np.float32,
    )
    masks = np.zeros((target_perts["fit"].shape[0], int(max_cells)), dtype=bool)
    counts: list[int] = []
    for row, pert in enumerate(target_perts["fit"].tolist()):
        raw = index.get(("fit", str(pert)))
        if raw is None:
            raise ValueError(f"no FIT teacher cells for {pert}")
        chosen = _select_even_rows(np.asarray(raw, dtype=np.int64), int(max_cells))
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

    shift_candidates = []
    for penalty in (0.1, 1.0, 10.0, 100.0, 1_000.0, 10_000.0, 100_000.0):
        pred = _ridge_predict(ctrl_fit, shift_fit, pred_ctrl_tune, penalty)
        shift_candidates.append(
            {
                "penalty": float(penalty),
                "tune_rowcorr": _rowcorr_np(pred, shift_tune_truth),
            }
        )
    shift_best = max(shift_candidates, key=lambda row: row["tune_rowcorr"])
    shift_tune_pred = _ridge_predict(
        ctrl_fit, shift_fit, pred_ctrl_tune, float(shift_best["penalty"])
    )
    shift_hold_pred = _ridge_predict(
        ctrl_fit, shift_fit, pred_ctrl_hold, float(shift_best["penalty"])
    )

    with np.load(scoring_path, allow_pickle=False) as z:
        truth_tune = np.asarray(z["global_delta_tune"], dtype=np.float32)
        truth_hold = np.asarray(z["global_delta_hold"], dtype=np.float32)
        scoring_perts = {
            "fit": np.asarray(z["perts_fit"]).astype(str),
            "tune": np.asarray(z["perts_tune"]).astype(str),
            "hold": np.asarray(z["perts_hold"]).astype(str),
        }
    for split in ("fit", "tune", "hold"):
        if not np.array_equal(scoring_perts[split], target_perts[split]):
            raise ValueError(f"scoring/target perturbation order differs: {split}")

    coeff_mean = coeff_fit.mean(axis=0, keepdims=True).astype(np.float32)
    coeff_std = np.maximum(coeff_fit.std(axis=0, keepdims=True), 1.0e-6).astype(np.float32)

    # Projection sanity: aggregate matched response -> response64 should agree with direct
    # coefficient -> response64 closely if the current decoder contract is coherent.
    aggregate_projection = np.asarray(matched_fit @ gene_to_response64, dtype=np.float32)
    projection_diag = {
        "aggregate_response64_rowcorr": _rowcorr_np(
            aggregate_projection, response64_fit
        ),
        "aggregate_response64_rmse": float(
            np.sqrt(np.mean((aggregate_projection - response64_fit) ** 2))
        ),
    }

    return DataBundle(
        identity=identity,
        coeff={"fit": coeff_fit, "tune": coeff_tune},
        decoder=decoder,
        matched_fit=matched_fit,
        matched_tune=matched_tune,
        shift_fit=shift_fit,
        shift_tune_truth=shift_tune_truth,
        shift_tune_pred=shift_tune_pred,
        shift_hold_pred=shift_hold_pred,
        perts=target_perts,
        truth_tune=truth_tune,
        truth_hold=truth_hold,
        bags_fit=bags,
        masks_fit=masks,
        response64_fit=response64_fit_z,
        response64_basis=response64_basis,
        coefficient_mean=coeff_mean,
        coefficient_std=coeff_std,
        diagnostics={
            "family_path": str(family_path),
            "targets_path": str(targets_path),
            "ctrl_path": str(ctrl_path),
            "scoring_path": str(scoring_path),
            "teacher_summary": str(teacher_summary),
            "teacher_cells": str(teacher_cells),
            "source_sha256": {
                "family64": _sha256_file(family_path),
                "response_target_bundle": _sha256_file(targets_path),
                "ctrl19_holdout": _sha256_file(ctrl_path),
                "scoring_truth": _sha256_file(scoring_path),
                "teacher_summary": _sha256_file(teacher_summary),
                "teacher_cells": _sha256_file(teacher_cells),
            },
            "direct_svd": {
                "fit_scope": "FIT only",
                "centered": False,
                "rotated": False,
                "rank": DIRECT_SVD_DIM,
                "leading_singular_value": float(singular[0]),
                "basis_shape": list(response64_basis.shape),
            },
            "cell_bags": {
                "max_cells": int(max_cells),
                "minimum_cells": int(min(counts)),
                "maximum_cells": int(max(counts)),
                "mean_cells": float(np.mean(counts)),
            },
            "shift_selection": {
                "scope": "FIT fit / TUNE select / no refit",
                "selected": shift_best,
                "candidates": shift_candidates,
            },
            "projection": projection_diag,
        },
    )


class CleanAsymmetricMIL(nn.Module):
    """Privileged FIT key / deployable identity query MIL."""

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
        if arm.shared_trunk:
            self.key_trunk = self.query_trunk
        else:
            self.key_trunk = copy.deepcopy(self.query_trunk)

        self.response_encoder = nn.Sequential(
            nn.Linear(DIRECT_SVD_DIM, HIDDEN_DIM),
            nn.SiLU(),
            nn.LayerNorm(HIDDEN_DIM),
            nn.Linear(HIDDEN_DIM, HIDDEN_DIM),
        )
        self.response_condition = nn.Linear(HIDDEN_DIM, HIDDEN_DIM)
        self.attn_v = nn.Linear(HIDDEN_DIM, HIDDEN_DIM)
        self.attn_w = nn.Linear(HIDDEN_DIM, 1, bias=False)

        self.key_head = nn.Linear(HIDDEN_DIM * 2, arm.latent_dim)
        self.query_head = nn.Linear(HIDDEN_DIM, arm.latent_dim)
        self.teacher_coeff_head = nn.Sequential(
            nn.Linear(arm.latent_dim, HIDDEN_DIM),
            nn.SiLU(),
            nn.Linear(HIDDEN_DIM, 210),
        )

    def identity_query(self, identity: torch.Tensor) -> torch.Tensor:
        hidden = self.query_trunk(identity)
        return F.normalize(self.query_head(hidden), dim=1)

    def memory_key(
        self,
        identity: torch.Tensor,
        bag: torch.Tensor,
        mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        identity_h = self.key_trunk(identity)
        if self.arm.use_response_key:
            cell_h = self.response_encoder(bag)
            if self.arm.pool == "mean":
                weights = mask.to(cell_h.dtype)
                weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(1.0)
                pooled = (weights[:, :, None] * cell_h).sum(dim=1)
            else:
                conditioned = cell_h + self.response_condition(identity_h)[:, None, :]
                logits = self.attn_w(torch.tanh(self.attn_v(conditioned))).squeeze(-1)
                logits = logits.masked_fill(~mask, -1.0e9)
                weights = torch.softmax(logits, dim=1)
                pooled = (weights[:, :, None] * cell_h).sum(dim=1)
        else:
            pooled = torch.zeros_like(identity_h)
        key = F.normalize(self.key_head(torch.cat((identity_h, pooled), dim=1)), dim=1)
        coeff_z = self.teacher_coeff_head(key)
        return key, coeff_z


def _memory_for_arm(data: DataBundle, arm: Arm) -> np.ndarray:
    if arm.memory_mode == "raw":
        return data.coeff["fit"]
    if arm.memory_mode == "ridge_whiten":
        return _ridge_whiten_memory(data.coeff["fit"])
    raise ValueError(arm.memory_mode)


def _retrieve(
    query: torch.Tensor,
    keys: torch.Tensor,
    memory: torch.Tensor,
    *,
    temperature: float,
    support: int,
    self_indices: torch.Tensor | None = None,
) -> torch.Tensor:
    logits = query @ keys.T
    if self_indices is not None:
        rows = torch.arange(logits.shape[0], device=logits.device)
        logits = logits.clone()
        logits[rows, self_indices] = -torch.inf

    if support > 0 and support < logits.shape[1]:
        selected = torch.topk(logits, k=int(support), dim=1)
        weights = torch.softmax(selected.values / float(temperature), dim=1)
        return torch.sum(weights[:, :, None] * memory[selected.indices], dim=1)

    return torch.softmax(logits / float(temperature), dim=1) @ memory


def _key_bank(
    model: CleanAsymmetricMIL,
    identity_fit: torch.Tensor,
    bags_fit: torch.Tensor,
    masks_fit: torch.Tensor,
    *,
    cell_limit: int,
    batch_size: int = 256,
) -> torch.Tensor:
    rows = []
    model.eval()
    with torch.no_grad():
        for start in range(0, identity_fit.shape[0], batch_size):
            end = min(start + batch_size, identity_fit.shape[0])
            key, _ = model.memory_key(
                identity_fit[start:end],
                bags_fit[start:end, :cell_limit],
                masks_fit[start:end, :cell_limit],
            )
            rows.append(key)
    return torch.cat(rows, dim=0)


def _evaluate_tune(
    model: CleanAsymmetricMIL,
    data: DataBundle,
    arm: Arm,
    *,
    device: torch.device,
    memory_np: np.ndarray,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    identity_fit = torch.as_tensor(data.identity["fit"], device=device)
    identity_tune = torch.as_tensor(data.identity["tune"], device=device)
    bags_fit = torch.as_tensor(data.bags_fit, device=device)
    masks_fit = torch.as_tensor(data.masks_fit, device=device)
    memory = torch.as_tensor(memory_np, device=device)

    keys = _key_bank(
        model,
        identity_fit,
        bags_fit,
        masks_fit,
        cell_limit=arm.cell_limit,
    )
    model.eval()
    with torch.no_grad():
        query = model.identity_query(identity_tune)

    rows: list[dict[str, Any]] = []
    best: dict[str, Any] | None = None
    for temperature in INFERENCE_TEMPERATURES:
        for support in INFERENCE_SUPPORTS:
            with torch.no_grad():
                pred_coeff = _retrieve(
                    query,
                    keys,
                    memory,
                    temperature=float(temperature),
                    support=int(support),
                )
            pred_coeff_np = pred_coeff.cpu().numpy().astype(np.float32)
            pred_gene = (
                pred_coeff_np @ data.decoder.T + data.shift_tune_pred
            ).astype(np.float32)
            row = {
                "temperature": float(temperature),
                "support": int(support),
                "tune_coeff_rowcorr": _rowcorr_np(
                    pred_coeff_np, data.coeff["tune"]
                ),
                "tune_PearsonDelta": float(
                    pearson_delta(pred_gene, data.truth_tune)
                ),
            }
            rows.append(row)
            if best is None or row["tune_PearsonDelta"] > best["tune_PearsonDelta"]:
                best = dict(row)
    if best is None:
        raise RuntimeError("TUNE retrieval search produced no candidate")
    return best, rows


def _train_arm(
    data: DataBundle,
    arm: Arm,
    *,
    seed: int,
    device: torch.device,
    epochs: int,
) -> dict[str, Any]:
    _seed(seed)
    model = CleanAsymmetricMIL(data.identity["fit"].shape[1], arm).to(device)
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
    coeff_z_fit = (coeff_fit - coeff_mean) / coeff_std
    memory_np = _memory_for_arm(data, arm)
    memory = torch.as_tensor(memory_np, device=device)

    generator = torch.Generator(device=device)
    generator.manual_seed(seed + 19)
    best_tune: dict[str, Any] | None = None
    best_state: dict[str, torch.Tensor] | None = None
    best_epoch = 0
    history: list[dict[str, Any]] = []
    n = int(identity_fit.shape[0])

    for epoch in range(1, int(epochs) + 1):
        # Epoch-lagged full FIT key bank.  Memory keys are privileged FIT objects.
        bank = _key_bank(
            model,
            identity_fit,
            bags_fit,
            masks_fit,
            cell_limit=arm.cell_limit,
        ).detach()

        model.train()
        order = torch.randperm(n, generator=generator, device=device)
        loss_total = 0.0
        batches = 0
        for start in range(0, n, BATCH_SIZE):
            idx = order[start : start + BATCH_SIZE]
            key, teacher_coeff_z = model.memory_key(
                identity_fit[idx],
                bags_fit[idx, : arm.cell_limit],
                masks_fit[idx, : arm.cell_limit],
            )
            query = model.identity_query(identity_fit[idx])

            teacher_coeff = teacher_coeff_z * coeff_std + coeff_mean
            teacher_mse = F.mse_loss(teacher_coeff_z, coeff_z_fit[idx])
            teacher_corr = 1.0 - _rowcorr_torch(
                teacher_coeff, coeff_fit[idx]
            ).mean()
            teacher_loss = teacher_mse + float(arm.teacher_corr_weight) * teacher_corr

            pred_coeff = _retrieve(
                query,
                bank,
                memory,
                temperature=float(arm.train_temperature),
                support=0,
                self_indices=idx,
            )
            pred_coeff_z = (pred_coeff - coeff_mean) / coeff_std
            retr_mse = F.mse_loss(pred_coeff_z, coeff_z_fit[idx])
            retr_corr = 1.0 - _rowcorr_torch(pred_coeff, coeff_fit[idx]).mean()
            retr_loss = retr_mse + float(arm.retrieval_corr_weight) * retr_corr

            distill = 1.0 - F.cosine_similarity(
                query,
                key.detach(),
                dim=1,
            ).mean()
            loss = (
                float(arm.teacher_weight) * teacher_loss
                + retr_loss
                + float(arm.distill_weight) * distill
            )

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            optimizer.step()

            loss_total += float(loss.detach().cpu())
            batches += 1

        if epoch != 1 and epoch % EVAL_EVERY != 0 and epoch != int(epochs):
            continue

        tune_best, tune_grid = _evaluate_tune(
            model,
            data,
            arm,
            device=device,
            memory_np=memory_np,
        )
        row = {
            "epoch": int(epoch),
            "loss": loss_total / max(batches, 1),
            **tune_best,
        }
        history.append(row)
        print(
            "CLEAN_MIL_TRAIN_ROW",
            json.dumps({"arm": arm.name, **row}, sort_keys=True),
            flush=True,
        )
        if (
            best_tune is None
            or tune_best["tune_PearsonDelta"] > best_tune["tune_PearsonDelta"]
        ):
            best_tune = dict(tune_best)
            best_epoch = int(epoch)
            best_state = {
                name: tensor.detach().cpu().clone()
                for name, tensor in model.state_dict().items()
            }
            best_tune_grid = tune_grid

    if best_state is None or best_tune is None:
        raise RuntimeError(f"arm {arm.name} produced no selected checkpoint")

    return {
        "arm": asdict(arm),
        "seed": int(seed),
        "best_epoch": best_epoch,
        "best_tune": best_tune,
        "best_tune_grid": best_tune_grid,
        "history": history,
        "state_dict": best_state,
        "memory": memory_np,
    }


def _evaluate_hold(
    trained: dict[str, Any],
    data: DataBundle,
    *,
    device: torch.device,
) -> dict[str, Any]:
    arm = Arm(**trained["arm"])
    model = CleanAsymmetricMIL(data.identity["fit"].shape[1], arm).to(device)
    model.load_state_dict(trained["state_dict"])
    model.eval()

    identity_fit = torch.as_tensor(data.identity["fit"], device=device)
    identity_hold = torch.as_tensor(data.identity["hold"], device=device)
    bags_fit = torch.as_tensor(data.bags_fit, device=device)
    masks_fit = torch.as_tensor(data.masks_fit, device=device)
    memory = torch.as_tensor(trained["memory"], device=device)

    keys = _key_bank(
        model,
        identity_fit,
        bags_fit,
        masks_fit,
        cell_limit=arm.cell_limit,
    )
    with torch.no_grad():
        query = model.identity_query(identity_hold)
        pred_coeff = _retrieve(
            query,
            keys,
            memory,
            temperature=float(trained["best_tune"]["temperature"]),
            support=int(trained["best_tune"]["support"]),
        )
    pred_coeff_np = pred_coeff.cpu().numpy().astype(np.float32)
    pred_gene = (
        pred_coeff_np @ data.decoder.T + data.shift_hold_pred
    ).astype(np.float32)
    return {
        "hold_PearsonDelta": float(pearson_delta(pred_gene, data.truth_hold)),
        "prediction_shape": list(pred_gene.shape),
        "coefficient_shape": list(pred_coeff_np.shape),
    }


def execute(
    *,
    stack_root: Path,
    scoring_path: Path,
    teacher_root: Path,
    output_root: Path,
    epochs: int,
) -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("clean MIL ablation requires CUDA")
    device = torch.device("cuda")
    _seed(SEED)
    output_root.mkdir(parents=True, exist_ok=True)

    print("CLEAN_MIL_PHASE data", flush=True)
    data = _load_data(
        stack_root=stack_root,
        scoring_path=scoring_path,
        teacher_root=teacher_root,
        max_cells=MAX_CELLS,
        device=device,
    )
    _write_json(output_root / "data_contract.json", data.diagnostics)
    print("CLEAN_MIL_DATA", json.dumps(data.diagnostics, sort_keys=True), flush=True)

    print("CLEAN_MIL_PHASE ablation", flush=True)
    trained_rows: list[dict[str, Any]] = []
    for index, arm in enumerate(ARMS):
        print(
            "CLEAN_MIL_ARM_START",
            json.dumps({"index": index, "count": len(ARMS), "arm": asdict(arm)}, sort_keys=True),
            flush=True,
        )
        trained = _train_arm(
            data,
            arm,
            seed=SEED,
            device=device,
            epochs=int(epochs),
        )
        trained_rows.append(trained)
        print(
            "CLEAN_MIL_ARM_TUNE",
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

    # Freeze global ordering before reading HOLD.
    tune_order = sorted(
        range(len(trained_rows)),
        key=lambda idx: trained_rows[idx]["best_tune"]["tune_PearsonDelta"],
        reverse=True,
    )
    selected_index = int(tune_order[0])
    selected_name = str(trained_rows[selected_index]["arm"]["name"])
    frozen_ranking = [
        {
            "rank": rank + 1,
            "arm": trained_rows[idx]["arm"]["name"],
            "best_epoch": trained_rows[idx]["best_epoch"],
            "best_tune": trained_rows[idx]["best_tune"],
        }
        for rank, idx in enumerate(tune_order)
    ]
    _write_json(output_root / "tune_ranking.json", frozen_ranking)
    print(
        "CLEAN_MIL_TUNE_FREEZE",
        json.dumps({"winner": selected_name, "ranking": frozen_ranking}, sort_keys=True),
        flush=True,
    )

    # HOLD is evaluated only after the complete TUNE ranking is persisted.
    print("CLEAN_MIL_PHASE hold_open", flush=True)
    ablation_results = []
    for trained in trained_rows:
        hold = _evaluate_hold(trained, data, device=device)
        row = {
            "arm": trained["arm"],
            "best_epoch": trained["best_epoch"],
            "best_tune": trained["best_tune"],
            **hold,
        }
        ablation_results.append(row)
        print(
            "CLEAN_MIL_HOLD_ROW",
            json.dumps(
                {
                    "arm": trained["arm"]["name"],
                    "best_tune": trained["best_tune"],
                    **hold,
                },
                sort_keys=True,
            ),
            flush=True,
        )

    winner = next(row for row in ablation_results if row["arm"]["name"] == selected_name)
    selected_trained = trained_rows[selected_index]
    torch.save(
        {
            "schema_version": 1,
            "arm": selected_trained["arm"],
            "seed": selected_trained["seed"],
            "best_epoch": selected_trained["best_epoch"],
            "best_tune": selected_trained["best_tune"],
            "state_dict": selected_trained["state_dict"],
        },
        output_root / "selected_model.pt",
    )

    summary = {
        "schema_version": 1,
        "experiment": "clean_asymmetric_mil_ablation",
        "selection": "all architecture/hyperparameter selection on deployment-view TUNE; HOLD opened after global ranking freeze",
        "data_contract": {
            "query": "final perturbation identity only",
            "fit_memory_key": "same identity plus observed FIT direct-SVD64 response bag when enabled",
            "tune_hold_observed_response": False,
            "core83": False,
            "response40": False,
            "response_basis_rotation": False,
            "response_direct_svd_centered": False,
            "shared_identity_trunk_default": True,
            "memory_values": "direct response coefficients",
            "control_usage": "downstream gene-shift prediction only",
        },
        "winner_selected_on_tune": selected_name,
        "winner": winner,
        "tune_ranking": frozen_ranking,
        "ablation_results": ablation_results,
        "data_diagnostics": data.diagnostics,
    }
    _write_json(output_root / "summary.json", summary)
    print("CLEAN_MIL_FINAL", json.dumps(summary, sort_keys=True), flush=True)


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
