"""Step02 state construction for the result path.

This module loads the fixed Step02 inputs, constructs descriptor blocks,
builds slot logits from the `mil_proto_identity_npz` student and teacher
arrays, and builds the denoised memory bank used by the Step02 proposal stage.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from ..shared.determinism import deterministic_numpy_svd
from ..runtime.layout import repo_rel
from ..shared.matrix_ops import l2_rows_np
from ..shared.logging import emit
from ..shared.normalization import standardize_split_dict
from ..shared.splits import FIT_TUNE_HOLD_PROXY_SPLITS, Split
from .data import load_clean_step02_data, selected_k210_route
from .split_features import load_split_feature_blocks

SPLITS = FIT_TUNE_HOLD_PROXY_SPLITS


def _proto_key(split: str, stem: str) -> str:
    """Return the MIL proto key for one split and tensor stem."""
    suffix = "hold_proxy" if split == Split.HOLD_PROXY else split
    return f"{stem}_{suffix}"


def pca_denoise(
    memory: np.ndarray,
    rank: int,
    *,
    svd_backend: str,
    svd_seed: int,
    svd_sign_mode: str,
) -> np.ndarray:
    """Project a memory bank onto its leading PCA subspace and decode it back."""
    x = np.asarray(memory, dtype=np.float64)
    mean = x.mean(axis=0, keepdims=True)
    centered = x - mean
    u, s, vt = deterministic_numpy_svd(
        centered,
        backend=str(svd_backend),
        seed=int(svd_seed),
        sign_mode=str(svd_sign_mode),
        full_matrices=False,
    )
    kept = int(min(int(rank), vt.shape[0]))
    return ((u[:, :kept] * s[:kept]) @ vt[:kept] + mean).astype(np.float32)


def whitened_pca_denoise(
    memory: np.ndarray,
    rank: int,
    *,
    svd_backend: str,
    svd_seed: int,
    svd_sign_mode: str,
) -> np.ndarray:
    """Apply PCA denoising after per-column standardization."""
    x = np.asarray(memory, dtype=np.float64)
    mean = x.mean(axis=0, keepdims=True)
    sd = np.maximum(x.std(axis=0, keepdims=True), 1.0e-6)
    denoised = pca_denoise(
        ((x - mean) / sd).astype(np.float32),
        int(rank),
        svd_backend=str(svd_backend),
        svd_seed=int(svd_seed),
        svd_sign_mode=str(svd_sign_mode),
    ).astype(np.float64)
    return (denoised * sd + mean).astype(np.float32)


def ridge_whiten_shrink_memory(memory: np.ndarray, ridge: float) -> np.ndarray:
    """Shrink standardized coefficient rows in the covariance eigenbasis."""
    x = np.asarray(memory, dtype=np.float64)
    mean = x.mean(axis=0, keepdims=True)
    sd = np.maximum(x.std(axis=0, keepdims=True), 1.0e-6)
    z = (x - mean) / sd
    cov = (z.T @ z) / max(int(z.shape[0]) - 1, 1)
    eigvals, eigvecs = np.linalg.eigh(cov)
    order = np.argsort(eigvals)[::-1]
    eigvals = np.maximum(eigvals[order], 0.0)
    eigvecs = eigvecs[:, order]
    shrink = np.sqrt(eigvals / (eigvals + max(float(ridge), 1.0e-12)))
    z_out = (z @ eigvecs * shrink) @ eigvecs.T
    return (z_out * sd + mean).astype(np.float32)


def smooth_memory_by_teacher_neighbors(memory: np.ndarray, teacher_key: np.ndarray, neighbor_k: int, blend: float) -> np.ndarray:
    """Blend each memory row with its nearest teacher-key neighbors."""
    mem = np.asarray(memory, dtype=np.float32)
    key = l2_rows_np(np.asarray(teacher_key, dtype=np.float32))
    sim = key @ key.T
    np.fill_diagonal(sim, -1.0e9)
    k = int(min(int(neighbor_k), max(1, sim.shape[1] - 1)))
    order = np.argsort(-sim, axis=1)[:, :k]
    weights = np.exp(np.take_along_axis(sim, order, axis=1)).astype(np.float32)
    weights /= np.maximum(weights.sum(axis=1, keepdims=True), 1.0e-8)
    neighbor_mean = (weights[:, :, None] * mem[order]).sum(axis=1)
    return ((1.0 - float(blend)) * mem + float(blend) * neighbor_mean).astype(np.float32)


def build_memory_bank(
    *,
    target_memory: np.ndarray,
    teacher_key: np.ndarray,
    rank: int,
    blend: float,
    neighbor_k: int,
    svd_backend: str,
    svd_seed: int,
    svd_sign_mode: str,
    transform: str = "ridge_whiten",
    ridge: float = 1.0,
) -> np.ndarray:
    """Build the denoised Step02 memory bank from configured coefficient targets."""
    if str(transform) == "zscore_pca":
        denoised = whitened_pca_denoise(
            np.asarray(target_memory, dtype=np.float32),
            int(rank),
            svd_backend=str(svd_backend),
            svd_seed=int(svd_seed),
            svd_sign_mode=str(svd_sign_mode),
        )
    elif str(transform) == "ridge_whiten":
        denoised = ridge_whiten_shrink_memory(
            np.asarray(target_memory, dtype=np.float32),
            ridge=float(ridge),
        )
    else:
        raise ValueError(f"unsupported Step02 memory transform: {transform}")
    return smooth_memory_by_teacher_neighbors(
        denoised,
        teacher_key,
        neighbor_k=int(neighbor_k),
        blend=float(blend),
    ).astype(np.float32)


def descriptor_blocks(
    input_root: Path,
    *,
    reference_splits: tuple[str, ...],
) -> dict[str, dict[str, np.ndarray]]:
    """Load and standardize the descriptor blocks used by the Step02 state."""
    raw = load_split_feature_blocks(Path(input_root)).blocks
    std = {
        name: standardize_split_dict(
            value,
            reference_splits=reference_splits,
            output_splits=SPLITS,
        )
        for name, value in raw.items()
    }
    std["core_response"] = {split: np.concatenate([std["core83"][split], std["response40"][split]], axis=1).astype(np.float32) for split in SPLITS}
    std["family_response"] = {split: np.concatenate([std["family"][split], std["response40"][split]], axis=1).astype(np.float32) for split in SPLITS}
    std["all187"] = {split: np.concatenate([std["core83"][split], std["family"][split], std["response40"][split]], axis=1).astype(np.float32) for split in SPLITS}
    return std


def build_control_query(
    proto: Any,
    blocks: dict[str, dict[str, np.ndarray]],
    *,
    reference_splits: tuple[str, ...],
) -> dict[str, np.ndarray]:
    """Build query rows for the control-similarity part of the slot logits."""
    raw = {
        "fit": np.concatenate([np.asarray(proto["student_z_fit"], dtype=np.float32), blocks["family"]["fit"], blocks["response40"]["fit"]], axis=1).astype(np.float32),
        "tune": np.concatenate([np.asarray(proto["student_z_tune"], dtype=np.float32), blocks["family"]["tune"], blocks["response40"]["tune"]], axis=1).astype(np.float32),
        Split.HOLD_PROXY: np.concatenate([np.asarray(proto["student_z_hold_proxy"], dtype=np.float32), blocks["family"][Split.HOLD_PROXY], blocks["response40"][Split.HOLD_PROXY]], axis=1).astype(np.float32),
    }
    return standardize_split_dict(raw, reference_splits=reference_splits, output_splits=SPLITS)


def build_control_logits(query: dict[str, np.ndarray], tau: float, donor_splits: tuple[str, ...]) -> dict[str, np.ndarray]:
    """Build leave-one-out control-similarity logits over donor rows."""
    keys = np.concatenate([query[split] for split in donor_splits], axis=0).astype(np.float32)
    keys = l2_rows_np(keys)
    donor_offsets: dict[str, int] = {}
    cursor = 0
    for split in donor_splits:
        donor_offsets[split] = cursor
        cursor += int(query[split].shape[0])
    out: dict[str, np.ndarray] = {}
    for split in SPLITS:
        q = l2_rows_np(query[split])
        logits = (q @ keys.T) / max(float(tau), 1.0e-8)
        if split in donor_offsets:
            offset = donor_offsets[split]
            rows = np.arange(logits.shape[0])
            logits[rows, rows + offset] = -1.0e9
        norm = logits - np.max(logits, axis=1, keepdims=True)
        logsum = np.log(np.maximum(np.exp(norm).sum(axis=1, keepdims=True), 1.0e-12))
        out[split] = (norm - logsum).astype(np.float32)
    return out


def build_slot_logits(
    *,
    proto: Any,
    blocks: dict[str, dict[str, np.ndarray]],
    selected_block: dict[str, np.ndarray],
    control_query: dict[str, np.ndarray],
    temperature: float,
    family_weight: float,
    block_weight: float,
    control_tau: float,
    control_eta: float,
    donor_splits: tuple[str, ...],
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Build slot logits and normalized slot weights for the Step02 proposal stage."""
    memory_key = l2_rows_np(np.concatenate([np.asarray(proto[_proto_key(split, "teacher_z")], dtype=np.float32) for split in donor_splits], axis=0))
    memory_family = l2_rows_np(np.concatenate([blocks["family"][split] for split in donor_splits], axis=0))
    memory_block = l2_rows_np(np.concatenate([selected_block[split] for split in donor_splits], axis=0))
    control_logits = build_control_logits(control_query, tau=float(control_tau), donor_splits=donor_splits)
    donor_offsets: dict[str, int] = {}
    cursor = 0
    for donor_split in donor_splits:
        donor_offsets[donor_split] = cursor
        cursor += int(blocks["family"][donor_split].shape[0])
    slot_logits: dict[str, np.ndarray] = {}
    slot_weights: dict[str, np.ndarray] = {}
    for split in SPLITS:
        h = np.asarray(proto[_proto_key(split, "student_prototype_slots")], dtype=np.float32)
        pi = np.asarray(proto[_proto_key(split, "student_prototype_weights")], dtype=np.float32)
        slots = h / np.maximum(np.linalg.norm(h, axis=2, keepdims=True), 1.0e-8)
        base = np.einsum("bkd,md->bkm", slots, memory_key, optimize=True) / max(float(temperature), 1.0e-6)
        family_sim = l2_rows_np(blocks["family"][split]) @ memory_family.T
        block_sim = l2_rows_np(selected_block[split]) @ memory_block.T
        for slot in range(int(base.shape[1])):
            base[:, slot, :] = base[:, slot, :] + float(family_weight) * family_sim + float(block_weight) * block_sim
        base = base + np.log(np.maximum(pi, 1.0e-12))[:, :, None]
        base = base + float(control_eta) * control_logits[split][:, None, :]
        if split in donor_offsets:
            offset = donor_offsets[split]
            rows = np.arange(base.shape[0])
            base[rows, :, rows + offset] = -1.0e9
        slot_logits[split] = base.astype(np.float32)
        slot_weights[split] = (pi / np.maximum(pi.sum(axis=1, keepdims=True), 1.0e-8)).astype(np.float32)
    return slot_logits, slot_weights


def build_step02_state(
    *,
    input_root: Path,
    step01_prediction_npz: Path,
    log_file: Path,
    proto_path: Path | None = None,
    descriptor_standardization_splits: tuple[str, ...] = ("fit", "tune"),
    control_standardization_splits: tuple[str, ...] = ("fit", "tune"),
    proposal_donor_splits: tuple[str, ...] = ("fit",),
    proposal_memory_splits: tuple[str, ...] = ("fit",),
    route_standardization_splits: tuple[str, ...] = ("fit", "tune"),
    memory_rank: int = 192,
    memory_blend: float = 0.30,
    memory_transform: str = "ridge_whiten",
    memory_ridge: float = 1.0,
    slot_temperature: float = 0.10,
    family_weight: float = 12.0,
    block_weight: float = 2.0,
    control_tau: float = 0.08,
    control_eta: float = 0.125,
    memory_neighbor_k: int = 4,
    memory_svd_backend: str = "numpy_svd",
    memory_svd_seed: int = 0,
    memory_svd_sign_mode: str = "vt_max_abs_positive",
    interaction_svd_backend: str = "numpy_svd",
    interaction_svd_seed: int = 0,
    interaction_svd_sign_mode: str = "vt_max_abs_positive",
) -> dict[str, Any]:
    """Build the full Step02 state from one input root and Step01 prediction NPZ."""
    data = load_clean_step02_data(input_root=input_root, step01_prediction_npz=step01_prediction_npz)
    proto_path = Path(proto_path) if proto_path is not None else (input_root / "derived/mil_proto/mil_proto_identity_vectors.npz")
    blocks = descriptor_blocks(
        input_root,
        reference_splits=descriptor_standardization_splits,
    )
    selected_step01 = selected_k210_route(
        data["base_coeff"],
        data["semantic_default"],
        data["rotation"],
        reference_splits=tuple(route_standardization_splits),
    )
    with np.load(proto_path, allow_pickle=True) as proto:
        teacher_memory = l2_rows_np(
            np.concatenate(
                [
                    np.asarray(proto[_proto_key(split, "teacher_z")], dtype=np.float32)
                    for split in proposal_memory_splits
                ],
                axis=0,
            )
        )
        control_query = build_control_query(
            proto,
            blocks,
            reference_splits=control_standardization_splits,
        )
        slot_logits, slot_weights = build_slot_logits(
            proto=proto,
            blocks=blocks,
            selected_block=selected_step01,
            control_query=control_query,
            temperature=float(slot_temperature),
            family_weight=float(family_weight),
            block_weight=float(block_weight),
            control_tau=float(control_tau),
            control_eta=float(control_eta),
            donor_splits=proposal_donor_splits,
        )
        memory = build_memory_bank(
            target_memory=np.concatenate(
                [np.asarray(data["true_coeff"][split], dtype=np.float32) for split in proposal_memory_splits],
                axis=0,
            ),
            teacher_key=teacher_memory.astype(np.float32),
            rank=int(memory_rank),
            blend=float(memory_blend),
            neighbor_k=int(memory_neighbor_k),
            transform=str(memory_transform),
            ridge=float(memory_ridge),
            svd_backend=str(memory_svd_backend),
            svd_seed=int(memory_svd_seed),
            svd_sign_mode=str(memory_svd_sign_mode),
        )
    emit(
        log_file,
        "STATE experiment=clean_step02_local "
        f"proto={repo_rel(proto_path)} memory_rows={memory.shape[0]} "
        f"slot_count={slot_weights['fit'].shape[1]} "
        f"proposal_donor_splits={','.join(proposal_donor_splits)} "
        f"proposal_memory_splits={','.join(proposal_memory_splits)} "
        f"memory_transform={memory_transform} memory_ridge={float(memory_ridge):.6g} "
        f"memory_svd_backend={memory_svd_backend} interaction_svd_backend={interaction_svd_backend}",
    )
    return {
        "input_root": Path(input_root),
        "data": data,
        "selected_step01": selected_step01,
        "bundle": {"slot_logits": slot_logits, "slot_weights": slot_weights},
        "memory": memory,
        "blocks": blocks,
        "decomposition": {
            "memory_svd_backend": str(memory_svd_backend),
            "memory_svd_seed": int(memory_svd_seed),
            "memory_svd_sign_mode": str(memory_svd_sign_mode),
            "memory_transform": str(memory_transform),
            "memory_ridge": float(memory_ridge),
            "interaction_svd_backend": str(interaction_svd_backend),
            "interaction_svd_seed": int(interaction_svd_seed),
            "interaction_svd_sign_mode": str(interaction_svd_sign_mode),
        },
    }
