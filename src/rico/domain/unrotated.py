"""Domain logic for the clean, rotation-free 147-dimensional Hopfield representation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from rico.domain.control_programs import write_deterministic_npz
from rico.domain.hopfield import _standardize
from rico.files import write_bytes_atomic
from rico.hashing import ordered_strings_sha256, typed_array_sha256
from rico.serialization import model_json_bytes

if TYPE_CHECKING:
    from rico.domain.hopfield import HopfieldArrays


class UnrotatedDescriptorMetadata(BaseModel):
    """Bind rotation-free descriptor rows to exact axes and input digests."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal[1] = 1
    method: Literal["direct_unrotated_svd_family64_v1"] = (
        "direct_unrotated_svd_family64_v1"
    )
    hold_prediction_mode: Literal["linear_ridge", "knn_retrieval"] = "knn_retrieval"
    retrieval_pool: Literal["fit_only", "fit_and_tune"] = "fit_and_tune"
    dimensions: Literal[147] = 147
    control_dimensions: Literal[19] = 19
    svd_dimensions: Literal[64] = 64
    family_dimensions: Literal[64] = 64
    fit_count: int = Field(gt=0)
    tune_count: int = Field(gt=0)
    hold_count: int = Field(gt=0)
    fit_perturbations_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    tune_perturbations_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    hold_perturbations_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    descriptor_sha256: dict[str, str]
    family64_scale: float = Field(default=1.3, ge=0.1, le=5.0)
    knn_k: int = Field(default=16, ge=1)
    knn_temperature: float = Field(default=0.20, gt=0.0)


@dataclass(frozen=True, slots=True)
class UnrotatedDescriptorBuild:
    """Carry split 147D feature rows and their metadata."""

    arrays: dict[str, np.ndarray]
    metadata: UnrotatedDescriptorMetadata


class Cluster64DescriptorMetadata(BaseModel):
    """Bind 192D cluster-prob descriptor rows to exact axes and input digests."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal[1] = 1
    method: Literal["cluster64_svd_family64_v1"] = "cluster64_svd_family64_v1"
    hold_prediction_mode: Literal["linear_ridge", "knn_retrieval"] = "knn_retrieval"
    retrieval_pool: Literal["fit_only", "fit_and_tune"] = "fit_only"
    dimensions: Literal[192] = 192
    cluster_dimensions: Literal[64] = 64
    svd_dimensions: Literal[64] = 64
    family_dimensions: Literal[64] = 64
    fit_count: int = Field(gt=0)
    tune_count: int = Field(gt=0)
    hold_count: int = Field(gt=0)
    fit_perturbations_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    tune_perturbations_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    hold_perturbations_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    descriptor_sha256: dict[str, str]
    cluster64_scale: float = Field(default=1.0, ge=0.1, le=5.0)
    svd64_scale: float = Field(default=1.0, ge=0.1, le=5.0)
    family64_scale: float = Field(default=1.3, ge=0.1, le=5.0)
    knn_k: int = Field(default=16, ge=1)
    knn_temperature: float = Field(default=0.20, gt=0.0)


@dataclass(frozen=True, slots=True)
class Cluster64DescriptorBuild:
    """Carry split 192D cluster-prob feature rows and their metadata."""

    arrays: dict[str, np.ndarray]
    metadata: Cluster64DescriptorMetadata



def _read_npz(path: Path) -> dict[str, np.ndarray]:
    """Read one closed NPZ archive into owned arrays."""
    with np.load(path, allow_pickle=False) as archive:
        return {name: np.asarray(archive[name]).copy() for name in archive.files}


def build_unrotated_descriptors(
    *,
    response_targets_path: Path,
    core83_path: Path,
    family64_path: Path,
    method: Literal["linear_ridge", "knn_retrieval"] = "knn_retrieval",
    retrieval_pool: Literal["fit_only", "fit_and_tune"] = "fit_and_tune",
    knn_k: int = 16,
    knn_temperature: float = 0.20,
    family64_scale: float = 1.3,
    ridge_penalty: float = 1.0,
) -> UnrotatedDescriptorBuild:
    """Build the clean 147D rotation-free Hopfield query space."""
    targets = _read_npz(response_targets_path)
    core83 = _read_npz(core83_path)
    family = _read_npz(family64_path)

    # 1. Recover unrotated control coefficients C = C_rot @ V
    rotation = np.asarray(targets["response_rotation"], dtype=np.float32)
    c_fit_unrot = np.asarray(targets["control_coefficients_fit"], dtype=np.float32) @ rotation
    c_tune_unrot = np.asarray(targets["control_coefficients_tune"], dtype=np.float32) @ rotation

    # 2. Fit direct SVD on unrotated training coefficients
    c_train_unrot = np.concatenate([c_fit_unrot, c_tune_unrot], axis=0)
    _, _, vh = np.linalg.svd(c_train_unrot, full_matrices=False)
    v_top64 = vh[:64].T.astype(np.float32)

    proj_fit = c_fit_unrot @ v_top64
    proj_tune = c_tune_unrot @ v_top64

    # 3. Extract ctrl19
    ctrl19_fit = np.asarray(core83["core83_fit"][:, :19], dtype=np.float32)
    ctrl19_tune = np.asarray(core83["core83_tune"][:, :19], dtype=np.float32)
    ctrl19_hold_key = "core83_hold_proxy" if "core83_hold_proxy" in core83 else "core83_hold"
    ctrl19_hold = np.asarray(core83[ctrl19_hold_key][:, :19], dtype=np.float32)

    # 4. Extract raw family64 features
    fam_hold_key = "family64_hold_proxy" if "family64_hold_proxy" in family else "family64_hold"
    raw_fam = {
        "fit": np.asarray(family["family64_fit"], dtype=np.float32),
        "tune": np.asarray(family["family64_tune"], dtype=np.float32),
        "hold": np.asarray(family[fam_hold_key], dtype=np.float32),
    }

    # 5. Estimate holdout unrotated 64D SVD response coordinates
    if method == "knn_retrieval":
        # Graph-prior nearest neighbor retrieval using multiplex family64
        if retrieval_pool == "fit_only":
            fam_train = raw_fam["fit"]
            proj_train = proj_fit
        else:
            fam_train = np.concatenate([raw_fam["fit"], raw_fam["tune"]], axis=0)
            proj_train = np.concatenate([proj_fit, proj_tune], axis=0)

        fam_hold = raw_fam["hold"]

        # Standardize prior embeddings using fit partition statistics
        f_mean = raw_fam["fit"].mean(axis=0, keepdims=True)
        f_std = raw_fam["fit"].std(axis=0, keepdims=True) + 1e-6
        fam_train_std = (fam_train - f_mean) / f_std
        fam_hold_std = (fam_hold - f_mean) / f_std

        norm_train = np.linalg.norm(fam_train_std, axis=1, keepdims=True)
        norm_train = np.maximum(norm_train, 1e-12)
        norm_hold = np.linalg.norm(fam_hold_std, axis=1, keepdims=True)
        norm_hold = np.maximum(norm_hold, 1e-12)

        # Cosine similarity in standardized graph prior space
        sim = (fam_hold_std / norm_hold) @ (fam_train_std / norm_train).T  # (N_hold, N_train)

        k_eff = min(knn_k, fam_train.shape[0])
        top_k_idx = np.argpartition(-sim, kth=k_eff - 1, axis=1)[:, :k_eff]

        proj_hold = np.zeros((fam_hold.shape[0], 64), dtype=np.float32)

        for i in range(fam_hold.shape[0]):
            row_idx = top_k_idx[i]
            logits = sim[i, row_idx] / float(knn_temperature)
            logits_max = np.max(logits)
            exp_logits = np.exp(logits - logits_max)
            weights = exp_logits / np.sum(exp_logits)
            proj_hold[i] = np.sum(weights[:, None] * proj_train[row_idx], axis=0)
    else:
        # Linear Ridge regression from ctrl19
        best_penalty = float(ridge_penalty)
        best_score = -np.inf
        candidates = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0)

        x_fit_aug = np.concatenate([ctrl19_fit, np.ones((ctrl19_fit.shape[0], 1), dtype=np.float32)], axis=1)
        x_tune_aug = np.concatenate([ctrl19_tune, np.ones((ctrl19_tune.shape[0], 1), dtype=np.float32)], axis=1)
        gram_fit = x_fit_aug.T @ x_fit_aug

        for pen in candidates:
            reg = float(pen) * np.eye(gram_fit.shape[0], dtype=np.float32)
            reg[-1, -1] = 0.0
            w_cand = np.linalg.solve(gram_fit + reg, x_fit_aug.T @ c_fit_unrot)
            tune_pred = x_tune_aug @ w_cand
            x0 = tune_pred - tune_pred.mean(axis=1, keepdims=True)
            y0 = c_tune_unrot - c_tune_unrot.mean(axis=1, keepdims=True)
            den = np.maximum(np.linalg.norm(x0, axis=1) * np.linalg.norm(y0, axis=1), 1e-12)
            score = float(np.mean(np.sum(x0 * y0, axis=1) / den))
            if score > best_score:
                best_score = score
                best_penalty = float(pen)

        x_tr = np.concatenate([ctrl19_fit, ctrl19_tune], axis=0)
        x_tr_aug = np.concatenate([x_tr, np.ones((x_tr.shape[0], 1), dtype=np.float32)], axis=1)
        y_tr = np.concatenate([c_fit_unrot, c_tune_unrot], axis=0)

        gram_tr = x_tr_aug.T @ x_tr_aug
        reg_tr = float(best_penalty) * np.eye(gram_tr.shape[0], dtype=np.float32)
        reg_tr[-1, -1] = 0.0
        ridge_w = np.linalg.solve(gram_tr + reg_tr, x_tr_aug.T @ y_tr)

        x_hold_aug = np.concatenate([ctrl19_hold, np.ones((ctrl19_hold.shape[0], 1), dtype=np.float32)], axis=1)
        c_hold_unrot = x_hold_aug @ ridge_w
        proj_hold = c_hold_unrot @ v_top64

    # 6. Build raw 83D unrotated descriptors (19D ctrl19 + 64D unrotated SVD)
    raw_core_unrot = {
        "fit": np.concatenate([ctrl19_fit, proj_fit], axis=1),
        "tune": np.concatenate([ctrl19_tune, proj_tune], axis=1),
        "hold": np.concatenate([ctrl19_hold, proj_hold], axis=1),
    }
    std_core = _standardize(raw_core_unrot)

    # 7. Normalize family64
    std_fam = _standardize(raw_fam, scale=float(family64_scale))

    # 8. Concatenate into clean 147D query space
    feature = {
        "feature_fit": np.concatenate([std_core["fit"], std_fam["fit"]], axis=1).astype(np.float32),
        "feature_tune": np.concatenate([std_core["tune"], std_fam["tune"]], axis=1).astype(np.float32),
        "feature_hold_proxy": np.concatenate([std_core["hold"], std_fam["hold"]], axis=1).astype(np.float32),
        "perts_fit": np.asarray(targets["perts_fit"]).astype(str),
        "perts_tune": np.asarray(targets["perts_tune"]).astype(str),
        "perts_hold": np.asarray(targets["perts_hold"]).astype(str),
    }

    metadata = UnrotatedDescriptorMetadata(
        fit_count=int(feature["feature_fit"].shape[0]),
        tune_count=int(feature["feature_tune"].shape[0]),
        hold_count=int(feature["feature_hold_proxy"].shape[0]),
        fit_perturbations_sha256=ordered_strings_sha256(tuple(feature["perts_fit"].tolist())),
        tune_perturbations_sha256=ordered_strings_sha256(tuple(feature["perts_tune"].tolist())),
        hold_perturbations_sha256=ordered_strings_sha256(tuple(feature["perts_hold"].tolist())),
        descriptor_sha256={
            "fit": typed_array_sha256(feature["feature_fit"]),
            "tune": typed_array_sha256(feature["feature_tune"]),
            "hold_proxy": typed_array_sha256(feature["feature_hold_proxy"]),
        },
        family64_scale=float(family64_scale),
        hold_prediction_mode=method,
        knn_k=knn_k,
        knn_temperature=float(knn_temperature),
    )

    return UnrotatedDescriptorBuild(arrays=feature, metadata=metadata)


def write_unrotated_descriptors(
    destination: Path,
    metadata_destination: Path,
    build: UnrotatedDescriptorBuild,
) -> None:
    """Persist 147D unrotated descriptors and metadata atomically."""
    write_deterministic_npz(destination, **build.arrays)
    write_bytes_atomic(metadata_destination, model_json_bytes(build.metadata))


def load_unrotated_hopfield_arrays(
    *,
    unrotated_descriptors_path: Path,
    response_targets_path: Path,
    response_targets_metadata_path: Path,
) -> HopfieldArrays:
    """Assemble 147D query rows and training targets from unrotated descriptors."""
    import json

    from rico.domain.hopfield import (
        CANONICAL_SCORING_SURFACE,
        HopfieldArrays,
        HopfieldInputError,
        ResponseTargetBundleMetadata,
        _load_response_targets,
        _validate_response_contract,
        _validate_response_metadata_axes,
        sha256_bytes,
        sha256_file,
    )

    desc = _read_npz(unrotated_descriptors_path)
    metadata = ResponseTargetBundleMetadata.model_validate_json(
        response_targets_metadata_path.read_text(encoding="utf-8")
    )
    if metadata.scoring_surface != CANONICAL_SCORING_SURFACE:
        raise HopfieldInputError("response target metadata names another scoring surface")

    (
        target_axes,
        coefficient,
        matched_delta,
        gene_shift,
        genes,
        response_decoder,
        response_rotation,
    ) = _load_response_targets(response_targets_path, metadata)

    _validate_response_contract(
        target_axes=target_axes,
        coefficient=coefficient,
        matched_delta=matched_delta,
        genes=genes,
        response_decoder=response_decoder,
        response_rotation=response_rotation,
    )
    _validate_response_metadata_axes(
        target_axes=target_axes,
        genes=genes,
        metadata=metadata,
    )

    feature = {
        "fit": np.asarray(desc["feature_fit"], dtype=np.float32),
        "tune": np.asarray(desc["feature_tune"], dtype=np.float32),
        "hold": np.asarray(
            desc["feature_hold_proxy"] if "feature_hold_proxy" in desc else desc["feature_hold"],
            dtype=np.float32,
        ),
    }

    source_digests = {
        "unrotated_descriptors": sha256_file(unrotated_descriptors_path),
        "response_targets": sha256_file(response_targets_path),
        "response_targets_metadata": sha256_file(response_targets_metadata_path),
    }
    digest_payload = json.dumps(
        {
            "sources": source_digests,
            "variant_id": "unrotated_147d_hopfield",
        },
        separators=(",", ":"),
        sort_keys=True,
    ).encode()
    bundle_digest = sha256_bytes(digest_payload)

    return HopfieldArrays(
        feature=feature,
        coefficient=coefficient,
        matched_delta=matched_delta,
        gene_shift=gene_shift,
        perturbations=target_axes,
        genes=genes,
        response_decoder=response_decoder,
        response_rotation=response_rotation,
        bundle_digest=bundle_digest,
        response_target_bundle_id=metadata.bundle_id,
        source_digests=source_digests,
    )


def build_cluster64_descriptors(
    *,
    response_targets_path: Path,
    ctrl19_holdout_path: Path,
    family64_path: Path,
    method: Literal["linear_ridge", "knn_retrieval"] = "knn_retrieval",
    retrieval_pool: Literal["fit_only", "fit_and_tune"] = "fit_only",
    knn_k: int = 16,
    knn_temperature: float = 0.20,
    cluster64_scale: float = 1.0,
    svd64_scale: float = 1.0,
    family64_scale: float = 1.3,
    ridge_penalty: float = 1.0,
) -> Cluster64DescriptorBuild:
    """Build the 192D cluster-prob + SVD tail + family64 Hopfield query space.

    Replaces the 19D ctrl19 z-score with the full 64D soft cluster probability
    vector from the DistributionMLP.  The hold-split SVD coordinates are still
    estimated via KNN retrieval (or ridge regression) in family64 space, exactly
    mirroring the 147D unrotated pipeline.

    Descriptor layout (192D total):
        [ cluster_prob (64D) | unrotated SVD tail (64D) | family64 (64D) ]
    """
    targets = _read_npz(response_targets_path)
    holdout = _read_npz(ctrl19_holdout_path)
    family = _read_npz(family64_path)

    # 1. Load 64D soft cluster probability vectors
    cluster_prob = {
        "fit": np.asarray(holdout["cluster_probability_fit"], dtype=np.float32),
        "tune": np.asarray(holdout["cluster_probability_tune"], dtype=np.float32),
        "hold": np.asarray(holdout["cluster_probability_hold"], dtype=np.float32),
    }
    for split, arr in cluster_prob.items():
        if arr.ndim != 2 or arr.shape[1] != 64:
            raise ValueError(
                f"cluster_probability_{split} must be (N, 64); got {arr.shape}"
            )
        if not np.isfinite(arr).all():
            raise ValueError(f"cluster_probability_{split} contains non-finite values")

    # 2. Build unrotated SVD tail (same as 147D pipeline)
    rotation = np.asarray(targets["response_rotation"], dtype=np.float32)
    c_fit_unrot = (
        np.asarray(targets["control_coefficients_fit"], dtype=np.float32) @ rotation
    )
    c_tune_unrot = (
        np.asarray(targets["control_coefficients_tune"], dtype=np.float32) @ rotation
    )
    c_train_unrot = np.concatenate([c_fit_unrot, c_tune_unrot], axis=0)
    _, _, vh = np.linalg.svd(c_train_unrot, full_matrices=False)
    v_top64 = vh[:64].T.astype(np.float32)
    proj_fit = c_fit_unrot @ v_top64
    proj_tune = c_tune_unrot @ v_top64

    # 3. Extract raw family64 features
    fam_hold_key = (
        "family64_hold_proxy" if "family64_hold_proxy" in family else "family64_hold"
    )
    raw_fam = {
        "fit": np.asarray(family["family64_fit"], dtype=np.float32),
        "tune": np.asarray(family["family64_tune"], dtype=np.float32),
        "hold": np.asarray(family[fam_hold_key], dtype=np.float32),
    }

    # 4. Estimate holdout SVD coordinates (KNN or ridge — identical to 147D)
    if method == "knn_retrieval":
        if retrieval_pool == "fit_only":
            fam_train = raw_fam["fit"]
            proj_train = proj_fit
        else:
            fam_train = np.concatenate([raw_fam["fit"], raw_fam["tune"]], axis=0)
            proj_train = np.concatenate([proj_fit, proj_tune], axis=0)

        fam_hold = raw_fam["hold"]
        f_mean = raw_fam["fit"].mean(axis=0, keepdims=True)
        f_std = raw_fam["fit"].std(axis=0, keepdims=True) + 1e-6
        fam_train_std = (fam_train - f_mean) / f_std
        fam_hold_std = (fam_hold - f_mean) / f_std

        norm_train = np.maximum(
            np.linalg.norm(fam_train_std, axis=1, keepdims=True), 1e-12
        )
        norm_hold = np.maximum(
            np.linalg.norm(fam_hold_std, axis=1, keepdims=True), 1e-12
        )
        sim = (fam_hold_std / norm_hold) @ (fam_train_std / norm_train).T

        k_eff = min(knn_k, fam_train.shape[0])
        top_k_idx = np.argpartition(-sim, kth=k_eff - 1, axis=1)[:, :k_eff]
        proj_hold = np.zeros((fam_hold.shape[0], 64), dtype=np.float32)
        for i in range(fam_hold.shape[0]):
            row_idx = top_k_idx[i]
            logits = sim[i, row_idx] / float(knn_temperature)
            logits -= np.max(logits)
            w = np.exp(logits)
            w /= w.sum()
            proj_hold[i] = np.sum(w[:, None] * proj_train[row_idx], axis=0)
    else:
        # Ridge regression from cluster_prob (64D) to SVD coords
        x_fit = cluster_prob["fit"]
        x_tune = cluster_prob["tune"]
        x_fit_aug = np.concatenate(
            [x_fit, np.ones((x_fit.shape[0], 1), dtype=np.float32)], axis=1
        )
        x_tune_aug = np.concatenate(
            [x_tune, np.ones((x_tune.shape[0], 1), dtype=np.float32)], axis=1
        )
        gram_fit = x_fit_aug.T @ x_fit_aug

        best_penalty = float(ridge_penalty)
        best_score = -np.inf
        for pen in (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0):
            reg = float(pen) * np.eye(gram_fit.shape[0], dtype=np.float32)
            reg[-1, -1] = 0.0
            w_cand = np.linalg.solve(gram_fit + reg, x_fit_aug.T @ c_fit_unrot)
            tune_pred = x_tune_aug @ w_cand
            x0 = tune_pred - tune_pred.mean(axis=1, keepdims=True)
            y0 = c_tune_unrot - c_tune_unrot.mean(axis=1, keepdims=True)
            den = np.maximum(
                np.linalg.norm(x0, axis=1) * np.linalg.norm(y0, axis=1), 1e-12
            )
            score = float(np.mean(np.sum(x0 * y0, axis=1) / den))
            if score > best_score:
                best_score = score
                best_penalty = float(pen)

        x_tr = np.concatenate([x_fit, cluster_prob["tune"]], axis=0)
        x_tr_aug = np.concatenate(
            [x_tr, np.ones((x_tr.shape[0], 1), dtype=np.float32)], axis=1
        )
        y_tr = np.concatenate([c_fit_unrot, c_tune_unrot], axis=0)
        gram_tr = x_tr_aug.T @ x_tr_aug
        reg_tr = float(best_penalty) * np.eye(gram_tr.shape[0], dtype=np.float32)
        reg_tr[-1, -1] = 0.0
        ridge_w = np.linalg.solve(gram_tr + reg_tr, x_tr_aug.T @ y_tr)
        x_hold_aug = np.concatenate(
            [cluster_prob["hold"], np.ones((cluster_prob["hold"].shape[0], 1), dtype=np.float32)],
            axis=1,
        )
        proj_hold = (x_hold_aug @ ridge_w) @ v_top64

    # 5. Standardize cluster_prob block across fit+tune with optional scale
    clust_train = np.concatenate([cluster_prob["fit"], cluster_prob["tune"]], axis=0)
    clust_mean = clust_train.mean(axis=0, keepdims=True).astype(np.float32)
    clust_std = np.maximum(
        clust_train.std(axis=0, keepdims=True).astype(np.float32), 1e-6
    )
    std_clust = {
        split: (
            float(cluster64_scale) * (cluster_prob[split] - clust_mean) / clust_std
        ).astype(np.float32)
        for split in ("fit", "tune", "hold")
    }

    # 6. Standardize SVD tail block with optional scale
    raw_proj = {"fit": proj_fit, "tune": proj_tune, "hold": proj_hold}
    std_proj = _standardize(raw_proj, scale=float(svd64_scale))

    # 7. Normalize family64 with scale
    std_fam = _standardize(raw_fam, scale=float(family64_scale))

    # 8. Concatenate into 192D query space: [cluster_prob | SVD tail | family64]
    feature = {
        "feature_fit": np.concatenate(
            [std_clust["fit"], std_proj["fit"], std_fam["fit"]], axis=1
        ).astype(np.float32),
        "feature_tune": np.concatenate(
            [std_clust["tune"], std_proj["tune"], std_fam["tune"]], axis=1
        ).astype(np.float32),
        "feature_hold_proxy": np.concatenate(
            [std_clust["hold"], std_proj["hold"], std_fam["hold"]], axis=1
        ).astype(np.float32),
        "perts_fit": np.asarray(targets["perts_fit"]).astype(str),
        "perts_tune": np.asarray(targets["perts_tune"]).astype(str),
        "perts_hold": np.asarray(targets["perts_hold"]).astype(str),
    }
    for split in ("fit", "tune", "hold"):
        key = "feature_hold_proxy" if split == "hold" else f"feature_{split}"
        if feature[key].shape[1] != 192:
            raise ValueError(
                f"cluster64 descriptor {split} width is {feature[key].shape[1]}, expected 192"
            )

    metadata = Cluster64DescriptorMetadata(
        fit_count=int(feature["feature_fit"].shape[0]),
        tune_count=int(feature["feature_tune"].shape[0]),
        hold_count=int(feature["feature_hold_proxy"].shape[0]),
        hold_prediction_mode=method,
        retrieval_pool=retrieval_pool,
        fit_perturbations_sha256=ordered_strings_sha256(
            tuple(feature["perts_fit"].tolist())
        ),
        tune_perturbations_sha256=ordered_strings_sha256(
            tuple(feature["perts_tune"].tolist())
        ),
        hold_perturbations_sha256=ordered_strings_sha256(
            tuple(feature["perts_hold"].tolist())
        ),
        descriptor_sha256={
            "fit": typed_array_sha256(feature["feature_fit"]),
            "tune": typed_array_sha256(feature["feature_tune"]),
            "hold_proxy": typed_array_sha256(feature["feature_hold_proxy"]),
        },
        cluster64_scale=float(cluster64_scale),
        svd64_scale=float(svd64_scale),
        family64_scale=float(family64_scale),
        knn_k=knn_k,
        knn_temperature=float(knn_temperature),
    )
    return Cluster64DescriptorBuild(arrays=feature, metadata=metadata)


def write_cluster64_descriptors(
    destination: Path,
    metadata_destination: Path,
    build: Cluster64DescriptorBuild,
) -> None:
    """Persist 192D cluster-prob descriptors and metadata atomically."""
    write_deterministic_npz(destination, **build.arrays)
    write_bytes_atomic(metadata_destination, model_json_bytes(build.metadata))


def load_cluster64_hopfield_arrays(
    *,
    cluster64_descriptors_path: Path,
    response_targets_path: Path,
    response_targets_metadata_path: Path,
) -> "HopfieldArrays":
    """Assemble 192D query rows and training targets from cluster64 descriptors."""
    import json

    from rico.domain.hopfield import (
        CANONICAL_SCORING_SURFACE,
        HopfieldArrays,
        HopfieldInputError,
        ResponseTargetBundleMetadata,
        _load_response_targets,
        _validate_response_contract,
        _validate_response_metadata_axes,
        sha256_bytes,
        sha256_file,
    )

    desc = _read_npz(cluster64_descriptors_path)
    metadata = ResponseTargetBundleMetadata.model_validate_json(
        response_targets_metadata_path.read_text(encoding="utf-8")
    )
    if metadata.scoring_surface != CANONICAL_SCORING_SURFACE:
        raise HopfieldInputError(
            "response target metadata names another scoring surface"
        )

    (
        target_axes,
        coefficient,
        matched_delta,
        gene_shift,
        genes,
        response_decoder,
        response_rotation,
    ) = _load_response_targets(response_targets_path, metadata)

    _validate_response_contract(
        target_axes=target_axes,
        coefficient=coefficient,
        matched_delta=matched_delta,
        genes=genes,
        response_decoder=response_decoder,
        response_rotation=response_rotation,
    )
    _validate_response_metadata_axes(
        target_axes=target_axes,
        genes=genes,
        metadata=metadata,
    )

    feature = {
        "fit": np.asarray(desc["feature_fit"], dtype=np.float32),
        "tune": np.asarray(desc["feature_tune"], dtype=np.float32),
        "hold": np.asarray(
            desc["feature_hold_proxy"]
            if "feature_hold_proxy" in desc
            else desc["feature_hold"],
            dtype=np.float32,
        ),
    }

    source_digests = {
        "cluster64_descriptors": sha256_file(cluster64_descriptors_path),
        "response_targets": sha256_file(response_targets_path),
        "response_targets_metadata": sha256_file(response_targets_metadata_path),
    }
    digest_payload = json.dumps(
        {"sources": source_digests, "variant_id": "cluster64_192d_hopfield"},
        separators=(",", ":"),
        sort_keys=True,
    ).encode()
    bundle_digest = sha256_bytes(digest_payload)

    return HopfieldArrays(
        feature=feature,
        coefficient=coefficient,
        matched_delta=matched_delta,
        gene_shift=gene_shift,
        perturbations=target_axes,
        genes=genes,
        response_decoder=response_decoder,
        response_rotation=response_rotation,
        bundle_digest=bundle_digest,
        response_target_bundle_id=metadata.bundle_id,
        source_digests=source_digests,
    )
