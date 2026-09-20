"""Dataset array loading and axis validation for Hopfield models."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from rico.domain.hopfield.types import (
    CANONICAL_SCORING_SURFACE,
    FAMILY64_SCALE,
    FAMILY64_WIDTH,
    RESPONSE40_WIDTH,
    RESPONSE_COORDINATE_COUNT,
    RESPONSE_GENE_COUNT,
    SPLITS,
    TRAIN_SPLITS,
    VARIANT_ID,
    HopfieldArrays,
    HopfieldInputError,
)
from rico.domain.response_targets import ResponseTargetBundleMetadata
from rico.hashing import ordered_strings_sha256, sha256_bytes, sha256_file


def _standardize(
    arrays: dict[str, np.ndarray], scale: float = 1.0
) -> dict[str, np.ndarray]:
    """Fit mean and std on fit+tune rows and apply to all declared splits."""
    combined = np.concatenate([arrays[split] for split in TRAIN_SPLITS], axis=0)
    mean = combined.mean(axis=0, keepdims=True)
    std = combined.std(axis=0, keepdims=True)
    std = np.where(std > 1.0e-6, std, 1.0)
    return {
        split: (scale * (arrays[split] - mean) / std).astype(np.float32)
        for split in arrays
    }


def _read_npz(path: Path) -> dict[str, np.ndarray]:
    """Load an unpickled npz into an in-memory dictionary."""
    with np.load(path, allow_pickle=False) as archive:
        return {key: np.asarray(archive[key]) for key in archive.files}


def _require_representation_width(
    arrays: dict[str, np.ndarray], *, label: str, width: int
) -> None:
    """Ensure all declared splits match the expected feature dimension."""
    for split in SPLITS:
        if split not in arrays:
            raise HopfieldInputError(f"{label} is missing split {split}")
        if arrays[split].ndim != 2 or arrays[split].shape[1] != width:
            raise HopfieldInputError(
                f"{label} {split} width is {arrays[split].shape}, expected (*, {width})"
            )


def _validate_response_contract(
    *,
    target_axes: dict[str, np.ndarray],
    coefficient: dict[str, np.ndarray],
    matched_delta: dict[str, np.ndarray],
    genes: np.ndarray,
    response_decoder: np.ndarray,
    response_rotation: np.ndarray,
) -> None:
    """Validate target dimensions against response definitions."""
    if genes.ndim != 1 or genes.shape[0] != RESPONSE_GENE_COUNT:
        raise HopfieldInputError(
            f"response gene axis length is {genes.shape}, expected ({RESPONSE_GENE_COUNT},)"
        )
    if response_decoder.shape != (RESPONSE_GENE_COUNT, RESPONSE_COORDINATE_COUNT):
        raise HopfieldInputError(
            f"response decoder shape is {response_decoder.shape}, "
            f"expected ({RESPONSE_GENE_COUNT}, {RESPONSE_COORDINATE_COUNT})"
        )
    if response_rotation.shape != (
        RESPONSE_COORDINATE_COUNT,
        RESPONSE_COORDINATE_COUNT,
    ):
        raise HopfieldInputError(
            f"response rotation shape is {response_rotation.shape}, "
            f"expected ({RESPONSE_COORDINATE_COUNT}, {RESPONSE_COORDINATE_COUNT})"
        )
    for split in TRAIN_SPLITS:
        count = target_axes[split].shape[0]
        if coefficient[split].shape != (count, RESPONSE_COORDINATE_COUNT):
            raise HopfieldInputError(
                f"coefficient {split} shape is {coefficient[split].shape}, "
                f"expected ({count}, {RESPONSE_COORDINATE_COUNT})"
            )
        if matched_delta[split].shape != (count, RESPONSE_GENE_COUNT):
            raise HopfieldInputError(
                f"matched delta {split} shape is {matched_delta[split].shape}, "
                f"expected ({count}, {RESPONSE_GENE_COUNT})"
            )


def _validate_response_metadata_axes(
    *,
    target_axes: dict[str, np.ndarray],
    genes: np.ndarray,
    metadata: ResponseTargetBundleMetadata,
) -> None:
    """Require response axes to match the ordered digests in bundle metadata."""
    for split, digest in (
        ("fit", metadata.base_metadata.fit_perturbations_sha256),
        ("tune", metadata.base_metadata.tune_perturbations_sha256),
        ("hold", metadata.base_metadata.hold_perturbations_sha256),
    ):
        if ordered_strings_sha256(target_axes[split].tolist()) != digest:
            raise HopfieldInputError(
                f"response target {split} perturbation order differs from metadata"
            )
    if (
        ordered_strings_sha256(genes.tolist())
        != metadata.base_metadata.response_gene_ids_sha256
    ):
        raise HopfieldInputError("response gene axis digest differs from metadata")


def _load_response_targets(
    path: Path, metadata: ResponseTargetBundleMetadata
) -> tuple[
    dict[str, np.ndarray],
    dict[str, np.ndarray],
    dict[str, np.ndarray],
    dict[str, np.ndarray],
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Load target axes and arrays from the response bundle."""
    with np.load(path, allow_pickle=False) as archive:
        target_axes = {
            "fit": np.asarray(archive["perts_fit"]).astype(str),
            "tune": np.asarray(archive["perts_tune"]).astype(str),
            "hold": np.asarray(archive["perts_hold"]).astype(str),
        }
        coefficient = {
            "fit": np.asarray(archive["coefficient_targets_fit"], dtype=np.float32),
            "tune": np.asarray(archive["coefficient_targets_tune"], dtype=np.float32),
        }
        matched_delta = {
            "fit": np.asarray(archive["matched_delta_fit"], dtype=np.float32),
            "tune": np.asarray(archive["matched_delta_tune"], dtype=np.float32),
        }
        gene_shift = {
            "hold": np.asarray(archive["gene_shift_hold"], dtype=np.float32),
        }
        genes = np.asarray(archive["genes"]).astype(str)
        response_decoder = np.asarray(archive["response_decoder"], dtype=np.float32)
        response_rotation = np.asarray(archive["response_rotation"], dtype=np.float32)

    return (
        target_axes,
        coefficient,
        matched_delta,
        gene_shift,
        genes,
        response_decoder,
        response_rotation,
    )


def load_hopfield_arrays(
    *,
    core83_path: Path,
    response40_path: Path,
    family64_path: Path,
    response_targets_path: Path,
    response_targets_metadata_path: Path,
    family64_scale: float = FAMILY64_SCALE,
) -> HopfieldArrays:
    """Assemble query representations and targets from declared artifacts."""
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

    core83_data = _read_npz(core83_path)
    core83 = {
        split: np.asarray(core83_data[f"core83_{split}"], dtype=np.float32)
        for split in SPLITS
    }
    response40_data = _read_npz(response40_path)
    response40 = {
        split: np.asarray(response40_data[f"response40_{split}"], dtype=np.float32)
        for split in SPLITS
    }
    family64_data = _read_npz(family64_path)
    family64 = {
        split: np.asarray(
            family64_data[f"family64_{split if split != 'hold' else 'hold_proxy'}"],
            dtype=np.float32,
        )
        for split in SPLITS
    }

    _require_representation_width(
        response40, label="response40", width=RESPONSE40_WIDTH
    )
    _require_representation_width(family64, label="family64", width=FAMILY64_WIDTH)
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

    descriptor = _standardize(
        {
            split: np.concatenate([core83[split], response40[split]], axis=1)
            for split in SPLITS
        }
    )
    normalized_family64 = _standardize(family64, scale=family64_scale)
    feature = {
        split: np.concatenate(
            [descriptor[split], normalized_family64[split]], axis=1
        ).astype(np.float32)
        for split in SPLITS
    }

    source_digests = {
        "core83": sha256_file(core83_path),
        "response40": sha256_file(response40_path),
        "family64": sha256_file(family64_path),
        "response_targets": sha256_file(response_targets_path),
        "response_targets_metadata": sha256_file(response_targets_metadata_path),
    }
    digest_payload = json.dumps(
        {
            "family64_scale": family64_scale,
            "sources": source_digests,
            "variant_id": VARIANT_ID,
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


def load_global_control_scoring_truth(
    path: Path,
    metadata_path: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    """Read hold scoring truth and verify byte provenance."""
    metadata = ResponseTargetBundleMetadata.model_validate_json(
        metadata_path.read_text(encoding="utf-8")
    )
    if metadata.scoring_surface != CANONICAL_SCORING_SURFACE:
        raise HopfieldInputError("evaluation metadata names another scoring surface")
    with np.load(path, allow_pickle=False) as archive:
        truth = np.asarray(archive["global_delta_hold"], dtype=np.float32)
        counts = np.asarray(archive["counts_hold"], dtype=np.float32)
        perts = np.asarray(archive["perts_hold"]).astype(str)
    return truth, counts, perts, metadata.bundle_id
