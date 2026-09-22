"""Convert one response-target bundle to direct response-coordinate space.

Top-level functions:
    `unrotate_response_target_bundle` reads an existing response-target NPZ and
    metadata JSON, maps rotated coefficient targets, matched-control
    coefficients, and decoder columns back to direct response-coordinate space,
    removes `response_rotation`, and writes a deterministic replacement bundle.
    `main` parses CLI arguments and prints the conversion diagnostics.

Example:
    python -m rico.commands.unrotate_response_targets \
      --input inputs/regenerated/response_target_bundle.npz \
      --metadata inputs/regenerated/response_target_bundle.json \
      --output experiments/rotation_free_response_targets/response_target_bundle.npz \
      --output-metadata experiments/rotation_free_response_targets/response_target_bundle.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from rico.domain.control_programs import write_deterministic_npz
from rico.domain.response_targets import (
    ResponseTargetBundleMetadata,
    _array_digests,
    _bundle_id,
    _source_identity,
)
from rico.files import write_bytes_atomic
from rico.serialization import model_json_bytes


def _read_npz(path: Path) -> dict[str, np.ndarray]:
    """Read one NPZ archive into owned arrays."""
    with np.load(path, allow_pickle=False) as archive:
        return {name: np.asarray(archive[name]).copy() for name in archive.files}


def _max_reconstruction_delta(
    *,
    old_coefficient: np.ndarray,
    old_decoder: np.ndarray,
    new_coefficient: np.ndarray,
    new_decoder: np.ndarray,
) -> float:
    """Return the maximum reconstruction change from the coordinate conversion."""
    old_reconstruction = old_coefficient @ old_decoder.T
    new_reconstruction = new_coefficient @ new_decoder.T
    return float(np.max(np.abs(old_reconstruction - new_reconstruction)))


def unrotate_response_target_bundle(
    *,
    input_path: Path,
    metadata_path: Path,
    output_path: Path,
    output_metadata_path: Path,
) -> dict[str, Any]:
    """Write a response-target bundle that has no rotation field or rotated targets."""
    arrays = _read_npz(input_path)
    if "response_rotation" not in arrays:
        raise ValueError("input bundle does not contain response_rotation")
    for name in (
        "coefficient_targets_fit",
        "coefficient_targets_tune",
        "control_coefficients_fit",
        "control_coefficients_tune",
        "response_decoder",
    ):
        if name not in arrays:
            raise ValueError(f"input bundle is missing {name}")

    metadata = ResponseTargetBundleMetadata.model_validate_json(
        metadata_path.read_text(encoding="utf-8")
    )
    rotation = np.asarray(arrays.pop("response_rotation"), dtype=np.float32)
    if rotation.ndim != 2 or rotation.shape[0] != rotation.shape[1]:
        raise ValueError(f"response_rotation shape is invalid: {rotation.shape}")

    old_fit = np.asarray(arrays["coefficient_targets_fit"], dtype=np.float32)
    old_tune = np.asarray(arrays["coefficient_targets_tune"], dtype=np.float32)
    old_control_fit = np.asarray(arrays["control_coefficients_fit"], dtype=np.float32)
    old_control_tune = np.asarray(arrays["control_coefficients_tune"], dtype=np.float32)
    old_decoder = np.asarray(arrays["response_decoder"], dtype=np.float32)
    arrays["coefficient_targets_fit"] = (old_fit @ rotation).astype(np.float32)
    arrays["coefficient_targets_tune"] = (old_tune @ rotation).astype(np.float32)
    arrays["control_coefficients_fit"] = (old_control_fit @ rotation).astype(np.float32)
    arrays["control_coefficients_tune"] = (old_control_tune @ rotation).astype(
        np.float32
    )
    arrays["response_decoder"] = (old_decoder @ rotation).astype(np.float32)

    fit_reconstruction_max_abs_delta = _max_reconstruction_delta(
        old_coefficient=old_fit,
        old_decoder=old_decoder,
        new_coefficient=arrays["coefficient_targets_fit"],
        new_decoder=arrays["response_decoder"],
    )
    tune_reconstruction_max_abs_delta = _max_reconstruction_delta(
        old_coefficient=old_tune,
        old_decoder=old_decoder,
        new_coefficient=arrays["coefficient_targets_tune"],
        new_decoder=arrays["response_decoder"],
    )

    training_digests = _array_digests(arrays)
    conversion_sources = (
        *metadata.source_artifacts,
        _source_identity("rotation_source_bundle", input_path),
        _source_identity("rotation_source_metadata", metadata_path),
    )
    base_sources = (
        *metadata.base_metadata.source_artifacts,
        _source_identity("rotation_source_bundle", input_path),
        _source_identity("rotation_source_metadata", metadata_path),
    )
    base_metadata = metadata.base_metadata.model_copy(
        update={
            "base_id": _bundle_id(
                training_digests,
                metadata.base_metadata.scoring_array_sha256,
                base_sources,
            ),
            "training_array_sha256": training_digests,
            "source_artifacts": base_sources,
        }
    )
    output_metadata = metadata.model_copy(
        update={
            "bundle_id": _bundle_id(
                training_digests,
                metadata.base_metadata.scoring_array_sha256,
                conversion_sources,
            ),
            "base_id": base_metadata.base_id,
            "base_metadata": base_metadata,
            "training_array_sha256": training_digests,
            "source_artifacts": conversion_sources,
        }
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_metadata_path.parent.mkdir(parents=True, exist_ok=True)
    write_deterministic_npz(output_path, **arrays)
    write_bytes_atomic(output_metadata_path, model_json_bytes(output_metadata))

    return {
        "output": str(output_path),
        "output_metadata": str(output_metadata_path),
        "bundle_id": output_metadata.bundle_id,
        "removed_key": "response_rotation",
        "fit_reconstruction_max_abs_delta": fit_reconstruction_max_abs_delta,
        "tune_reconstruction_max_abs_delta": tune_reconstruction_max_abs_delta,
        "control_fit_coefficients_rotated": True,
        "control_tune_coefficients_rotated": True,
    }


def _parser() -> argparse.ArgumentParser:
    """Build the unrotation command-line interface."""
    parser = argparse.ArgumentParser(
        description="Convert a response-target bundle to direct response coordinates."
    )
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--output-metadata", type=Path, required=True)
    return parser


def main() -> None:
    """Run one response-target bundle conversion and print JSON diagnostics."""
    args = _parser().parse_args()
    result = unrotate_response_target_bundle(
        input_path=args.input,
        metadata_path=args.metadata,
        output_path=args.output,
        output_metadata_path=args.output_metadata,
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
