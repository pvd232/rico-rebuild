"""Expose the shared response-target bundle as one VIPER Build stage."""

import json
from pathlib import Path

import numpy as np
from viper.config import BuildConfig
from viper.stages import StageContext, build

from rico.config import ResponseTargetBundleConfig
from rico.domain.response_targets import (
    ResponseTargetBaseMetadata,
    _array_digests,
    _bundle_id,
    build_response_target_base,
    build_response_target_bundle,
    write_response_target_base,
    write_response_target_bundle,
)
from rico.files import write_npz_compressed_atomic


class CoefficientTargetsFromResponseBundleConfig(BuildConfig):
    """Configure extraction of legal fit/tune coefficient targets."""


class ResponseTargetBaseFromBundleConfig(BuildConfig):
    """Configure extraction of the no-hold response-target base from a bundle."""


@build(config=ResponseTargetBundleConfig)
def response_target_base(
    context: StageContext[ResponseTargetBundleConfig],
) -> None:
    """Build fit/tune targets while isolating hold scoring truth."""
    bundle = build_response_target_base(
        slim_atlas=context.inputs["slim_atlas"],
        control_program_panel=context.inputs["control_program_panel"],
        response_program_panel=context.inputs["response_program_panel"],
        control_program_bank=context.inputs["control_program_bank"],
        control_program_bank_metadata=context.inputs["control_program_bank_metadata"],
        control_state=context.inputs["control_state"],
        control_state_metadata=context.inputs["control_state_metadata"],
        matched_control_residuals=context.inputs["matched_control_residuals"],
        matched_control_residuals_metadata=context.inputs[
            "matched_control_residuals_metadata"
        ],
        response_program_bank=context.inputs["response_program_bank"],
        response_program_bank_metadata=context.inputs["response_program_bank_metadata"],
        response_coordinates=context.inputs["response_coordinates"],
        response_coordinates_metadata=context.inputs["response_coordinates_metadata"],
        response_block_definitions=context.inputs["response_block_definitions"],
        response_block_definitions_metadata=context.inputs[
            "response_block_definitions_metadata"
        ],
        perturbation_splits=context.inputs["perturbation_splits"],
        config=context.config,
        device="cuda",
    )
    write_response_target_base(
        context.outputs["response_target_base"],
        context.outputs["global_control_scoring_truth"],
        context.outputs["response_target_base_metadata"],
        bundle,
    )


@build(config=ResponseTargetBundleConfig)
def response_target_bundle(
    context: StageContext[ResponseTargetBundleConfig],
) -> None:
    """Enrich the target base with the legal S6 ctrl19 hold shift."""
    bundle = build_response_target_bundle(
        response_target_base=context.inputs["response_target_base"],
        response_target_base_metadata=context.inputs["response_target_base_metadata"],
        ctrl19_holdout=context.inputs["ctrl19_holdout"],
        ctrl19_holdout_metadata=context.inputs["ctrl19_holdout_metadata"],
        config=context.config,
    )
    write_response_target_bundle(
        context.outputs["response_target_bundle"],
        context.outputs["response_target_bundle_metadata"],
        bundle,
    )


@build(config=CoefficientTargetsFromResponseBundleConfig)
def coefficient_targets_from_response_bundle(
    context: StageContext[CoefficientTargetsFromResponseBundleConfig],
) -> None:
    """Publish only fit/tune response coefficients for family64 training."""
    coefficient_targets = _extract_coefficient_targets_from_bundle(
        context.inputs["response_target_bundle"]
    )
    write_npz_compressed_atomic(
        context.outputs["coefficient_targets"], coefficient_targets
    )


def _extract_coefficient_targets_from_bundle(
    response_target_bundle: Path,
) -> dict[str, np.ndarray]:
    """Load only the legal fit/tune coefficient arrays from a response bundle."""
    required = (
        "coefficient_targets_fit",
        "coefficient_targets_tune",
        "perts_fit",
        "perts_tune",
    )
    with np.load(response_target_bundle, allow_pickle=False) as archive:
        missing = tuple(key for key in required if key not in archive)
        if missing:
            raise ValueError(
                f"response target bundle lacks coefficient keys: {missing}"
            )
        return {
            "coefficient_targets_fit": np.asarray(
                archive["coefficient_targets_fit"], dtype=np.float32
            ),
            "coefficient_targets_tune": np.asarray(
                archive["coefficient_targets_tune"], dtype=np.float32
            ),
            "perts_fit": np.asarray(archive["perts_fit"]),
            "perts_tune": np.asarray(archive["perts_tune"]),
        }


@build(config=ResponseTargetBaseFromBundleConfig)
def response_target_base_from_bundle(
    context: StageContext[ResponseTargetBaseFromBundleConfig],
) -> None:
    """Publish the unrotated no-hold response-target base from a bundle."""
    arrays, metadata = _extract_response_target_base_from_bundle(
        context.inputs["response_target_bundle"],
        context.inputs["response_target_bundle_metadata"],
    )
    write_npz_compressed_atomic(context.outputs["response_target_base"], arrays)
    context.outputs["response_target_base_metadata"].write_bytes(metadata)


def _extract_response_target_base_from_bundle(
    response_target_bundle: Path,
    response_target_bundle_metadata: Path,
) -> tuple[dict[str, np.ndarray], bytes]:
    """Load base arrays and embedded base metadata from one response bundle."""
    base_keys = (
        "response_gene_ids",
        "perts_fit",
        "perts_tune",
        "perts_hold",
        "matched_delta_fit",
        "matched_delta_tune",
        "gene_shift_fit",
        "gene_shift_tune",
        "coefficient_targets_fit",
        "coefficient_targets_tune",
        "control_coefficients_fit",
        "control_coefficients_tune",
        "response_decoder",
    )
    with np.load(response_target_bundle, allow_pickle=False) as archive:
        missing = tuple(key for key in base_keys if key not in archive)
        if missing:
            raise ValueError(f"response target bundle lacks base keys: {missing}")
        arrays = {key: np.asarray(archive[key]) for key in base_keys}
    metadata = json.loads(response_target_bundle_metadata.read_text(encoding="utf-8"))
    base_metadata_payload = metadata.get("base_metadata")
    if not isinstance(base_metadata_payload, dict):
        raise ValueError("response target bundle metadata lacks base_metadata")
    base_metadata = ResponseTargetBaseMetadata.model_validate(base_metadata_payload)
    training_digests = _array_digests(arrays)
    base_metadata = base_metadata.model_copy(
        update={
            "base_id": _bundle_id(
                training_digests,
                base_metadata.scoring_array_sha256,
                base_metadata.source_artifacts,
            ),
            "training_array_sha256": training_digests,
        }
    )
    return arrays, base_metadata.model_dump_json().encode("utf-8")
