"""Expose the shared response-target bundle as one VIPER Build stage."""

from viper.stages import StageContext, build

from rico.config import ResponseTargetBundleConfig
from rico.domain.k562.response_targets import (
    build_response_target_base,
    build_response_target_bundle,
    write_response_target_base,
    write_response_target_bundle,
)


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
