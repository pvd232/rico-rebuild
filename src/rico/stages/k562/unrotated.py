"""Expose 147D unrotated query construction as one VIPER Build stage."""

from __future__ import annotations

from viper.stages import StageContext, build

from rico.config import UnrotatedDescriptorConfig
from rico.domain.k562.unrotated import (
    build_unrotated_descriptors,
    write_unrotated_descriptors,
)


@build(config=UnrotatedDescriptorConfig)
def unrotated_descriptors(context: StageContext[UnrotatedDescriptorConfig]) -> None:
    """Build the clean 147-dimensional rotation-free Hopfield query descriptor."""
    result = build_unrotated_descriptors(
        response_targets_path=context.inputs["response_targets"],
        core83_path=context.inputs["core83"],
        family64_path=context.inputs["family64"],
        method=context.config.method,
        retrieval_pool=context.config.retrieval_pool,
        knn_k=context.config.knn_k,
        knn_temperature=context.config.knn_temperature,
        family64_scale=context.config.family64_scale,
        ridge_penalty=context.config.ridge_penalty,
    )
    write_unrotated_descriptors(
        context.outputs["unrotated_descriptors"],
        context.outputs["unrotated_descriptors_metadata"],
        result,
    )
