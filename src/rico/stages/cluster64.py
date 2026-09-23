"""Expose the 192D cluster64 descriptor build as a VIPER stage."""

from __future__ import annotations

from viper.stages import StageContext, build

from rico.config import Cluster64DescriptorConfig
from rico.domain.cluster64 import (
    build_cluster64_descriptors,
    write_cluster64_descriptors,
)


@build(config=Cluster64DescriptorConfig)
def cluster64_descriptors(context: StageContext[Cluster64DescriptorConfig]) -> None:
    """Build the cluster-prob + SVD tail + family64 Hopfield query descriptor."""
    result = build_cluster64_descriptors(
        response_targets_path=context.inputs["response_targets"],
        ctrl19_holdout_path=context.inputs["ctrl19_holdout"],
        family64_path=context.inputs["family64"],
        method=context.config.method,
        retrieval_pool=context.config.retrieval_pool,
        knn_k=context.config.knn_k,
        knn_temperature=context.config.knn_temperature,
        cluster64_scale=context.config.cluster64_scale,
        svd64_scale=context.config.svd64_scale,
        family64_scale=context.config.family64_scale,
        ridge_penalty=context.config.ridge_penalty,
        refit_scope=context.config.refit_scope,
        expected_cluster_dimensions=context.config.cluster_dimensions,
        expected_dimensions=context.config.dimensions,
    )
    write_cluster64_descriptors(
        context.outputs["cluster64_descriptors"],
        context.outputs["cluster64_descriptors_metadata"],
        result,
    )
