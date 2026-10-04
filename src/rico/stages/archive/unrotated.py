"""Expose unrotated query construction as VIPER Build stages."""

from __future__ import annotations

from viper.stages import StageContext, build

from rico.config import (
    Cluster64DescriptorConfig,
    PpiSvdDescriptorRefinementConfig,
    UnrotatedDescriptorConfig,
)
from rico.domain.graph_svd_impute import (
    refine_hold_svd_with_ppi,
    write_refined_cluster64_descriptors,
)
from rico.domain.unrotated import (
    build_cluster64_descriptors,
    build_unrotated_descriptors,
    write_cluster64_descriptors,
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
        expected_cluster_dimensions=context.config.cluster_dimensions,
        expected_dimensions=context.config.dimensions,
    )
    write_cluster64_descriptors(
        context.outputs["cluster64_descriptors"],
        context.outputs["cluster64_descriptors_metadata"],
        result,
    )


@build(config=PpiSvdDescriptorRefinementConfig)
def ppi_svd_refined_cluster64_descriptors(
    context: StageContext[PpiSvdDescriptorRefinementConfig],
) -> None:
    """Refine the hold response-SVD descriptor block with PPI-only smoothing."""
    result = refine_hold_svd_with_ppi(
        cluster64_descriptors_path=context.inputs["cluster64_descriptors"],
        family64_path=context.inputs["family64"],
        gene_catalog_path=context.inputs["gene_catalog"],
        ppi_spectral_path=context.inputs["ppi_spectral"],
        response_svd_start=context.config.response_svd_start,
        response_svd_end=context.config.response_svd_end,
        neighbor_count=context.config.neighbor_count,
        alpha=context.config.alpha,
        ppi_power=context.config.ppi_power,
        steps=context.config.steps,
        expected_dimensions=context.config.expected_dimensions,
    )
    write_refined_cluster64_descriptors(
        context.outputs["refined_cluster64_descriptors"],
        context.outputs["refined_cluster64_descriptors_metadata"],
        result,
    )
