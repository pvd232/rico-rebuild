"""Declare source acquisition and exact expansion of the Joung TF Atlas."""

from __future__ import annotations

from pathlib import Path

from viper.authoring import ExperimentDraft, experiment, replicate, stage, variant
from viper.outputs import StageOutputs, output

from rico.artifact_loaders.path_file import load as load_path
from rico.config import GzipDecompressionConfig
from rico.plans.priors.sources import declare_http_source_file
from rico.priors.sources import load_prior_source_catalog
from rico.stages.priors.sources import decompress_gzip_source

JOUNG_H5AD_SHA256 = "fba1a07c2d0e13f062737e1dfcec389c85b4cbb73cbbf1aa2b782078da1516ac"
JOUNG_H5AD_BYTES = 4_940_814_498


def declare_joung_tfatlas_experiment(catalog_path: Path) -> ExperimentDraft:
    """Acquire both published files and reproduce the historical H5AD bytes."""
    catalog = load_prior_source_catalog(catalog_path)
    source = next(item for item in catalog.sources if item.source_id == "joung_tfatlas")
    files = {item.file_id: item for item in source.files}
    atlas_download = declare_http_source_file(source, files["differentiated_h5ad_gzip"])
    supplement_download = declare_http_source_file(source, files["chip_targets"])
    atlas = stage(
        decompress_gzip_source,
        stage_id="decompress_joung_tfatlas",
        config=GzipDecompressionConfig(
            expected_sha256=JOUNG_H5AD_SHA256,
            expected_bytes=JOUNG_H5AD_BYTES,
        ),
        inputs={"compressed_source": atlas_download.outputs["source"]},
        outputs=StageOutputs.model_validate(
            {
                "decompressed_source": output(
                    path="joung_tfatlas/GSE217460_210322_TFAtlas_differentiated.h5ad",
                    loader=load_path,
                    data_role="training",
                )
            }
        ),
    )
    return experiment(
        experiment_id="prior_source_joung_tfatlas",
        variants=(
            variant(
                "canonical",
                stages=(atlas_download, supplement_download, atlas),
                estimator=atlas.outputs["decompressed_source"],
            ),
        ),
        replicates=(replicate(seed=0),),
    )
