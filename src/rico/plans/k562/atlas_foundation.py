"""Connect the pinned K562 source to its canonical atlas build stages."""

from viper.authoring import download, experiment, replicate, stage, variant
from viper.http import CustomHttpDraft, HttpRequestSpec, HttpRetrievalPolicy
from viper.outputs import StageOutputs, output

from rico.artifact_loaders.path_file import load as load_path
from rico.config import (
    Aria2Config,
    CellQcConfig,
    RawAtlasInspectionConfig,
    SlimAtlasConfig,
)
from rico.http import ARIA2_EXECUTABLE, transfer_with_aria2
from rico.stages.k562.atlas import inspect_atlas_source, select_cells, slim_atlas

K562_GWPS_ARTICLE_URL = (
    "https://plus.figshare.com/articles/dataset/"
    "_Mapping_information-rich_genotype-phenotype_landscapes_with_genome-scale_"
    "Perturb-seq_Replogle_et_al_2022_processed_Perturb-seq_datasets/20029387"
)
K562_GWPS_FIGSHARE_MD5 = "4f1122ce1c7f13299a68df6459a266d3"
K562_GWPS_REQUEST = HttpRequestSpec.model_validate(
    {
        "url": "https://ndownloader.figshare.com/files/35773219",
        "version": "figshare-file-35773219",
        "expected_body_sha256": (
            "3e5a63a9e892b21029bb55fca4e12517a49aad7af6c14133ca63d12cf68c6cee"
        ),
        "expected_body_bytes": 10_661_879_995,
    }
)

K562_GWPS_POLICY = HttpRetrievalPolicy(
    allowed_schemes=frozenset({"https"}),
    allowed_hosts=frozenset({"ndownloader.figshare.com", "s3-eu-west-1.amazonaws.com"}),
    allowed_ports=frozenset({443}),
    accepted_statuses=frozenset({200}),
    max_redirects=2,
    max_body_bytes=10_661_879_995,
    timeout_seconds=21_600,
)


def declare_atlas_download():
    """Declare the verified retrieval of the pinned raw K562 atlas."""
    raw_atlas = output(
        path="K562_essential_raw_singlecell_01.h5ad",
        loader=load_path,
        data_role="training",
    )
    return download(
        stage_id="download_k562_gwps",
        inputs={"raw_atlas": K562_GWPS_REQUEST},
        outputs=StageOutputs.model_validate({"raw_atlas": raw_atlas}),
        policy=K562_GWPS_POLICY,
        http=CustomHttpDraft(
            implementation=transfer_with_aria2,
            config=Aria2Config(),
            executables=(ARIA2_EXECUTABLE,),
        ),
    )


def declare_atlas_pipeline():
    """Declare pinned acquisition, one QC mask, and one canonical slim atlas."""
    acquisition = declare_atlas_download()
    quality_control = stage(
        select_cells,
        stage_id="select_cells",
        config=CellQcConfig(),
        inputs={"raw_atlas": acquisition.outputs["raw_atlas"]},
        outputs=StageOutputs.model_validate(
            {
                "cell_qc": output(
                    path="cell_qc.json",
                    loader=load_path,
                    data_role="training",
                )
            }
        ),
    )
    slim = stage(
        slim_atlas,
        stage_id="build_slim_atlas",
        config=SlimAtlasConfig(),
        inputs={
            "raw_atlas": acquisition.outputs["raw_atlas"],
            "cell_qc": quality_control.outputs["cell_qc"],
        },
        outputs=StageOutputs.model_validate(
            {
                "slim_atlas": output(
                    path="K562_essential_slim_log1p.h5ad",
                    loader=load_path,
                    data_role="training",
                )
            }
        ),
    )
    return {
        "download_k562_gwps": acquisition,
        "select_cells": quality_control,
        "build_slim_atlas": slim,
    }


def declare_atlas_download_pipeline():
    """Declare verified acquisition followed by metadata-only source inspection."""
    acquisition = declare_atlas_download()
    inspection = stage(
        inspect_atlas_source,
        stage_id="inspect_k562_gwps",
        config=RawAtlasInspectionConfig(),
        inputs={"raw_atlas": acquisition.outputs["raw_atlas"]},
        outputs=StageOutputs.model_validate(
            {
                "source_inventory": output(
                    path="raw_atlas_inventory.json",
                    loader=load_path,
                    data_role="validation",
                )
            }
        ),
    )
    return {
        "download_k562_gwps": acquisition,
        "inspect_k562_gwps": inspection,
    }


def declare_atlas_download_experiment():
    """Declare verified source retrieval and metadata-only inspection."""
    stages = declare_atlas_download_pipeline()
    inspection = stages["inspect_k562_gwps"]
    return experiment(
        experiment_id="k562_atlas_source",
        variants=(
            variant(
                "figshare_35773219",
                stages=stages,
                estimator=inspection.outputs["source_inventory"],
            ),
        ),
        replicates=(replicate(seed=0),),
    )


def declare_atlas_experiment():
    """Declare the executable raw-source-to-slim-atlas VIPER experiment."""
    stages = declare_atlas_pipeline()
    slim = stages["build_slim_atlas"]
    return experiment(
        experiment_id="k562_atlas_foundation",
        variants=(
            variant(
                "canonical",
                stages=stages,
                estimator=slim.outputs["slim_atlas"],
            ),
        ),
        replicates=(replicate(seed=0),),
    )
