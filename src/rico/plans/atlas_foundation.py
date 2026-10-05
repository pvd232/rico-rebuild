"""Connect the pinned K562 source to its canonical atlas build stages."""

from __future__ import annotations

from viper.authoring import (
    ExperimentDraft,
    StageDraft,
    StageDraftOutputRef,
    download,
    experiment,
    replicate,
    stage,
    variant,
)
from viper.benchmark import RunArtifactDraft
from viper.http import CustomHttpDraft, HttpRequestSpec, HttpRetrievalPolicy
from viper.outputs import StageOutputs, output

from rico.artifact_loaders.path_file import load as load_path
from rico.config import Aria2Config, CellQcConfig, SlimAtlasConfig
from rico.http import ARIA2_EXECUTABLE, transfer_with_aria2
from rico.stages.atlas import select_cells, slim_atlas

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


def declare_atlas_download() -> StageDraft:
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


def declare_atlas_build_pipeline(
    raw_atlas: RunArtifactDraft | StageDraftOutputRef,
) -> dict[str, StageDraft]:
    """Declare one QC mask and one canonical slim atlas from verified raw bytes."""
    quality_control = stage(
        select_cells,
        stage_id="select_cells",
        config=CellQcConfig(),
        inputs={"raw_atlas": raw_atlas},
        outputs=StageOutputs.model_validate(
            {
                "cell_qc": output(
                    path="cell_qc.json",
                    loader=load_path,
                    data_role="training",
                )
            }
        ),
        input_roots="download",
    )
    slim = _declare_slim_atlas_stage(
        raw_atlas=raw_atlas,
        cell_qc=quality_control.outputs["cell_qc"],
    )
    return {
        "select_cells": quality_control,
        "build_slim_atlas": slim,
    }


def _declare_slim_atlas_stage(
    *,
    raw_atlas: RunArtifactDraft | StageDraftOutputRef,
    cell_qc: RunArtifactDraft | StageDraftOutputRef,
) -> StageDraft:
    """Build the canonical slim atlas from one already-selected cell set."""
    return stage(
        slim_atlas,
        stage_id="build_slim_atlas",
        config=SlimAtlasConfig(),
        inputs={
            "raw_atlas": raw_atlas,
            "cell_qc": cell_qc,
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
        input_roots="download",
    )


def declare_atlas_pipeline() -> dict[str, StageDraft]:
    """Declare pinned acquisition, one QC mask, and one canonical slim atlas."""
    acquisition = declare_atlas_download()
    return {
        "download_k562_gwps": acquisition,
        **declare_atlas_build_pipeline(acquisition.outputs["raw_atlas"]),
    }


def declare_atlas_download_experiment() -> ExperimentDraft:
    """Declare a download-only run whose result is the verified raw atlas."""
    acquisition = declare_atlas_download()
    return experiment(
        experiment_id="k562_atlas_download",
        variants=(
            variant(
                "figshare_35773219",
                stages=(acquisition,),
                estimator=acquisition.outputs["raw_atlas"],
            ),
        ),
        replicates=(replicate(seed=0),),
    )


def declare_atlas_experiment() -> ExperimentDraft:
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


def declare_atlas_build_experiment(raw_atlas: RunArtifactDraft) -> ExperimentDraft:
    """Declare the QC and slim build from one completed acquisition run."""
    stages = declare_atlas_build_pipeline(raw_atlas)
    slim = stages["build_slim_atlas"]
    return experiment(
        experiment_id="k562_atlas_slim_build",
        variants=(
            variant(
                "canonical",
                stages=stages,
                estimator=slim.outputs["slim_atlas"],
            ),
        ),
        replicates=(replicate(seed=0),),
    )


def declare_slim_atlas_materialization_experiment(
    *,
    raw_atlas: RunArtifactDraft,
    cell_qc: RunArtifactDraft,
) -> ExperimentDraft:
    """Materialize the canonical slim atlas from an accepted QC artifact."""
    slim = _declare_slim_atlas_stage(raw_atlas=raw_atlas, cell_qc=cell_qc)
    return experiment(
        experiment_id="k562_atlas_slim_materialization",
        variants=(
            variant(
                "canonical",
                stages=(slim,),
                estimator=slim.outputs["slim_atlas"],
            ),
        ),
        replicates=(replicate(seed=0),),
    )
