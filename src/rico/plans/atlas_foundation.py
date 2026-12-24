"""Connect a pinned cell-line source to the canonical atlas build stages."""

from __future__ import annotations

from viper.authoring import (
    ExperimentDraft,
    StageDraft,
    StageInputDraft,
    download,
    experiment,
    replicate,
    stage,
    variant,
)
from viper.http import CustomHttpDraft, HttpRequestSpec, HttpRetrievalPolicy
from viper.outputs import output
from viper.roles import DataRole

from rico.config import Aria2Config, CellLineConfig, CellQcConfig, SlimAtlasConfig
from rico.http import ARIA2_EXECUTABLE, transfer_with_aria2
from rico.stages.atlas import select_cells, slim_atlas
from rico.types import CellLine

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


RPE1_REQUEST = HttpRequestSpec.model_validate(
    {
        "url": "https://ndownloader.figshare.com/files/35775606",
        "version": "figshare-article-20029387-v1-file-35775606",
        "expected_body_sha256": (
            "9b05ef1f81526216fa008d677e9e0d03dce9a2f7a95499a4fb81e505e9d88ef1"
        ),
        "expected_body_bytes": 8_700_873_216,
    }
)
CELL_LINES: dict[CellLine, CellLineConfig] = {
    "k562": CellLineConfig(
        cell_line="k562",
        atlas_stage_id="download_k562_gwps",
        atlas_filename="K562_essential_raw_singlecell_01.h5ad",
        atlas_request=K562_GWPS_REQUEST,
        atlas_policy=K562_GWPS_POLICY,
        slim_atlas=SlimAtlasConfig(),
    ),
    "rpe1": CellLineConfig(
        cell_line="rpe1",
        atlas_stage_id="download_rpe1_atlas",
        atlas_filename="rpe1_raw_singlecell_01.h5ad",
        atlas_request=RPE1_REQUEST,
        response_intersection_sha256="3eb06e490a48693d2a161aa654ba777f4b41fb1b8a8792dd17d9f8a699bde217",
        atlas_policy=K562_GWPS_POLICY.model_copy(
            update={"max_body_bytes": 8_700_873_216}
        ),
        slim_atlas=SlimAtlasConfig(
            obs_fields=(*SlimAtlasConfig().obs_fields, "gem_group"),
        ),
    ),
}


def declare_atlas_download(cell_line: CellLine = "k562") -> StageDraft:
    """Declare the verified retrieval of the selected raw atlas."""
    source = CELL_LINES[cell_line]
    raw_atlas = output(relative_path=source.atlas_filename, data_role=DataRole.TRAIN)
    return download(
        stage_id=source.atlas_stage_id,
        inputs={"raw_atlas": source.atlas_request},
        outputs={"raw_atlas": raw_atlas},
        policy=source.atlas_policy,
        http=CustomHttpDraft(
            implementation=transfer_with_aria2,
            config=Aria2Config(),
            executables=(ARIA2_EXECUTABLE,),
        ),
    )


def declare_atlas_build_pipeline(
    raw_atlas: StageInputDraft,
    *,
    cell_line: CellLine = "k562",
) -> dict[str, StageDraft]:
    """Declare one QC mask and one canonical slim atlas from verified raw bytes."""
    quality_control = stage(
        select_cells,
        stage_id="select_cells",
        config=CellQcConfig(),
        inputs={"raw_atlas": raw_atlas},
        outputs={
            "cell_qc": output(
                relative_path="cell_qc.json",
                data_role=DataRole.TRAIN,
            )
        },
        input_roots="download",
    )
    slim = _declare_slim_atlas_stage(
        raw_atlas=raw_atlas,
        cell_qc=quality_control.outputs["cell_qc"],
        cell_line=cell_line,
    )
    return {
        "select_cells": quality_control,
        "build_slim_atlas": slim,
    }


def _declare_slim_atlas_stage(
    *,
    raw_atlas: StageInputDraft,
    cell_qc: StageInputDraft,
    cell_line: CellLine = "k562",
) -> StageDraft:
    """Build the canonical slim atlas from one already-selected cell set."""
    return stage(
        slim_atlas,
        stage_id="build_slim_atlas",
        config=CELL_LINES[cell_line].slim_atlas,
        inputs={
            "raw_atlas": raw_atlas,
            "cell_qc": cell_qc,
        },
        outputs={
            "slim_atlas": output(
                relative_path=f"{cell_line.upper()}_essential_slim_log1p.h5ad",
                data_role=DataRole.TRAIN,
            )
        },
        input_roots="download",
    )


def declare_atlas_pipeline(cell_line: CellLine = "k562") -> dict[str, StageDraft]:
    """Declare pinned acquisition, one QC mask, and one canonical slim atlas."""
    acquisition = declare_atlas_download(cell_line)
    return {
        CELL_LINES[cell_line].atlas_stage_id: acquisition,
        **declare_atlas_build_pipeline(
            acquisition.outputs["raw_atlas"], cell_line=cell_line
        ),
    }


def declare_atlas_download_experiment(
    cell_line: CellLine = "k562",
) -> ExperimentDraft:
    """Declare a download-only run whose result is the verified raw atlas."""
    acquisition = declare_atlas_download(cell_line)
    path = CELL_LINES[cell_line].atlas_request.url.path
    if not path:
        raise ValueError("The atlas request must identify a publisher file")
    file_id = path.rsplit("/", 1)[-1]
    return experiment(
        experiment_id=f"{cell_line}_atlas_download",
        variants=(
            variant(
                f"figshare_{file_id}",
                stages=(acquisition,),
                estimator=acquisition.outputs["raw_atlas"],
            ),
        ),
        replicates=(replicate(seed=0),),
    )


def declare_atlas_experiment(cell_line: CellLine = "k562") -> ExperimentDraft:
    """Declare the executable raw-source-to-slim-atlas VIPER experiment."""
    stages = declare_atlas_pipeline(cell_line)
    slim = stages["build_slim_atlas"]
    return experiment(
        experiment_id=f"{cell_line}_atlas_foundation",
        variants=(
            variant(
                "canonical",
                stages=stages,
                estimator=slim.outputs["slim_atlas"],
            ),
        ),
        replicates=(replicate(seed=0),),
    )


def declare_atlas_build_experiment(
    raw_atlas: StageInputDraft, *, cell_line: CellLine = "k562"
) -> ExperimentDraft:
    """Declare the QC and slim build from one completed acquisition run."""
    stages = declare_atlas_build_pipeline(raw_atlas, cell_line=cell_line)
    slim = stages["build_slim_atlas"]
    return experiment(
        experiment_id=f"{cell_line}_atlas_slim_build",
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
    raw_atlas: StageInputDraft,
    cell_qc: StageInputDraft,
    cell_line: CellLine = "k562",
) -> ExperimentDraft:
    """Materialize the canonical slim atlas from an accepted QC artifact."""
    slim = _declare_slim_atlas_stage(
        raw_atlas=raw_atlas, cell_qc=cell_qc, cell_line=cell_line
    )
    return experiment(
        experiment_id=f"{cell_line}_atlas_slim_materialization",
        variants=(
            variant(
                "canonical",
                stages=(slim,),
                estimator=slim.outputs["slim_atlas"],
            ),
        ),
        replicates=(replicate(seed=0),),
    )
