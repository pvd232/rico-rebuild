"""Connect workspace stages to typed output declarations."""

from mantra_rebuild.artifact_loaders.bytes_file import load as load_bytes
from mantra_rebuild.artifact_loaders.path_file import load as load_path
from mantra_rebuild.artifact_loaders.resume_state import load as load_resume_state
from mantra_rebuild.config import (
    Aria2Config,
    CellQcConfig,
    SlimAtlasConfig,
    TrainConfig,
)
from mantra_rebuild.http import ARIA2_EXECUTABLE, transfer_with_aria2
from mantra_rebuild.stages.atlas import select_cells, slim_atlas
from mantra_rebuild.stages.train import train, training_loss
from viper.authoring import download, experiment, input, replicate, stage, variant
from viper.config import MetricConfig
from viper.http import CustomHttpDraft, HttpRequestSpec, HttpRetrievalPolicy
from viper.metrics import measure, min
from viper.outputs import StageOutputs, TrainOutputs, output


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


def declare_atlas_pipeline():
    """Declare pinned acquisition, one QC mask, and one canonical slim atlas."""
    raw_atlas = output(
        path="K562_essential_raw_singlecell_01.h5ad",
        loader=load_path,
        data_role="training",
    )
    acquisition = download(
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


def declare_training():
    """Declare the example training stage and its required outputs."""
    loss = measure(training_loss, config=MetricConfig())
    return stage(
        train,
        config=TrainConfig(),
        inputs=(input("dataset", path="inputs/train.csv", data_role="training"),),
        outputs=TrainOutputs(
            model=output(
                path="model.bin",
                loader=load_bytes,
                data_role="training",
            ),
            resume_state=output(
                path="resume_state.pt",
                loader=load_resume_state,
                data_role="training",
            ),
        ),
        metrics=(loss,),
        objective=min(loss),
    )
