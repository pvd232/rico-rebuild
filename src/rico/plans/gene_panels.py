"""Declare the pinned GEARS download and distinct K562 gene-panel builds."""

from __future__ import annotations

from viper.authoring import (
    ExperimentDraft,
    StageDraft,
    StageDraftOutputRef,
    StageInputDraft,
    download,
    experiment,
    replicate,
    stage,
    variant,
)
from viper.benchmark import RunArtifactDraft
from viper.http import (
    CustomHttpDraft,
    EnvSecretRef,
    HttpRequestSpec,
    HttpRetrievalPolicy,
)
from viper.outputs import StageOutputs, output

from rico.artifact_loaders.path_file import load as load_path
from rico.config import (
    Aria2Config,
    ControlProgramPanelConfig,
    GenePanelConfig,
    ImmediateEarlyGeneConfig,
)
from rico.http import ARIA2_EXECUTABLE, transfer_with_aria2
from rico.stages.gene_panels import (
    control_program_panel,
    gene_panels,
    immediate_early_genes,
)

GEARS_K562_DATAFILE_URL = "https://dataverse.harvard.edu/api/access/datafile/7458695"
GEARS_K562_ARCHIVE_MD5 = "84eed779531de88f83d3eb16a773a261"
GEARS_K562_ARCHIVE_SHA256 = (
    "e769c89aa876061fdb3ac02a8de274f19a741a4f95decf14a52fd621d1eea319"
)
GEARS_K562_REQUEST = HttpRequestSpec.model_validate(
    {
        "url": GEARS_K562_DATAFILE_URL,
        "version": "harvard-dataverse-file-7458695",
        "expected_body_sha256": GEARS_K562_ARCHIVE_SHA256,
        "expected_body_bytes": 669_703_049,
    }
)
GEARS_K562_POLICY = HttpRetrievalPolicy(
    allowed_schemes=frozenset({"https"}),
    allowed_hosts=frozenset(
        {"dataverse.harvard.edu", "dvn-cloud-iqss.s3.amazonaws.com"}
    ),
    allowed_ports=frozenset({443}),
    accepted_statuses=frozenset({200}),
    max_redirects=1,
    max_body_bytes=669_703_049,
    timeout_seconds=3_600,
)
IEG_SOURCE_CONFIG = ImmediateEarlyGeneConfig()
IEG_SOURCE_HOST = "raw.githubusercontent.com"
IEG_SOURCE_URL = (
    f"https://{IEG_SOURCE_HOST}/pvd232/MANTRA/"
    f"{IEG_SOURCE_CONFIG.source_commit}/{IEG_SOURCE_CONFIG.source_path}"
)
IEG_SOURCE_CREDENTIAL = EnvSecretRef.model_validate(
    {
        "variable": "GITHUB_TOKEN",
        "header": "authorization",
        "prefix": "Bearer ",
        "authorized_origins": [
            {"scheme": "https", "host": IEG_SOURCE_HOST, "port": 443}
        ],
    }
)


def declare_gears_download() -> StageDraft:
    """Declare verified retrieval of the official GEARS K562 benchmark."""
    archive = output(
        path="replogle_k562_essential.zip",
        loader=load_path,
        data_role="training",
    )
    return download(
        stage_id="download_gears_k562",
        inputs={"gears_archive": GEARS_K562_REQUEST},
        outputs=StageOutputs.model_validate({"gears_archive": archive}),
        policy=GEARS_K562_POLICY,
        http=CustomHttpDraft(
            implementation=transfer_with_aria2,
            config=Aria2Config(connections=8),
            executables=(ARIA2_EXECUTABLE,),
        ),
    )


def declare_immediate_early_gene_build() -> tuple[StageDraft, StageDraft]:
    """Declare authenticated MANTRA-source retrieval and IEG schema validation."""
    source = download(
        stage_id="download_immediate_early_gene_source",
        inputs={
            "source": HttpRequestSpec.model_validate(
                {
                    "url": IEG_SOURCE_URL,
                    "version": f"MANTRA-{IEG_SOURCE_CONFIG.source_commit}",
                    "expected_body_sha256": (IEG_SOURCE_CONFIG.expected_source_sha256),
                    "expected_body_bytes": IEG_SOURCE_CONFIG.expected_source_bytes,
                    "credentials": IEG_SOURCE_CREDENTIAL,
                }
            )
        },
        outputs=StageOutputs.model_validate(
            {
                "source": output(
                    path=(
                        "sources/mantra/"
                        f"{IEG_SOURCE_CONFIG.source_commit}/"
                        f"{IEG_SOURCE_CONFIG.source_path}"
                    ),
                    loader=load_path,
                    data_role="training",
                )
            }
        ),
        policy=HttpRetrievalPolicy(
            allowed_schemes=frozenset({"https"}),
            allowed_hosts=frozenset({IEG_SOURCE_HOST}),
            allowed_ports=frozenset({443}),
            accepted_statuses=frozenset({200}),
            max_redirects=0,
            max_body_bytes=IEG_SOURCE_CONFIG.expected_source_bytes,
            timeout_seconds=60,
        ),
    )
    parsed = stage(
        immediate_early_genes,
        stage_id="build_immediate_early_gene_set",
        config=IEG_SOURCE_CONFIG,
        inputs={"source": source.outputs["source"]},
        outputs=StageOutputs.model_validate(
            {
                "immediate_early_genes": output(
                    path="immediate_early_genes.json",
                    loader=load_path,
                    data_role="training",
                )
            }
        ),
        input_roots="download",
    )
    return source, parsed


def declare_gene_panel_build_pipeline(
    *,
    raw_atlas: StageInputDraft,
    cell_qc: StageInputDraft,
    gears_archive: RunArtifactDraft | StageDraftOutputRef,
    immediate_early_genes: RunArtifactDraft | StageDraftOutputRef,
) -> dict[str, StageDraft]:
    """Build both gene panels from completed source-acquisition artifacts."""
    panels = stage(
        gene_panels,
        stage_id="build_gene_panels",
        config=GenePanelConfig(source_archive_sha256=GEARS_K562_ARCHIVE_SHA256),
        inputs={
            "raw_atlas": raw_atlas,
            "cell_qc": cell_qc,
            "gears_archive": gears_archive,
            "immediate_early_genes": immediate_early_genes,
        },
        outputs=StageOutputs.model_validate(
            {
                "control_program_panel": output(
                    path="control_program_gene_panel.json",
                    loader=load_path,
                    data_role="training",
                ),
                "response_program_panel": output(
                    path="response_program_gene_panel.json",
                    loader=load_path,
                    data_role="training",
                ),
            }
        ),
        input_roots="download",
    )
    return {"build_gene_panels": panels}


def declare_gene_panel_pipeline(
    *,
    raw_atlas: StageInputDraft,
    cell_qc: StageInputDraft,
) -> dict[str, StageDraft]:
    """Declare official GEARS acquisition followed by both K562 panel builds."""
    acquisition = declare_gears_download()
    ieg_source, ieg = declare_immediate_early_gene_build()
    return {
        "download_gears_k562": acquisition,
        "download_immediate_early_gene_source": ieg_source,
        "build_immediate_early_gene_set": ieg,
        **declare_gene_panel_build_pipeline(
            raw_atlas=raw_atlas,
            cell_qc=cell_qc,
            gears_archive=acquisition.outputs["gears_archive"],
            immediate_early_genes=ieg.outputs["immediate_early_genes"],
        ),
    }


def declare_gears_download_experiment() -> ExperimentDraft:
    """Declare a download-only run whose result is the verified GEARS archive."""
    acquisition = declare_gears_download()
    return experiment(
        experiment_id="k562_gears_source_acquisition",
        variants=(
            variant(
                "harvard_dataverse_7458695",
                stages=(acquisition,),
                estimator=acquisition.outputs["gears_archive"],
            ),
        ),
        replicates=(replicate(seed=0),),
    )


def declare_immediate_early_gene_experiment() -> ExperimentDraft:
    """Acquire and validate the private MANTRA IEG source once."""
    source, parsed = declare_immediate_early_gene_build()
    return experiment(
        experiment_id="k562_immediate_early_gene_source",
        variants=(
            variant(
                "canonical",
                stages=(source, parsed),
                estimator=parsed.outputs["immediate_early_genes"],
            ),
        ),
        replicates=(replicate(seed=0),),
    )


def declare_gene_panel_experiment(
    *,
    raw_atlas: RunArtifactDraft,
    cell_qc: RunArtifactDraft,
) -> ExperimentDraft:
    """Declare the executable official-source-to-two-panel VIPER experiment."""
    stages = declare_gene_panel_pipeline(raw_atlas=raw_atlas, cell_qc=cell_qc)
    panels = stages["build_gene_panels"]
    return experiment(
        experiment_id="k562_gene_panels",
        variants=(
            variant(
                "canonical",
                stages=stages,
                estimator=panels.outputs["response_program_panel"],
            ),
        ),
        replicates=(replicate(seed=0),),
    )


def declare_gene_panel_build_experiment(
    *,
    raw_atlas: RunArtifactDraft,
    cell_qc: RunArtifactDraft,
    gears_archive: RunArtifactDraft,
    immediate_early_genes: RunArtifactDraft,
) -> ExperimentDraft:
    """Declare both panel builds from completed source-acquisition runs."""
    stages = declare_gene_panel_build_pipeline(
        raw_atlas=raw_atlas,
        cell_qc=cell_qc,
        gears_archive=gears_archive,
        immediate_early_genes=immediate_early_genes,
    )
    panels = stages["build_gene_panels"]
    return experiment(
        experiment_id="k562_gene_panel_build_from_verified_sources",
        variants=(
            variant(
                "canonical",
                stages=stages,
                estimator=panels.outputs["response_program_panel"],
            ),
        ),
        replicates=(replicate(seed=0),),
    )


def declare_control_program_panel_experiment(
    *,
    raw_atlas: RunArtifactDraft,
    cell_qc: RunArtifactDraft,
) -> ExperimentDraft:
    """Declare IEG provenance followed by control-cell Seurat v3 ranking."""
    ieg_source, ieg = declare_immediate_early_gene_build()
    panel = stage(
        control_program_panel,
        stage_id="build_control_program_panel",
        config=ControlProgramPanelConfig(),
        inputs={
            "raw_atlas": raw_atlas,
            "cell_qc": cell_qc,
            "immediate_early_genes": ieg.outputs["immediate_early_genes"],
        },
        outputs=StageOutputs.model_validate(
            {
                "control_program_panel": output(
                    path="control_program_gene_panel.json",
                    loader=load_path,
                    data_role="training",
                )
            }
        ),
        input_roots="download",
    )
    return experiment(
        experiment_id="k562_control_program_panel",
        variants=(
            variant(
                "canonical",
                stages=(ieg_source, ieg, panel),
                estimator=panel.outputs["control_program_panel"],
            ),
        ),
        replicates=(replicate(seed=0),),
    )
