"""Declare the pinned GEARS download and distinct K562 gene-panel builds."""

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
from viper.http import (
    CustomHttpDraft,
    EnvSecretRef,
    HttpRequestSpec,
    HttpRetrievalPolicy,
)
from viper.outputs import output
from viper.roles import DataRole

from rico.config import (
    Aria2Config,
    ImmediateEarlyGeneConfig,
)
from rico.domain.gene_panels import CORE_IMMEDIATE_EARLY_GENES, ImmediateEarlyGeneSet
from rico.hashing import ordered_strings_sha256
from rico.http import ARIA2_EXECUTABLE, transfer_with_aria2
from rico.plans.atlas_foundation import CELL_LINES
from rico.stages.gene_panels import (
    ControlPanelInputs,
    PanelInputs,
    control_program_panel,
    gene_panels,
    immediate_early_genes,
    response_program_panel,
)
from rico.types import CellLine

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
        relative_path="replogle_k562_essential.zip",
        data_role=DataRole.TRAIN,
    )
    return download(
        stage_id="download_gears_k562",
        inputs={"gears_archive": GEARS_K562_REQUEST},
        outputs={"gears_archive": archive},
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
        outputs={
            "source": output(
                relative_path=(
                    "sources/mantra/"
                    f"{IEG_SOURCE_CONFIG.source_commit}/"
                    f"{IEG_SOURCE_CONFIG.source_path}"
                ),
                data_role=DataRole.TRAIN,
            )
        },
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
        outputs={
            "immediate_early_genes": output(
                relative_path="immediate_early_genes.json",
                data_role=DataRole.TRAIN,
            )
        },
        input_roots="download",
    )
    return source, parsed


def declare_gene_panel_build_pipeline(
    *,
    raw_atlas: StageInputDraft,
    cell_qc: StageInputDraft,
    gears_archive: StageInputDraft,
    immediate_early_genes: StageInputDraft | ImmediateEarlyGeneSet,
) -> dict[str, StageDraft]:
    """Build both gene panels from completed source-acquisition artifacts."""
    inputs: dict[str, StageInputDraft] = {
        "raw_atlas": raw_atlas,
        "cell_qc": cell_qc,
        "gears_archive": gears_archive,
    }
    exclusions = None
    if isinstance(immediate_early_genes, ImmediateEarlyGeneSet):
        exclusions = immediate_early_genes
    else:
        inputs["immediate_early_genes"] = immediate_early_genes
    panels = stage(
        gene_panels,
        stage_id="build_gene_panels",
        config=PanelInputs(
            source_archive_sha256=GEARS_K562_ARCHIVE_SHA256, exclusions=exclusions
        ),
        inputs=inputs,
        outputs={
            "control_program_panel": output(
                relative_path="control_program_gene_panel.json",
                data_role=DataRole.TRAIN,
            ),
            "response_program_panel": output(
                relative_path="response_program_gene_panel.json",
                data_role=DataRole.TRAIN,
            ),
        },
        input_roots="download",
    )
    return {"build_gene_panels": panels}


def core_exclusions() -> ImmediateEarlyGeneSet:
    """Identify the twelve immediate-early genes excluded from the control panel."""
    return ImmediateEarlyGeneSet(
        symbols=CORE_IMMEDIATE_EARLY_GENES,
        symbols_sha256=ordered_strings_sha256(CORE_IMMEDIATE_EARLY_GENES),
        source_repository="https://github.com/pvd232/bami.git",
        source_commit="c75e01006ffbee2110b04f7bb823a5e0d60c15e4",
        source_path="config/immediate_early_genes.json",
        source_sha256="bad8747ab6090c13eaa53175b4f43c0260d4131a2363123067696634895398bc",
        source_bytes=216,
    )


def declare_gene_panel_pipeline(
    *,
    raw_atlas: StageInputDraft,
    cell_qc: StageInputDraft,
    use_bami_exclusions: bool = False,
) -> dict[str, StageDraft]:
    """Declare official GEARS acquisition followed by both K562 panel builds."""
    acquisition = declare_gears_download()
    if use_bami_exclusions:
        exclusions = core_exclusions()
        return {
            "download_gears_k562": acquisition,
            **declare_gene_panel_build_pipeline(
                raw_atlas=raw_atlas,
                cell_qc=cell_qc,
                gears_archive=acquisition.outputs["gears_archive"],
                immediate_early_genes=exclusions,
            ),
        }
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
    raw_atlas: StageInputDraft,
    cell_qc: StageInputDraft,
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
    raw_atlas: StageInputDraft,
    cell_qc: StageInputDraft,
    gears_archive: StageInputDraft,
    immediate_early_genes: StageInputDraft,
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


def declare_control_panel(
    *,
    raw_atlas: StageInputDraft,
    cell_qc: StageInputDraft,
    immediate_early_genes: StageInputDraft | ImmediateEarlyGeneSet,
) -> StageDraft:
    """Declare the existing control ranking with a source-bound exclusion list."""
    inputs = {"raw_atlas": raw_atlas, "cell_qc": cell_qc}
    exclusions = None
    if isinstance(immediate_early_genes, ImmediateEarlyGeneSet):
        exclusions = immediate_early_genes
    else:
        inputs["immediate_early_genes"] = immediate_early_genes
    return stage(
        control_program_panel,
        stage_id="build_control_program_panel",
        config=ControlPanelInputs(exclusions=exclusions),
        inputs=inputs,
        outputs={
            "control_program_panel": output(
                relative_path="control_program_gene_panel.json",
                data_role=DataRole.TRAIN,
            )
        },
        input_roots="download",
    )


def declare_control_program_panel_experiment(
    *,
    raw_atlas: StageInputDraft,
    cell_qc: StageInputDraft,
    cell_line: CellLine = "k562",
    use_bami_exclusions: bool = False,
) -> ExperimentDraft:
    """Declare control-cell Seurat v3 ranking for a selected atlas."""
    if use_bami_exclusions:
        panel = declare_control_panel(
            raw_atlas=raw_atlas,
            cell_qc=cell_qc,
            immediate_early_genes=core_exclusions(),
        )
        stages = (panel,)
    else:
        ieg_source, ieg = declare_immediate_early_gene_build()
        panel = declare_control_panel(
            raw_atlas=raw_atlas,
            cell_qc=cell_qc,
            immediate_early_genes=ieg.outputs["immediate_early_genes"],
        )
        stages = (ieg_source, ieg, panel)
    return experiment(
        experiment_id=f"{cell_line}_control_program_panel",
        variants=(
            variant(
                "canonical",
                stages=stages,
                estimator=panel.outputs["control_program_panel"],
            ),
        ),
        replicates=(replicate(seed=0),),
    )


def declare_response_panel(
    *,
    raw_atlas: StageInputDraft,
    control_program_panel: StageInputDraft,
    gears_archive: StageInputDraft | None = None,
    recovered_axis: StageInputDraft | None = None,
    cell_line: CellLine = "k562",
) -> StageDraft:
    """Join the reference response axis to a selected atlas and its existing control panel."""
    if (gears_archive is None) == (recovered_axis is None):
        raise ValueError(
            "declare exactly one GEARS archive or recovered reference axis"
        )
    inputs = {"raw_atlas": raw_atlas, "control_program_panel": control_program_panel}
    if recovered_axis is not None:
        inputs["recovered_axis"] = recovered_axis
    elif gears_archive is not None:
        inputs["gears_archive"] = gears_archive
    return stage(
        response_program_panel,
        stage_id="build_response_program_panel",
        config=PanelInputs(
            source_archive_sha256=GEARS_K562_ARCHIVE_SHA256,
            expected_intersection_sha256=CELL_LINES[
                cell_line
            ].response_intersection_sha256,
            exclusions=core_exclusions(),
        ),
        inputs=inputs,
        outputs={
            "response_program_panel": output(
                relative_path="response_program_gene_panel.json",
                data_role=DataRole.TRAIN,
            ),
        },
        input_roots="any" if recovered_axis is not None else "download",
    )
