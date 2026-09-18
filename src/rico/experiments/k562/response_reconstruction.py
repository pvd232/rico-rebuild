"""Declare the complete K562 response-reconstruction execution graph."""

from viper.authoring import (
    ExperimentDraft,
    StageDraft,
    StageInputDraft,
    download,
    experiment,
    replicate,
    variant,
)
from viper.http import EnvSecretRef, HttpRequestSpec, HttpRetrievalPolicy
from viper.outputs import StageOutputs, output

from rico.artifact_loaders.path_file import load as load_path
from rico.config import ResponseProgramBankConfig
from rico.experiments.k562.control_programs import control_program_stages
from rico.experiments.k562.control_state import control_state_stages
from rico.experiments.k562.response_blocks import response_block_stage
from rico.experiments.k562.response_coordinates import response_coordinate_stage
from rico.experiments.k562.response_programs import response_program_stage
from rico.experiments.k562.response_targets import response_target_base_stage

SPLIT_SOURCE_COMMIT = "86e0bc001e66ff9c4f1774ab2c3b35c9f22b6624"
SPLIT_SOURCE_HOST = "raw.githubusercontent.com"
SPLIT_SOURCE_CREDENTIAL = EnvSecretRef.model_validate(
    {
        "variable": "GITHUB_TOKEN",
        "header": "authorization",
        "prefix": "Bearer ",
        "authorized_origins": [
            {"scheme": "https", "host": SPLIT_SOURCE_HOST, "port": 443}
        ],
    }
)
SPLIT_REQUEST = HttpRequestSpec.model_validate(
    {
        "url": (
            f"https://{SPLIT_SOURCE_HOST}/pvd232/MANTRA/"
            f"{SPLIT_SOURCE_COMMIT}/data/contracts/surfaces/gears/5k/"
            "split_contract.json"
        ),
        "version": f"MANTRA-{SPLIT_SOURCE_COMMIT}",
        "expected_body_sha256": (
            "3428e2a5b29bc9a7299cd1334e6acb260dbfb95a09bd79b6ea34d233c250949c"
        ),
        "expected_body_bytes": 27_192,
        "credentials": SPLIT_SOURCE_CREDENTIAL,
    }
)
SPLIT_POLICY = HttpRetrievalPolicy(
    allowed_schemes=frozenset({"https"}),
    allowed_hosts=frozenset({"raw.githubusercontent.com"}),
    allowed_ports=frozenset({443}),
    accepted_statuses=frozenset({200}),
    max_redirects=0,
    max_body_bytes=27_192,
    timeout_seconds=60,
)


def declare_perturbation_split_download() -> StageDraft:
    """Declare the pinned fit, tune, and hold perturbation partition."""
    return download(
        stage_id="download_perturbation_splits",
        inputs={"perturbation_splits": SPLIT_REQUEST},
        outputs=StageOutputs.model_validate(
            {
                "perturbation_splits": output(
                    path="splits/perturbation_splits.json",
                    loader=load_path,
                    data_role="training",
                )
            }
        ),
        policy=SPLIT_POLICY,
    )


def declare_perturbation_split_source_experiment() -> ExperimentDraft:
    """Acquire the private MANTRA perturbation split once."""
    splits = declare_perturbation_split_download()
    return experiment(
        experiment_id="k562_perturbation_split_source",
        variants=(
            variant(
                "canonical",
                stages=(splits,),
                estimator=splits.outputs["perturbation_splits"],
            ),
        ),
        replicates=(replicate(seed=0),),
    )


def declare_response_reconstruction_experiment(
    *,
    slim_atlas: StageInputDraft,
    control_program_panel: StageInputDraft,
    response_program_panel: StageInputDraft,
    perturbation_splits: StageInputDraft,
    control_program_bank: StageInputDraft | None = None,
    control_program_bank_metadata: StageInputDraft | None = None,
) -> ExperimentDraft:
    """Connect response reconstruction through the no-hold target base."""
    if (control_program_bank is None) != (control_program_bank_metadata is None):
        raise ValueError("control-program bank inputs must be supplied together")
    if control_program_bank is None or control_program_bank_metadata is None:
        programs = control_program_stages(
            slim_atlas=slim_atlas,
            control_program_panel=control_program_panel,
        )
        control_bank = programs["build_control_program_bank"]
        bank = control_bank.outputs["control_program_bank"]
        bank_metadata = control_bank.outputs["control_program_bank_metadata"]
    else:
        programs = {}
        bank = control_program_bank
        bank_metadata = control_program_bank_metadata
    control_state = control_state_stages(
        slim_atlas=slim_atlas,
        control_program_bank=bank,
        control_program_bank_metadata=bank_metadata,
        response_program_panel=response_program_panel,
        perturbation_splits=perturbation_splits,
    )
    projection = control_state["build_control_state_projection"]
    matched = control_state["build_matched_control_residuals"]
    response_bank = response_program_stage(
        stage_id="build_response_program_bank",
        config=ResponseProgramBankConfig(),
        matched_control_residuals=matched.outputs["matched_control_residuals"],
        matched_control_residuals_metadata=matched.outputs[
            "matched_control_residuals_metadata"
        ],
        response_program_panel=response_program_panel,
    )
    coordinates = response_coordinate_stage(
        matched_control_residuals=matched.outputs["matched_control_residuals"],
        matched_control_residual_cells=matched.outputs[
            "matched_control_residual_cells"
        ],
        matched_control_residuals_metadata=matched.outputs[
            "matched_control_residuals_metadata"
        ],
        response_program_bank=response_bank.outputs["response_program_bank"],
        response_program_bank_metadata=response_bank.outputs[
            "response_program_bank_metadata"
        ],
    )
    block_definitions = response_block_stage(
        response_program_bank=response_bank.outputs["response_program_bank"],
        response_program_bank_metadata=response_bank.outputs[
            "response_program_bank_metadata"
        ],
    )
    target_base = response_target_base_stage(
        slim_atlas=slim_atlas,
        control_program_panel=control_program_panel,
        response_program_panel=response_program_panel,
        control_program_bank=bank,
        control_program_bank_metadata=bank_metadata,
        control_state=projection.outputs["control_state"],
        control_state_metadata=projection.outputs["control_state_metadata"],
        matched_control_residuals=matched.outputs["matched_control_residuals"],
        matched_control_residuals_metadata=matched.outputs[
            "matched_control_residuals_metadata"
        ],
        response_program_bank=response_bank.outputs["response_program_bank"],
        response_program_bank_metadata=response_bank.outputs[
            "response_program_bank_metadata"
        ],
        response_coordinates=coordinates.outputs["response_coordinates"],
        response_coordinates_metadata=coordinates.outputs[
            "response_coordinates_metadata"
        ],
        response_block_definitions=block_definitions.outputs[
            "response_block_definitions"
        ],
        response_block_definitions_metadata=block_definitions.outputs[
            "response_block_definitions_metadata"
        ],
        perturbation_splits=perturbation_splits,
    )
    stages = {
        **programs,
        **control_state,
        "build_response_program_bank": response_bank,
        "build_response_coordinates": coordinates,
        "build_response_block_definitions": block_definitions,
        "build_response_target_base": target_base,
    }
    experiment_id = (
        "k562_response_reconstruction_from_verified_sources"
        if programs
        else "k562_response_reconstruction_from_control_bank"
    )
    return experiment(
        experiment_id=experiment_id,
        variants=(
            variant(
                "canonical",
                stages=stages,
                estimator=target_base.outputs["response_target_base"],
            ),
        ),
        replicates=(replicate(seed=0),),
    )
