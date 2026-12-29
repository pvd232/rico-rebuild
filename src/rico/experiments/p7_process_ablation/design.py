"""Compare three process representations on the same learned-G FIT bank."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Literal

from viper.artifact_values import Artifact
from viper.authoring import (
    ExperimentDraft,
    ExternalInputDraft,
    StageInputDraft,
    experiment,
    factor,
    replicate,
)
from viper.roles import DataRole

from rico.domain.mil.learned_identity import (
    ANNOTATION_SHA,
    AVAILABILITY_SHA,
    G_MSE_SCALE,
    G_WIDTH,
    STRING_SHA,
)
from rico.domain.mil.process_inputs import BANK_FILES
from rico.plans.p7 import process_variant
from rico.stages.mil.config import MILTrainConfig

STUDY = "p7_process_ablation"
SEED = 123465
Arm = Literal["grouped", "identity", "causal"]
ARMS: tuple[Arm, ...] = ("grouped", "identity", "causal")
PROCESS = factor("process", levels=ARMS)
INPUT_ROLES = {
    **{key: DataRole.TUNE for key in (*BANK_FILES, "manifest")},
    "annotations": DataRole.TRAIN,
    "string_availability": DataRole.TRAIN,
}

# Exact source identities from the already verified shared prepared bank.
# The reviewed intent document must state these explicitly. It is not a
# substitute for independent approval to provision a billable worker.
MANIFEST_SHA = "a559ab98998eade81de9e7180dfb0b3d6392944f3421e73c6ed1905781016bf8"
GRAPH_SHA = "2045048d62f430369434b9204a680b5ed5c011fee42f21910e90f45dd99d5f61"
BANK_SHA = {
    "response_data": "98183eb810769c3db433ce7ec647b76b3e211ee14c8462c35c7b462bad6d4e96",
    "dependency": "8b3c6ad5518d937a3a0789a092bb82a3392921eb9beb3747edae147da5d423fa",
    "cell_pool": "f5f75f42c3e950649c6b7b81d0d125206a21b5731d1dadb0dffcb1f43dd9819b",
    "tune_truth": "f30203e556c7fef4f01e24d6635870518f25777e0488d6b72e9d286c7d1b125d",
}


def arm_config(arm: Arm) -> MILTrainConfig:
    """Apply only the representation and signed propagation interventions."""
    if arm not in ARMS:
        raise ValueError("Unknown P7 process arm")
    return MILTrainConfig(
        seed=SEED,
        identity_encoder="learned_g",
        program_fields=6,
        program_routing="fixed",
        process_representation="grouped" if arm == "grouped" else "identity",
        propagation_depth=2 if arm == "causal" else 0,
        propagation_alpha=0.5,
        predictor_passes=32,
        minimum_passes=8,
        plateau_patience=5,
    )


def expected_intent(arm: Arm) -> dict[str, Any]:
    """A separate explicit scientific contract, not inferred from artifact presence."""
    return dict(
        schema_version=1,
        arm=arm,
        architecture="learned_g",
        config=arm_config(arm).model_dump(mode="json"),
        source=dict(
            manifest_sha256=MANIFEST_SHA,
            graph_sha256=GRAPH_SHA,
            bank_sha256=BANK_SHA,
            annotation_sha256=ANNOTATION_SHA,
            string_availability_sha256=AVAILABILITY_SHA,
            corrected_string_sha256=STRING_SHA,
        ),
        axes=dict(
            fit=1703,
            tune=82,
            hold=272,
            genes=5000,
            annotation=6766,
            identity=G_WIDTH,
            string=112,
            missing_string=[168, 2, 5],
            inactive_annotation=403,
        ),
        semantics=dict(
            teacher="fixed_fit_annotation_pca",
            control=False,
            zero_shifts=True,
            student="learned_response_pc_two_step",
            dynamic_masked_proxy=True,
            proxy_neighbors=16,
            proxy_temperature=0.18,
            masked_proxy_weight=0.1,
            reconstruction="learned_direct_head",
            reconstruction_weight=0.1,
            gene_mse_scale=G_MSE_SCALE,
            ppi_graph_messages=False,
            direct_string=True,
            hold_outcomes=False,
            selection="tune_only",
        ),
    )


def declare(inputs: Mapping[str, StageInputDraft]) -> ExperimentDraft:
    """Build all three variants from supplied input bindings without opening them."""
    if set(inputs) != INPUT_ROLES.keys():
        raise ValueError("Expected the seven FIT/TUNE and prior inputs without HOLD")
    for name, value in inputs.items():
        if (
            not isinstance(value, (Artifact, ExternalInputDraft))
            or value.data_role != INPUT_ROLES[name]
        ):
            raise ValueError(f"Unexpected input role for {name}")
    return experiment(
        experiment_id=STUDY,
        factors=(PROCESS,),
        variants=tuple(
            process_variant(arm, inputs, arm_config(arm), levels=(PROCESS.level(arm),))
            for arm in ARMS
        ),
        replicates=(replicate(seed=SEED),),
    )
