"""Declare MIL assembly from retained original-source builds."""

from collections.abc import Mapping

from viper.authoring import StageDraft, StageInputDraft, stage
from viper.outputs import StageOutputs

from rico.plans.mil import artifact
from rico.plans.model_inputs import DATASET_FILES
from rico.stages.mil.sources import source_dataset

SOURCE_FILES = frozenset(
    {
        "partitions",
        "population_responses",
        "response_geometry",
        "control_components",
        "dictionary",
        "family",
        "ppi112",
        "genept",
        "regulatory",
        "signed_edges",
        "unsigned_edges",
        "depmap",
        "process",
        "cell_pool",
        "catalog",
        "memberships",
    }
)


def declare_mil_source_pipeline(inputs: Mapping[str, StageInputDraft]) -> StageDraft:
    """Keep reconstructed tensors and their complete download ancestry in one assembly stage."""
    if set(inputs) != SOURCE_FILES:
        raise ValueError("MIL source assembly input names differ")
    return stage(
        source_dataset,
        stage_id="build_mil_dataset",
        inputs=inputs,
        outputs=StageOutputs(
            **{
                name: artifact("dataset/" + filename, "validation")
                for name, (filename, _) in DATASET_FILES["mil"].items()
                if name != "hold_truth"
            }
        ),
        input_roots="download",
        reuse="verified",
    )
