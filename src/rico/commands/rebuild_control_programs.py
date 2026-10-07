"""Connect existing control residualization and bank fitting to source reconstruction."""

from __future__ import annotations

import json
from pathlib import Path

from viper import execution
from viper.artifacts import StageArtifactRef
from viper.authoring import experiment, plan, replicate, run_artifact, stage, variant
from viper.benchmark import RunArtifactDraft
from viper.outputs import StageOutputs
from viper.runtime import CUDAComputeSpec

from rico.commands.prior_source import build_environment
from rico.config import ControlProgramBankConfig
from rico.plans.mil import artifact
from rico.repository import git_source_environment
from rico.stages.control_programs import control_program_bank, control_residuals


def execute(root: Path, source_inputs: Path) -> Path:
    """Build the bank from foundation references and return its native references."""
    payload = json.loads(source_inputs.read_bytes())
    sources = {
        name: RunArtifactDraft.model_validate(value) for name, value in payload.items()
    }
    residuals = stage(
        control_residuals,
        stage_id="build_control_residuals",
        inputs={"slim_atlas": sources["slim_atlas"], "panel": sources["panel"]},
        outputs=StageOutputs(
            residuals=artifact("control/residuals.npz", "training"),
            metadata=artifact("control/residuals.json", "training"),
        ),
        input_roots="download",
        reuse="verified",
    )
    bank = stage(
        control_program_bank,
        stage_id="build_control_program_bank",
        config=ControlProgramBankConfig(),
        inputs={
            "residuals": residuals.outputs["residuals"],
            "metadata": residuals.outputs["metadata"],
            "panel": sources["panel"],
        },
        outputs=StageOutputs(
            control_program_bank=artifact("control/bank.npz", "training"),
            control_program_bank_metadata=artifact("control/bank.json", "training"),
        ),
        input_roots="download",
        reuse="verified",
    )
    study = experiment(
        experiment_id="model_control_program_source_rebuild",
        variants=(
            variant(
                "canonical",
                stages=(residuals, bank),
                estimator=bank.outputs["control_program_bank"],
            ),
        ),
        replicates=(replicate(seed=9),),
    )
    source, env = build_environment(root)
    env = env.model_copy(
        update={"compute": CUDAComputeSpec(model="NVIDIA L4", count=1)}
    )
    with git_source_environment(source):
        result = execution.run(
            plan(experiment=study, source=source, env=env), repository_root=root
        )
    if result.status != "succeeded":
        raise RuntimeError(f"Control program reconstruction failed: {result.path}")
    outputs = {"raw_atlas": sources["raw_atlas"].model_dump(mode="json")}
    for name in ("control_program_bank", "control_program_bank_metadata"):
        outputs[name] = run_artifact(
            result.reference,
            StageArtifactRef(stage_id="build_control_program_bank", artifact_name=name),
            path=f"inputs/control_programs/{name}",
            data_role="training",
        ).model_dump(mode="json")
    destination = result.path.parent / "source_inputs.json"
    destination.write_text(json.dumps(outputs, indent=2) + "\n")
    return destination
