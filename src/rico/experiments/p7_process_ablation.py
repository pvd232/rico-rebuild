"""Three matched native P7 process variants; execute one arm per verified GPU worker."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Literal, cast

from viper.artifacts import artifact
from viper.authoring import experiment, replicate, stage, variant
from viper.outputs import output
from viper.roles import DataRole

from rico.commands.compute import GPU, run_study
from rico.domain.mil.process_inputs import BANK_FILES
from rico.plans.mil import declare_training_pipeline
from rico.plans.model_inputs import read_references, write_references
from rico.stages.mil.config import MILTrainConfig
from rico.stages.mil.process_replay import replay_p7_selection

Arm = Literal["grouped", "identity", "causal"]
ARMS = ("grouped", "identity", "causal")


def arm_config(arm: Arm) -> MILTrainConfig:
    """Freeze the common TUNE-only stopping/selection policy before opening HOLD."""
    if arm not in ARMS:
        raise ValueError("Unknown P7 process arm")
    return MILTrainConfig(
        seed=123465,
        program_fields=6,
        program_routing="fixed",
        process_representation="grouped" if arm == "grouped" else "identity",
        propagation_depth=2 if arm == "causal" else 0,
        propagation_alpha=0.5,
        predictor_passes=32,
        minimum_passes=8,
        plateau_patience=5,
    )


def train_arm(root: Path, arm: Arm, model_inputs: Path, graph_sha256: str) -> Path:
    """Resolve FIT/TUNE only; leave the HOLD pointer and payload inaccessible to training."""
    refs = read_references(root / model_inputs)
    inputs = {
        name: artifact(refs[name], root=root) for name in (*BANK_FILES, "manifest")
    }
    if any(value.data_role != DataRole.TUNE for value in inputs.values()):
        raise ValueError("Expected prepared FIT/TUNE artifacts")
    manifest = json.loads(inputs["manifest"].read_bytes())
    if manifest["source_sha256"]["process"] != graph_sha256:
        raise ValueError("Prepared process graph differs from declared experiment")
    config = arm_config(arm)
    stages, training, _ = declare_training_pipeline(inputs, config)
    replay = stage(
        replay_p7_selection,
        stage_id="replay_selected_p7",
        inputs={
            **{k: inputs[k] for k in ("response_data", "manifest", "tune_truth")},
            "model": training.outputs["model"],
            "selection_predictions": training.outputs["selection_predictions"],
        },
        outputs={
            "hold_predictions": output(
                relative_path="hold_predictions.npz", data_role=DataRole.TEST
            ),
            "tune_diagnostics": output(
                relative_path="tune_diagnostics.json", data_role=DataRole.TUNE
            ),
        },
        file_access="declared",
        reuse="never",
    )
    study = experiment(
        experiment_id=f"p7_process_{arm}",
        variants=(
            variant(arm, stages=(*stages, replay), estimator=training.outputs["model"]),
        ),
        replicates=(replicate(seed=config.seed),),
    )
    result = run_study(root, study, compute=GPU)
    selected = result.path.parent / "selected.json"
    write_references(
        selected,
        {
            "model": artifact(
                result.reference, "model", stage="train_shared_program", root=root
            ).pointer,
            "response_data": refs["response_data"],
            "manifest": refs["manifest"],
            "training_record": result.outputs["training_record"].pointer,
            "hold_predictions": result.outputs["hold_predictions"].pointer,
            "tune_diagnostics": result.outputs["tune_diagnostics"].pointer,
        },
    )
    return selected


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=ARMS)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--model-inputs", type=Path, required=True)
    parser.add_argument("--graph-sha256", required=True)
    args = parser.parse_args()
    if not re.fullmatch("[0-9a-f]{64}", args.graph_sha256):
        parser.error("expected exact prepared process graph SHA-256")
    arm = cast(Arm, args.arm)
    print(
        train_arm(args.root.resolve(), arm, args.model_inputs, args.graph_sha256),
        flush=True,
    )


if __name__ == "__main__":
    main()
