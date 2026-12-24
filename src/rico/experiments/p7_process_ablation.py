"""Explicit learned-G P7 process comparisons with an independent intent preflight."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Literal, Mapping, cast

from viper.artifact_values import Artifact
from viper.artifacts import artifact, artifact_reference
from viper.authoring import experiment, replicate, stage, variant
from viper.outputs import output
from viper.roles import DataRole

from rico.commands.compute import GPU, run_study
from rico.domain.mil.learned_identity import (
    ANNOTATION_SHA,
    AVAILABILITY_SHA,
    G_MSE_SCALE,
    G_WIDTH,
    STRING_SHA,
)
from rico.domain.mil.process_inputs import BANK_FILES
from rico.domain.mil.serialization import file_sha256
from rico.plans.mil import declare_training_pipeline
from rico.plans.model_inputs import read_references, write_references
from rico.stages.mil.config import MILTrainConfig
from rico.stages.mil.process_replay import replay_p7_selection

Arm = Literal["grouped", "identity", "causal"]
ARMS = ("grouped", "identity", "causal")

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
    if arm not in ARMS:
        raise ValueError("Unknown P7 process arm")
    return MILTrainConfig(
        seed=123465,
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


def verify_intent(
    arm: Arm,
    intent: Mapping[str, Any],
    manifest_raw: bytes,
    source_hashes: Mapping[str, str],
    config: MILTrainConfig,
) -> None:
    """Reject changed intent, old encoder/bank, omitted sources and evaluation leakage."""
    expected = expected_intent(arm)
    if intent != expected or config.model_dump(mode="json") != expected["config"]:
        raise ValueError("P7 execution does not match the explicit learned-G intent")
    if hashlib.sha256(manifest_raw).hexdigest() != MANIFEST_SHA:
        raise ValueError("P7 prepared bank manifest differs from the reviewed intent")
    manifest = json.loads(manifest_raw)
    if manifest["source_sha256"]["process"] != GRAPH_SHA or any(
        manifest["files"][k]["sha256"] != v for k, v in BANK_SHA.items()
    ):
        raise ValueError("P7 bank or graph identity differs")
    if (
        any(
            manifest["scope"][k] != n
            for k, n in (("fit", 1703), ("tune", 82), ("hold", 272))
        )
        or manifest["scope"]["hold_outcomes_in_training_inputs"] is not False
    ):
        raise ValueError("P7 split scope differs")
    if dict(source_hashes) != {
        "annotations": ANNOTATION_SHA,
        "string_availability": AVAILABILITY_SHA,
    }:
        raise ValueError("G prior source identity differs")


def preflight(
    root: Path, arm: Arm, model_inputs: Path, intent_path: Path
) -> tuple[dict[str, Artifact], MILTrainConfig]:
    """Resolve and verify one explicit plan before any execution/provisioning callback."""
    intent = json.loads((root / intent_path).read_text())
    config = arm_config(arm)
    if intent != expected_intent(arm):
        raise ValueError("P7 learned-G intent missing or changed")
    refs = read_references(root / model_inputs)
    required = {*BANK_FILES, "manifest", "annotations", "string_availability"}
    if set(refs) != required:
        raise ValueError(
            "G requires exact FIT/TUNE bank and prior pointers, without HOLD"
        )
    inputs = {name: artifact(refs[name], root=root) for name in required}
    # Verify content addresses without fetching multi-GB bank payloads.
    for name, digest in {**BANK_SHA, "manifest": MANIFEST_SHA}.items():
        pointer = inputs[name].pointer
        ref = artifact_reference(pointer.run, pointer.artifact, root=root)
        if ref.sha256 != digest:
            raise ValueError("G bank reference differs: " + name)
    if any(
        inputs[k].data_role != DataRole.TUNE for k in (*BANK_FILES, "manifest")
    ) or any(
        inputs[k].data_role != DataRole.TRAIN
        for k in ("annotations", "string_availability")
    ):
        raise ValueError("G input data roles differ")
    verify_intent(
        arm,
        intent,
        inputs["manifest"].read_bytes(),
        {k: file_sha256(inputs[k]) for k in ("annotations", "string_availability")},
        config,
    )
    return inputs, config


def train_arm(root: Path, arm: Arm, model_inputs: Path, intent_path: Path) -> Path:
    """Execute only after the scientific contract passes independently of Viper."""
    inputs, config = preflight(root, arm, model_inputs, intent_path)
    return run_arm(root, arm, inputs, config)


def run_arm(
    root: Path,
    arm: Arm,
    inputs: dict[str, Artifact],
    config: MILTrainConfig,
    *,
    experiment_id: str | None = None,
) -> Path:
    """Run the verified bank with the declared learned or fixed identity path."""
    stages, training, prepared = declare_training_pipeline(inputs, config)
    replay = stage(
        replay_p7_selection,
        stage_id="replay_selected_p7",
        inputs={
            **{
                k: prepared[k]
                for k in (
                    "response_data",
                    "manifest",
                    "tune_truth",
                    "g_features",
                    "go_membership",
                )
                if k in prepared
            },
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
        experiment_id=experiment_id or f"p7_learned_g_process_{arm}",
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
            "response_data": inputs["response_data"].pointer,
            "manifest": inputs["manifest"].pointer,
            **(
                {
                    "g_features": artifact(
                        result.reference,
                        "features",
                        stage="prepare_learned_g_identity",
                        root=root,
                    ).pointer
                }
                if "g_features" in prepared
                else {}
            ),
            **(
                {"go_membership": inputs["go_membership"].pointer}
                if "go_membership" in inputs
                else {}
            ),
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
    parser.add_argument("--intent", type=Path, required=True)
    parser.add_argument(
        "--preflight",
        action="store_true",
        help="Verify explicit learned-G intent without executing a run",
    )
    args = parser.parse_args()
    arm = cast(Arm, args.arm)
    root = args.root.resolve()
    if args.preflight:
        preflight(root, arm, args.model_inputs, args.intent)
        print("Learned-G intent preflight passed", flush=True)
    else:
        print(train_arm(root, arm, args.model_inputs, args.intent), flush=True)


if __name__ == "__main__":
    main()
