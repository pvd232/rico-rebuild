"""Authenticate P7 inputs and export verified run pointers for the CPU scorer."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any, cast

from viper.artifact_values import Artifact
from viper.artifacts import artifact, artifact_reference
from viper.authoring import experiment, replicate
from viper.execution.results import RunExecutionResult

from rico.commands.compute import GPU, run_experiment
from rico.domain.mil.learned_identity import ANNOTATION_SHA, AVAILABILITY_SHA
from rico.domain.mil.serialization import file_sha256
from rico.experiments.p7_process_ablation.design import (
    ARMS,
    BANK_SHA,
    GRAPH_SHA,
    INPUT_ROLES,
    MANIFEST_SHA,
    STUDY,
    Arm,
    arm_config,
    declare,
    expected_intent,
)
from rico.plans.model_inputs import read_references, write_references
from rico.plans.p7 import process_variant
from rico.stages.mil.config import MILTrainConfig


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
            manifest["scope"][k] != expected["axes"][k] for k in ("fit", "tune", "hold")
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
    if set(refs) != INPUT_ROLES.keys():
        raise ValueError(
            "G requires exact FIT/TUNE bank and prior pointers, without HOLD"
        )
    inputs = {name: artifact(refs[name], root=root) for name in INPUT_ROLES}
    # Verify content addresses without fetching multi-GB bank payloads.
    for name, digest in {**BANK_SHA, "manifest": MANIFEST_SHA}.items():
        pointer = inputs[name].pointer
        ref = artifact_reference(pointer.run, pointer.artifact, root=root)
        if ref.sha256 != digest:
            raise ValueError("G bank reference differs: " + name)
    if any(inputs[k].data_role != role for k, role in INPUT_ROLES.items()):
        raise ValueError("G input data roles differ")
    verify_intent(
        arm,
        intent,
        inputs["manifest"].read_bytes(),
        {k: file_sha256(inputs[k]) for k in ("annotations", "string_availability")},
        config,
    )
    return inputs, config


def resolve_inputs(root: Path, model_inputs: Path) -> dict[str, Artifact]:
    """Check every reviewed arm against one authenticated bank before expansion."""
    folder = root / "experiments" / STUDY / "intent"
    reference, *others = ARMS
    for arm in others:
        if json.loads((folder / f"{arm}.json").read_text()) != expected_intent(arm):
            raise ValueError(f"Unexpected learned-G intent for {arm}")
    inputs, _ = preflight(root, reference, model_inputs, folder / f"{reference}.json")
    return inputs


def export_selection(
    root: Path, inputs: dict[str, Artifact], result: RunExecutionResult
) -> Path:
    """Hand the scorer the selected estimator and original immutable source pointers."""
    selected = result.path.parent / "selected.json"
    pointers = {
        name: inputs[name].pointer
        for name in ("response_data", "manifest", "go_membership", "g_features")
        if name in inputs
    }
    pointers["model"] = result.output.pointer
    if "annotations" in inputs:
        pointers["g_features"] = artifact(
            result.reference,
            "features",
            stage="prepare_learned_g_identity",
            root=root,
        ).pointer
    for name in ("training_record", "hold_predictions", "tune_diagnostics"):
        pointers[name] = result.outputs[name].pointer
    write_references(selected, pointers)
    return selected


def train_arm(root: Path, arm: Arm, model_inputs: Path, intent_path: Path) -> Path:
    """Keep the original CLI selecting one variant of the complete declaration."""
    inputs, _ = preflight(root, arm, model_inputs, intent_path)
    (result,) = run_experiment(root, declare(inputs), compute=GPU, variants=(arm,))
    return export_selection(root, inputs, result)


def run_arm(
    root: Path,
    arm: Arm,
    inputs: dict[str, Artifact],
    config: MILTrainConfig,
    *,
    experiment_id: str,
) -> Path:
    """Preserve the separate study IDs and input populations of legacy P7 callers."""
    study = experiment(
        experiment_id=experiment_id,
        variants=(process_variant(arm, inputs, config),),
        replicates=(replicate(seed=config.seed),),
    )
    (result,) = run_experiment(root, study, compute=GPU)
    return export_selection(root, inputs, result)


def legacy_main() -> None:
    """Preserve the original P7 flags for existing worker launch scripts."""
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
