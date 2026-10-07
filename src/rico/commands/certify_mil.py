"""Certify frozen MIL input bytes, native training, and independent evaluation.

Original-source reconstruction remains recorded separately. This command downloads
the retained prepared bundle instead of repeating completed OT and prior fits.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
from pydantic import BaseModel, ConfigDict, Field
from viper import execution
from viper.artifacts import StageArtifactRef
from viper.authoring import (
    ExperimentDraft,
    download,
    experiment,
    plan,
    replicate,
    run_artifact,
    variant,
)
from viper.benchmark import RunArtifactDraft
from viper.http import HttpRequestSpec, HttpRetrievalPolicy
from viper.outputs import StageOutputs, output

from rico.artifact_loaders.path_file import load as load_file
from rico.commands.prior_source import build_environment
from rico.commands.publish_mil_benchmark import execute as publish_mil
from rico.domain.mil.serialization import file_sha256
from rico.metrics.pearson import pearson_delta_torch
from rico.plans.model_inputs import DATASET_FILES
from rico.priors.sources import PrimitiveSourceFile
from rico.repository import git_source_environment
from rico.stages.mil.config import MILTrainConfig


class FrozenMILBundle(BaseModel):
    """Bind downloadable prepared files to one already selected checkpoint."""

    model_config = ConfigDict(extra="forbid")
    schema_version: Literal[1] = Field(description="Frozen prepared-bundle format.")
    model_id: str = Field(description="Model identity selected before certification.")
    checkpoint_sha256: str = Field(
        pattern=r"^[0-9a-f]{64}$",
        description="Digest of the selected direct-execution checkpoint.",
    )
    original_source_records: tuple[str, ...] = Field(
        description="Retained original-source reconstruction records, not recertified here."
    )
    files: dict[str, PrimitiveSourceFile] = Field(
        description="Exact prepared and benchmark files acquired by native downloads."
    )


def declare_bundle(bundle: FrozenMILBundle, experiment_id: str) -> ExperimentDraft:
    """Declare hash-checked downloads with validation and benchmark roles separate."""
    expected = set(DATASET_FILES["mil"]) | {"benchmark_split", "benchmark_truth"}
    if set(bundle.files) != expected:
        raise ValueError("Frozen MIL bundle file names differ")
    stages = []
    for name, file in bundle.files.items():
        url = file.request.url
        if (
            file.request.method != "GET"
            or url is None
            or url.scheme != "https"
            or url.host != "storage.googleapis.com"
            or file.request.credentials is None
            or file.file_id != name
        ):
            raise ValueError("Expected authenticated GCS bundle file: " + name)
        role = "validation" if name in DATASET_FILES["mil"] else "benchmark"
        stages.append(
            download(
                stage_id="download_mil_" + name,
                inputs={
                    "source": HttpRequestSpec(
                        url=url,
                        version=bundle.model_id,
                        expected_body_sha256=file.sha256,
                        expected_body_bytes=file.bytes,
                        credentials=file.request.credentials,
                    )
                },
                outputs=StageOutputs.model_validate(
                    {
                        "source": output(
                            path=name + "/" + file.filename,
                            loader=load_file,
                            data_role=role,
                        )
                    }
                ),
                policy=HttpRetrievalPolicy(
                    allowed_schemes=frozenset({"https"}),
                    allowed_hosts=frozenset({"storage.googleapis.com"}),
                    allowed_ports=frozenset({443}),
                    max_redirects=0,
                    max_body_bytes=file.bytes,
                    timeout_seconds=21_600,
                ),
            )
        )
    return experiment(
        experiment_id=experiment_id,
        variants=(
            variant(
                "frozen",
                stages=tuple(stages),
                estimator=stages[0].outputs["source"],
            ),
        ),
        replicates=(replicate(seed=123464),),
    )


def acquire(root: Path, bundle: FrozenMILBundle, experiment_id: str) -> Path:
    """Retain native input references before starting any model training."""
    source, environment = build_environment(root)
    with git_source_environment(source):
        result = execution.run(
            plan(
                experiment=declare_bundle(bundle, experiment_id),
                source=source,
                env=environment,
            ),
            repository_root=root,
        )
    if result.status != "succeeded":
        raise RuntimeError(f"Frozen bundle acquisition failed: {result.path}")
    references: dict[str, RunArtifactDraft] = {}
    for name, file in bundle.files.items():
        role = "validation" if name in DATASET_FILES["mil"] else "benchmark"
        references[name] = run_artifact(
            result.reference,
            StageArtifactRef(stage_id="download_mil_" + name, artifact_name="source"),
            path="inputs/mil/" + name + "/" + file.filename,
            data_role=role,
        )
    destination = result.path.parent / "model_inputs.json"
    write(
        destination,
        {name: ref.model_dump(mode="json") for name, ref in references.items()},
    )
    return destination


def compare_predictions(expected: Path, actual: Path) -> dict[str, Any]:
    """Require exact saved predictions, targets, and every retained named axis."""
    with (
        np.load(expected, allow_pickle=False) as reference,
        np.load(actual, allow_pickle=False) as candidate,
    ):
        keys = ["prediction", "target"] + [
            name for name in ("perts", "genes") if name in reference.files
        ]
        for key in keys:
            np.testing.assert_array_equal(reference[key], candidate[key])
        score = pearson_delta_torch(
            candidate["prediction"], candidate["target"], device="cpu"
        )
    return {
        "exact": True,
        "checked_arrays": keys,
        "pearson_delta": score,
        "reference_sha256": file_sha256(expected),
        "candidate_sha256": file_sha256(actual),
    }


def write(path: Path, value: object) -> None:
    """Save each completed operation before starting the next one."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n")


def main() -> None:
    """Acquire the frozen bundle, train once, compare, and independently confirm."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--reference-root", type=Path, required=True)
    parser.add_argument(
        "--experiment-id", default="mil_string112_certification_20261006"
    )
    parser.add_argument("--candidate", type=Path)
    parser.add_argument("--inputs", type=Path)
    args = parser.parse_args()
    root = Path.cwd().resolve()
    torch.set_num_threads(4)
    bundle = FrozenMILBundle.model_validate_json(args.bundle.read_bytes())
    model = json.loads((root / "models/direct_mil.json").read_bytes())
    if (
        bundle.model_id != model["model_id"]
        or bundle.checkpoint_sha256 != model["selected_checkpoint"]["sha256"]
    ):
        raise ValueError("Bundle does not identify the frozen MIL checkpoint")
    out = root / "experiments" / args.experiment_id
    write(out / "bundle.json", bundle.model_dump(mode="json"))
    candidate = args.candidate
    if candidate is None:
        inputs = args.inputs or acquire(root, bundle, args.experiment_id + "_inputs")
        write(out / "acquisition.json", {"model_inputs": str(inputs)})
        config = json.loads((root / model["configuration"]).read_bytes())["mil_config"]
        result = publish_mil(
            root,
            args.experiment_id,
            confirm=False,
            train_config=MILTrainConfig.model_validate(config),
            model_inputs=inputs,
        )
        write(out / "candidate.json", result)
        candidate = Path(str(result["candidate"]))
    run = (root / candidate).parent
    predictions = {
        "tune": run
        / "artifacts/train_shared_program/selection_predictions/training/tune_predictions.npz",
        "hold": run
        / "artifacts/evaluate_response/predictions/evaluation/predictions.npz",
    }
    replay = {}
    for split, actual in predictions.items():
        reference = args.reference_root / model[split + "_predictions"]["path"]
        if file_sha256(reference) != model[split + "_predictions"]["sha256"]:
            raise ValueError("Saved reference predictions changed: " + split)
        replay[split] = compare_predictions(reference, actual)
        write(out / "candidate_comparison.json", replay)
        print("EXACT_COMPARISON", split, replay[split]["pearson_delta"], flush=True)
    confirmation = execution.benchmark(
        root,
        root / candidate,
        root / "benchmarks" / (args.experiment_id + ".spec.yaml"),
    )
    report = {
        "status": confirmation.status,
        "independently_verified": confirmation.status == "verified",
        "candidate": str(candidate),
        "confirmation": str(confirmation.path.relative_to(root)),
        "reference_checkpoint_sha256": bundle.checkpoint_sha256,
        "comparison": replay,
        "scope": "Frozen prepared-input downloads, native MIL training, exact saved-array comparison and independent HOLD evaluation; original-source reconstruction retained separately.",
    }
    write(out / "verification.json", report)
    print("VIPER_CERTIFICATION", json.dumps(report), flush=True)
    if confirmation.status != "verified":
        raise RuntimeError("Viper confirmation failed; completed candidate retained")


if __name__ == "__main__":
    main()
