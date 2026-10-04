"""Freeze and validate both complete benchmark graphs without repeating training."""

import json
import os
from pathlib import Path

from viper import execution
from viper.artifacts import StageArtifactRef
from viper.authoring import (
    experiment,
    freeze_run_plan,
    input,
    plan,
    replicate,
    run_artifact,
    variant,
)
from viper.benchmark import RunArtifactDraft
from viper.preflight import preflight_plan
from viper.references import GitFileRef
from viper.repository import read_source
from viper.runtime import CUDAComputeSpec, LocalEnvSpec, observe_python_env

from rico.plans.asymmetric_hopfield import declare_hopfield, hopfield_inputs
from rico.plans.shared_program import declare_evaluation_data, declare_shared_program
from rico.stages.hopfield.config import HopfieldTrainConfig
from rico.stages.shared_program import SharedProgramTrainConfig

root = Path.cwd()
source = read_source(root)
environment = LocalEnvSpec(
    compute=CUDAComputeSpec(model="NVIDIA L4", count=1),
    lockfile=GitFileRef(
        repository=source.repository, commit=source.commit, path="pyproject.toml"
    ),
    python_env=observe_python_env(),
)
base = Path("/home/machina/rico-gene-supervision/inputs/family64_no_corum_all")
local = root / "inputs/mil_current"
local.mkdir(exist_ok=True, parents=True)
for filename in (
    "response_data.pt",
    "dependency.pt",
    "cell_pool.pt",
    "manifest.json",
    "tune_truth.npz",
    "hold_truth.npz",
):
    if not (local / filename).exists():
        os.link(base / filename, local / filename)
annotations = root / "inputs/modern_annotation_sources"
annotations.mkdir(exist_ok=True, parents=True)
for filename in ("gene_catalog.json", "memberships.npz"):
    if not (annotations / filename).exists():
        os.link(
            base.parent / "modern_annotation_sources" / filename, annotations / filename
        )
receipts = {}
for name, directory, seed in (
    ("mil", "inputs/mil_current", 123464),
    ("hopfield", "inputs/hopfield/modern_family64", 123457),
):
    experiment_id = name + "_final_plan_" + source.commit[:8]
    published = declare_evaluation_data(
        input("source", path=directory + "/hold_truth.npz", data_role="benchmark")
    )
    result = execution.run(
        plan(
            experiment=experiment(
                experiment_id=experiment_id + "_truth",
                variants=(
                    variant(
                        "canonical",
                        stages=(published,),
                        estimator=published.outputs["truth"],
                    ),
                ),
                replicates=(replicate(seed=seed),),
            ),
            source=source,
            env=environment,
        ),
        repository_root=root,
    )
    assert result.status == "succeeded"

    def ref(key: str) -> RunArtifactDraft:
        return run_artifact(
            result.reference,
            StageArtifactRef(stage_id="publish_evaluation_data", artifact_name=key),
            path=directory + "/benchmark_" + key + ".npz",
            data_role="benchmark",
        )

    if name == "mil":
        inputs = {
            k: input(k, path=directory + "/" + filename, data_role=role)
            for k, filename, role in (
                ("response_data", "response_data.pt", "training"),
                ("dependency", "dependency.pt", "validation"),
                ("manifest", "manifest.json", "training"),
                ("cell_pool", "cell_pool.pt", "training"),
                ("tune_truth", "tune_truth.npz", "validation"),
            )
        }
        config = SharedProgramTrainConfig(
            **json.loads(
                Path("configs/shared_program_modern_baseline.json").read_text()
            )
        )
        annotation_inputs = {
            k: input(
                k, path="inputs/modern_annotation_sources/" + f, data_role="training"
            )
            for k, f in (
                ("catalog", "gene_catalog.json"),
                ("memberships", "memberships.npz"),
            )
        }
        study, benchmark = declare_shared_program(
            experiment_id,
            inputs,
            ref("split"),
            ref("truth"),
            config,
            annotation_inputs=annotation_inputs,
        )
    else:
        study, benchmark = declare_hopfield(
            experiment_id,
            hopfield_inputs(directory),
            ref("split"),
            ref("truth"),
            config=HopfieldTrainConfig(training_temperature=0.075),
        )
    frozen = freeze_run_plan(
        root,
        plan(experiment=study, source=source, env=environment, benchmark=benchmark),
    )
    spec = next(
        p
        for p in frozen.files
        if p.name == "spec.yaml" and p.parent.name == str(frozen.run.run_id)
    )
    report = preflight_plan(root, spec, plan=frozen.reference)
    receipts[name] = dict(
        ready=report.ready,
        checks=len(report.checks),
        failures=[
            c.model_dump(mode="json") for c in report.checks if c.status == "failure"
        ],
        plan=str(spec.relative_to(root)),
        source=source.commit,
        stages=[s.stage_id for s in frozen.run.stages],
    )
    print("PLAN_CHECK", name, json.dumps(receipts[name]), flush=True)
out = root / "archive/reports/viper_components"
out.mkdir(exist_ok=True, parents=True)
(out / "plan_preflight.json").write_text(json.dumps(receipts, indent=2) + "\n")
assert all(v["ready"] for v in receipts.values())
