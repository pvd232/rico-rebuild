from __future__ import annotations

from pathlib import Path

import yaml
from viper.authoring import input as viper_input

from rico.commands.run_ctrl19_substitution_hopfield import (
    _variant_from_benchmark,
    load_baseline_family64,
)
from rico.domain.ctrl19_holdout import Ctrl19HoldoutConfig
from rico.experiments.ctrl19_holdout import declare_ctrl19_holdout_experiment


def test_ctrl19_experiment_accepts_explicit_experiment_id() -> None:
    experiment = declare_ctrl19_holdout_experiment(
        control_state=viper_input(
            "control_state",
            path="inputs/control_state/control_state.npz",
            data_role="training",
        ),
        perturbation_splits=viper_input(
            "perturbation_splits",
            path="inputs/splits/perturbation_splits.json",
            data_role="training",
        ),
        family64=viper_input(
            "family64",
            path="inputs/hopfield/family64.npz",
            data_role="training",
        ),
        config=Ctrl19HoldoutConfig(device="cpu"),
        experiment_id="k562_control_state_holdout_ctrl19_substitution",
    )

    assert experiment.experiment_id == "k562_control_state_holdout_ctrl19_substitution"


def test_variant_from_benchmark_uses_benchmark_yaml_value() -> None:
    benchmark = {
        "benchmark_id": "cluster64_hopfield",
        "variant_id": "cluster64_reported_sota_lockdown",
    }

    assert _variant_from_benchmark(benchmark) == "cluster64_reported_sota_lockdown"


def test_load_baseline_family64_reads_stored_pointer_from_benchmark() -> None:
    root = Path.cwd()
    benchmark_yaml = root / (
        "benchmarks/cluster64_hopfield/runs/k562_cluster64_hopfield_v8/"
        "cluster64_reported_sota_lockdown/01M312TY65NTZ3TRFATG84ZV7T/"
        "benchmark.yaml"
    )

    family64 = load_baseline_family64(root, benchmark_yaml)

    assert family64.artifact.stage_id == "build_multiplex_family64"
    assert family64.artifact.artifact_name == "prior"
    assert family64.path == "inputs/hopfield/family64.npz"

    stage_spec = yaml.safe_load(
        (
            root / "experiments/k562_cluster64_hopfield_v8/runs/"
            "cluster64_reported_sota_lockdown/01M312TY65NTZ3TRFATG84ZV7T/"
            "stages/build_cluster64_descriptors/spec.yaml"
        ).read_text(encoding="utf-8")
    )
    pointer = stage_spec["inputs"]["family64"]["pointer"]
    assert family64.run.sha256 == (
        "c0aca636160f72f919d259ce42320e8185d2f92d7d04a16b1f883dbe8e0fd647"
    )
    assert (
        pointer["sha256"]
        == "f84431f297a43083b0e42f86f201e967fcf3be7cfb141cab9387f0fd234e4844"
    )
