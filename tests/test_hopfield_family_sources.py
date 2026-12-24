"""Require split-aware Hopfield preparation from native download outputs."""

import pytest
from viper.authoring import ComputationDraft, input
from viper.roles import DataRole

from rico.plans.asymmetric_hopfield import (
    declare_hopfield_training,
    declare_prepared_hopfield_training,
)
from rico.plans.model_inputs import DATASET_FILES
from rico.stages.hopfield.config import HopfieldTrainConfig


def _inputs():
    """Use local names to inspect graph wiring without opening the archived runs."""
    return {
        name: input(name, path=f"inputs/{filename}", data_role=DataRole.TUNE)
        for name, filename in DATASET_FILES["hopfield"].items()
    }


def test_split_is_required_input():
    """Require a declared perturbation partition for every family source."""
    inputs = _inputs()
    del inputs["split"]
    with pytest.raises(ValueError, match="split"):
        declare_hopfield_training(inputs)


def test_current_graph_applies_split_before_training():
    """Align Family before bank assembly and keep every consumer download-rooted."""
    stages, _, _, _ = declare_hopfield_training(_inputs())
    names = [s.stage_id for s in stages]
    assert (
        names.index("select_family")
        < names.index("hopfield_inputs")
        < names.index("train_hopfield")
    )
    assert not {"fit_hopfield_family", "export_mil_family", "replace_family"} & set(
        names
    )
    for stage in stages:
        assert isinstance(stage.spec, ComputationDraft)
        assert stage.spec.input_roots == "download"


def test_prepared_training_retains_keys_teacher_and_calibration() -> None:
    """Use the supplied FIT fits directly and keep their download ancestry."""
    inputs = {
        name: input(name, path=f"inputs/{name}", data_role=DataRole.TUNE)
        for name in (
            "fit_data",
            "queries",
            "validation",
            "keys",
            "teacher",
            "calibration",
        )
    }
    stages, training, memory, encoded = declare_prepared_hopfield_training(
        inputs, config=HopfieldTrainConfig(seed=123458)
    )
    assert [s.stage_id for s in stages] == [
        "train_hopfield",
        "donor_memory",
        "encode_queries",
    ]
    assert training.spec.inputs == inputs
    assert memory.spec.inputs["keys"] == inputs["keys"]
    assert encoded.spec.inputs["queries"] == inputs["queries"]
    for declared in stages:
        assert isinstance(declared.spec, ComputationDraft)
        assert declared.spec.input_roots == "download"
    del inputs["calibration"]
    with pytest.raises(ValueError, match="Prepared Hopfield input names"):
        declare_prepared_hopfield_training(inputs, config=HopfieldTrainConfig())


def test_transfer_selects_explicit_frozen_query_stage() -> None:
    from rico.stages.hopfield.family import TransferQueryConfig

    stages, training, _, _ = declare_hopfield_training(
        _inputs(),
        transfer=TransferQueryConfig(
            source_cell_line="k562", target_cell_line="rpe1", representation="graph_on"
        ),
        recovered_axis=True,
    )
    assert stages[0].stage_id == "select_transfer_family"
    assert training.stage_id == "train_hopfield"
    for stage in stages:
        assert isinstance(stage.spec, ComputationDraft)
        assert stage.spec.input_roots == "any"
    assert "select_family" not in {stage.stage_id for stage in stages}


def test_transfer_plan_does_not_declare_hold_scoring() -> None:
    from rico.plans.hopfield_transfer import declare_transfer_fit

    inputs = {
        name: input(name, path=f"inputs/{name}", data_role=DataRole.TUNE)
        for name in (
            "population_responses",
            "partitions",
            "dictionary",
            "family",
            "catalog",
        )
    }
    study = declare_transfer_fit(
        inputs,
        experiment_id="rpe1_transfer_fixture",
        representation="graph_on",
        source_cell_line="k562",
        seed=123457,
    )
    variant = study.variants["baseline"]
    assert "benchmark_truth" not in variant.stages
    assert "evaluate_hopfield" not in variant.stages
    assert "select_transfer_family" in variant.stages
    training = variant.stages["train_hopfield"]
    assert isinstance(training.spec, ComputationDraft)
    assert training.spec.config.model_dump()["epochs"] == 50
