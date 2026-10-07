"""Require split-aware Hopfield preparation from native download outputs."""

from pathlib import Path

import pytest
from viper.authoring import InternalSpecDraft

from rico.plans.asymmetric_hopfield import (
    declare_hopfield_training,
    declare_prepared_hopfield_training,
)
from rico.plans.model_inputs import DATASET_FILES, load_model_inputs
from rico.stages.hopfield.config import HopfieldTrainConfig


def _inputs():
    """Bind the current original-source reconstruction without fetching its artifacts."""
    root = Path(__file__).resolve().parents[1]
    inputs = load_model_inputs(
        root / "archive/configs/inputs/hopfield_filtered_ot_20261005.json", "hopfield"
    )
    return {name: inputs[name] for name in DATASET_FILES["hopfield"]}


def test_split_is_required_input():
    """Reject a family source that has no declared perturbation partition."""
    inputs = _inputs()
    del inputs["split"]
    with pytest.raises(ValueError, match="split"):
        declare_hopfield_training(inputs)


def test_current_graph_applies_split_before_training():
    """Align Family64 before bank assembly and keep every consumer download-rooted."""
    stages, _, _, _ = declare_hopfield_training(_inputs())
    names = [s.stage_id for s in stages]
    assert (
        names.index("select_family64")
        < names.index("hopfield_inputs")
        < names.index("train_hopfield")
    )
    assert not {"fit_hopfield_family", "export_mil_family64", "replace_family64"} & set(
        names
    )
    for stage in stages:
        assert isinstance(stage.spec, InternalSpecDraft)
        assert stage.spec.input_roots == "download"


def test_prepared_training_retains_keys_teacher_and_calibration() -> None:
    """Use the supplied FIT fits directly and keep their download ancestry."""
    source = _inputs()["responses"]
    inputs = {
        name: source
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
        assert isinstance(declared.spec, InternalSpecDraft)
        assert declared.spec.input_roots == "download"
    del inputs["calibration"]
    with pytest.raises(ValueError, match="Prepared Hopfield input names"):
        declare_prepared_hopfield_training(inputs, config=HopfieldTrainConfig())
