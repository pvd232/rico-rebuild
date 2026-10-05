"""Require split-aware Hopfield preparation from native download outputs."""

from pathlib import Path

import pytest
from viper.authoring import InternalSpecDraft

from rico.plans.asymmetric_hopfield import declare_hopfield_training
from rico.plans.model_inputs import (
    DATASET_FILES,
    declare_model_downloads,
    load_model_sources,
)


def _inputs():
    """Use actual published requests without fetching their bodies."""
    root = Path(__file__).resolve().parents[1]
    requests = load_model_sources(root / "configs/inputs/hopfield.json", "hopfield")
    return {
        name: source.outputs["source"]
        for name, source in zip(
            DATASET_FILES["hopfield"],
            declare_model_downloads("hopfield", requests),
            strict=True,
        )
        if name != "hold_truth"
    }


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
