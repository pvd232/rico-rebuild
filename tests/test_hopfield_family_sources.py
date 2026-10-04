import pytest

from rico.plans.asymmetric_hopfield import declare_hopfield_training, hopfield_inputs


def test_split_is_required_input():
    inputs = hopfield_inputs()
    del inputs["split"]
    with pytest.raises(ValueError, match="split"):
        declare_hopfield_training(inputs)


def test_current_graph_applies_split_before_training():
    stages, _, _, _ = declare_hopfield_training(hopfield_inputs())
    names = [s.stage_id for s in stages]
    assert (
        names.index("select_family64")
        < names.index("hopfield_inputs")
        < names.index("train_hopfield")
    )
    assert not {"fit_hopfield_family", "export_mil_family64", "replace_family64"} & set(
        names
    )
