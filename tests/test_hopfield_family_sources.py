import pytest
from viper.authoring import input
from rico.plans.asymmetric_hopfield import (
    declare_hopfield_training,
    family_prior_inputs,
)


def inputs():
    return (
        input(
            "source", path="inputs/hopfield/expanded/data.pt", data_role="validation"
        ),
        input(
            "release",
            path="configs/frozen_asymmetric_hopfield_split_presets_2026-09-27.json",
            data_role="training",
        ),
    )


def test_no_implicit_frozen_family():
    with pytest.raises(ValueError, match="Fresh Family64"):
        declare_hopfield_training(*inputs())


def test_three_source_fit_is_in_training_graph():
    stages, _, _, _ = declare_hopfield_training(
        *inputs(), family_sources=family_prior_inputs()
    )
    assert "fit_hopfield_family" in [s.stage_id for s in stages]


def test_extra_prior_source_rejected():
    sources = family_prior_inputs()
    sources["extra"] = input("extra", path="inputs/extra.npz", data_role="training")
    with pytest.raises(ValueError, match="exactly the three"):
        declare_hopfield_training(*inputs(), family_sources=sources)


def test_mil_benchmark_has_explicit_export_and_transfer():
    from rico.plans.asymmetric_hopfield import declare_hopfield

    sources = {
        name: input(name, path=f"inputs/{name}.pt", data_role="validation")
        for name in ("catalog", "manifest", "dependency", "annotations")
    }
    study, _ = declare_hopfield(
        "mil_contract",
        *inputs(),
        input("test", path="inputs/test.npz", data_role="benchmark"),
        input("truth", path="inputs/truth.npz", data_role="benchmark"),
        mil_sources=sources,
    )
    names = [s.stage_id for s in study.variants[0].stages]
    assert names.index("export_mil_family64") < names.index("replace_family64")
    assert names.index("replace_family64") < names.index("train_hopfield")
    assert "fit_hopfield_family" not in names
