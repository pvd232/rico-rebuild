from pathlib import Path

import pytest
import torch
from viper.config import BuildConfig
from viper.stages import StageContext

from rico.identifiers import GeneCatalog, GeneIdentity
from rico.priors.family_alignment import FamilyCoordinates, align_family
from rico.stages.hopfield.inputs import assemble_inputs
from tests.stage_inputs import LocalInput


def fixture() -> tuple[GeneCatalog, FamilyCoordinates, dict[str, list[str]]]:
    catalog = GeneCatalog(
        genes=tuple(
            GeneIdentity(hgnc_id=f"HGNC:{i}", symbol=f"G{i}", biotype="protein_coding")
            for i in range(1, 4)
        )
    )
    family: FamilyCoordinates = dict(
        hgnc_ids=["HGNC:3", "HGNC:1", "HGNC:2"],
        family=torch.arange(192, dtype=torch.float32).reshape(3, 64),
        fit_hgnc_ids=["HGNC:1"],
    )
    return catalog, family, dict(fit=["G1"], tune=["G2"], hold=["G3"])


def test_canonical_alignment_and_scale():
    catalog, family, splits = fixture()
    aligned, _ = align_family(
        family, splits, catalog, supervised_partition="fit", scale=1.4
    )
    assert torch.equal(aligned["fit"], family["family"][[1]] * 1.4)
    assert torch.equal(aligned["tune"], family["family"][[2]] * 1.4)
    assert torch.equal(aligned["hold"], family["family"][[0]] * 1.4)


def test_reject_supervised_split_leakage():
    catalog, family, splits = fixture()
    family["fit_hgnc_ids"] = ["HGNC:1", "HGNC:3"]
    with pytest.raises(ValueError, match="FIT membership"):
        align_family(family, splits, catalog, supervised_partition="fit")


def test_reject_overlapping_queries():
    catalog, family, splits = fixture()
    splits["hold"] = ["G1"]
    with pytest.raises(ValueError, match="overlapping"):
        align_family(family, splits, catalog, supervised_partition="fit")


def test_split_names_are_supplied_separately():
    catalog, family, splits = fixture()
    renamed = {
        "training": splits["fit"],
        "validation": splits["tune"],
        "test": splits["hold"],
    }
    actual, _ = align_family(family, renamed, catalog, supervised_partition="training")
    assert torch.equal(actual["training"], family["family"][[1]])


def test_assembly_preserves_control_and_response_values(tmp_path: Path) -> None:
    responses = {"coefficient_fit": torch.ones(1, 64), "shift_fit": torch.randn(1, 3)}
    queries = {
        "ids_fit": ["G1"],
        "ids_tune": ["G2"],
        "ids_hold": ["G3"],
        "shift_tune": torch.randn(1, 3),
        "shift_hold": torch.randn(1, 3),
    }
    family = {
        "supervised_partition": "fit",
        "symbols": {s: queries["ids_" + s] for s in ("fit", "tune", "hold")},
        "values": {s: torch.randn(1, 64) for s in ("fit", "tune", "hold")},
    }
    inputs: dict[str, Path] = {}
    for name, value in (
        ("responses", responses),
        ("queries", queries),
        ("family", family),
    ):
        inputs[name] = tmp_path / (name + ".pt")
        torch.save(value, inputs[name])
    outputs = {k: tmp_path / ("out_" + k + ".pt") for k in ("fit_data", "queries")}
    context = StageContext(
        config=BuildConfig(),
        inputs={name: LocalInput(path) for name, path in inputs.items()},
        outputs=outputs,
        metrics={},
        numpy_generators={},
    )
    assemble_inputs(context)
    built = torch.load(outputs["fit_data"], weights_only=True)
    actual_queries = torch.load(outputs["queries"], weights_only=True)
    assert torch.equal(built["shift_fit"], responses["shift_fit"])
    assert torch.equal(built["coefficient_fit"], responses["coefficient_fit"])
    assert torch.equal(actual_queries["shift_hold"], queries["shift_hold"])
    assert torch.equal(built["family_fit"], family["values"]["fit"])
    queries["ids_tune"] = ["G3"]
    torch.save(queries, inputs["queries"])
    with pytest.raises(ValueError, match="split order"):
        assemble_inputs(context)


def test_transferred_queries_fit_target_scaler_only() -> None:
    from rico.priors.family_alignment import align_transferred_family

    catalog = GeneCatalog(
        genes=tuple(
            GeneIdentity(hgnc_id=f"HGNC:{i}", symbol=f"G{i}", biotype="protein_coding")
            for i in range(1, 5)
        )
    )
    source: FamilyCoordinates = dict(
        hgnc_ids=["HGNC:4", "HGNC:2", "HGNC:1", "HGNC:3"],
        family=torch.arange(256, dtype=torch.float32).reshape(4, 64),
        fit_hgnc_ids=["HGNC:1", "HGNC:4"],
    )
    splits = dict(fit=["G1", "G2"], tune=["G3"], hold=["G4"])
    aligned, ids, mean, scale = align_transferred_family(source, splits, catalog)
    assert ids["fit"] == ["HGNC:1", "HGNC:2"]
    assert torch.equal(aligned["fit"].mean(0), torch.zeros(64))
    assert torch.equal(aligned["fit"].std(0, unbiased=False), torch.ones(64))
    source["family"][[0, 3]] += 1000
    other, _, other_mean, other_scale = align_transferred_family(
        source, splits, catalog
    )
    assert torch.equal(other["fit"], aligned["fit"])
    assert torch.equal(other_mean, mean)
    assert torch.equal(other_scale, scale)
    assert not torch.equal(other["hold"], aligned["hold"])
    with pytest.raises(ValueError, match="FIT membership"):
        align_family(source, splits, catalog, supervised_partition="fit")


def test_transferred_queries_reject_missing_gene() -> None:
    from rico.priors.family_alignment import align_transferred_family

    catalog, source, splits = fixture()
    source["hgnc_ids"] = source["hgnc_ids"][1:]
    source["family"] = source["family"][1:]
    with pytest.raises(ValueError, match="Missing frozen query identities"):
        align_transferred_family(source, splits, catalog)
