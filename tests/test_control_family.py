"""Observe control-prior identity joins and FIT-only supervision."""

from functools import partial
from pathlib import Path

import numpy as np
import pytest
import torch

from rico.domain.control_state import PerturbationSplitOrder
from rico.domain.mil.serialization import file_sha256
from rico.identifiers import GeneCatalog, GeneIdentity
from rico.priors.control import CONTROL_PRIOR_PENALTIES, fit_control_family
from tests.stage_inputs import LocalInput


def test_control_family_aligns_prior_rows_and_uses_shared_response_target(
    tmp_path: Path,
) -> None:
    """Use the main all-treated target while ignoring obsolete control targets."""
    random = np.random.default_rng(19)
    catalog = GeneCatalog(
        genes=tuple(
            GeneIdentity(hgnc_id=f"HGNC:{i + 1}", symbol=name, biotype="protein")
            for i, name in enumerate(("B", "C", "A", "T"))
        )
    )
    catalog_path = tmp_path / "catalog.json"
    catalog_path.write_text(catalog.model_dump_json())
    ids = [gene.hgnc_id for gene in catalog.genes]
    partitions = PerturbationSplitOrder(fit=("A", "B"), tune=("C",), hold=("T",))
    main = tmp_path / "main.pt"
    priors = {}
    for name in CONTROL_PRIOR_PENALTIES:
        path = tmp_path / (name + ".npz")
        annotation = name == "gene_annotations"
        values = (
            random.integers(0, 2, size=(4, 7)).astype(np.float32)
            if annotation
            else random.normal(size=(4, 3)).astype(np.float32)
        )
        if annotation:
            columns = [f"GO:{i:07d}" for i in range(7)]
            np.savez(path, hgnc_ids=ids[::-1], matrix=values, columns=columns)
        else:
            np.savez(path, hgnc_ids=ids[::-1], E=values)
        priors[name] = path
    torch.save(
        {
            "hgnc_ids": [ids[2], ids[0], ids[1], ids[3]],
            "memberships_sha256": file_sha256(priors["gene_annotations"]),
            "catalog_file_sha256": file_sha256(catalog_path),
        },
        main,
    )
    geometry = tmp_path / "geometry.pt"
    payload = {
        "perturbations": partitions.fit,
        "state": {
            "family_target": torch.from_numpy(
                random.normal(size=(2, 64)).astype(np.float32)
            ),
            "control_target": torch.ones(2, 64),
        },
    }
    torch.save(payload, geometry)

    # Each assertion below supplies a different set or order of prior matrices.
    fit = partial(
        fit_control_family,
        catalog_path=LocalInput(catalog_path),
        main_family=LocalInput(main),
        geometry=LocalInput(geometry),
        partitions=partitions,
        device="cpu",
    )

    first, receipt = fit(
        priors={name: LocalInput(path) for name, path in priors.items()}
    )
    assert set(priors) == {"gene_annotations", "ppi_spectral", "corum"}
    assert receipt["widths"] == {
        **dict.fromkeys(priors, 3),
        "gene_annotations": 7,
    }
    assert receipt["fit_only"] is True
    with pytest.raises(ValueError, match="only annotation, PPI and CORUM"):
        fit_control_family(
            catalog_path=catalog_path,
            main_family=main,
            geometry=geometry,
            partitions=partitions,
            priors={**priors, "grn_ppr_src": priors["ppi_spectral"]},
            device="cpu",
        )
    payload["state"]["control_target"] *= 100
    torch.save(payload, geometry)
    priors = dict(reversed(list(priors.items())))
    second, _ = fit(priors=priors)
    np.testing.assert_array_equal(first["family_fit"], second["family_fit"])
    np.testing.assert_array_equal(first["perts_hold"], ["T"])
    payload["state"]["family_target"] *= -1
    torch.save(payload, geometry)
    changed, _ = fit(priors=priors)
    np.testing.assert_allclose(changed["family_fit"], -first["family_fit"])
    # A different release can have the same dimensions and genes.
    other = tmp_path / "other.npz"
    np.savez(
        other,
        hgnc_ids=ids[::-1],
        columns=[f"GO:{i:07d}" for i in range(7)],
        matrix=np.ones((4, 7), bool),
    )
    with pytest.raises(ValueError, match="gene annotations differ"):
        fit(priors={**priors, "gene_annotations": other})
    bad = priors["corum"]
    np.savez(bad, hgnc_ids=[ids[0]] * 4, E=np.ones((4, 3), np.float32))
    with pytest.raises(ValueError, match="corum identities"):
        fit(priors=priors)


def test_control_predictor_reuses_gene_memberships() -> None:
    from viper.authoring import input
    from viper.roles import DataRole

    from rico.plans.priors.control import declare_control_reconstruction

    names = (
        "catalog",
        "gene_annotations",
        "main_family",
        "response_geometry",
        "partitions",
        "ppi_spectral",
        "corum",
        "control_state",
        "population_responses",
    )
    sources = {
        name: input(name, path=f"inputs/{name}.npz", data_role=DataRole.TRAIN)
        for name in names
    }
    family, distribution, shifts, baselines = declare_control_reconstruction(sources)
    assert family.spec.inputs["gene_annotations"] == sources["gene_annotations"]
    assert distribution.spec.inputs["family"] == family.outputs["family"]
    assert shifts.spec.inputs["distribution"] == distribution.outputs["predictions"]
    assert (
        baselines.spec.inputs["control_components"]
        == shifts.outputs["control_components"]
    )
