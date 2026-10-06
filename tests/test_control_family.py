"""Observe control-prior identity joins and FIT-only supervision."""

from pathlib import Path

import numpy as np
import pytest
import torch

from rico.domain.control_state import PerturbationSplitOrder
from rico.domain.mil.serialization import file_sha256
from rico.identifiers import GeneCatalog, GeneIdentity
from rico.priors.control import CONTROL_PRIOR_PENALTIES, fit_control_family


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
    torch.save(
        {
            "hgnc_ids": [ids[2], ids[0], ids[1], ids[3]],
            "catalog_file_sha256": file_sha256(catalog_path),
        },
        main,
    )
    priors = {}
    for name in CONTROL_PRIOR_PENALTIES:
        path = tmp_path / (name + ".npz")
        annotation = name == "modern_annotations"
        values = (
            random.integers(0, 2, size=(4, 6757)).astype(np.float32)
            if annotation
            else random.normal(size=(4, 3)).astype(np.float32)
        )
        if annotation:
            np.savez(path, hgnc_ids=ids[::-1], matrix=values)
        else:
            np.savez(path, hgnc_ids=ids[::-1], E=values)
        priors[name] = path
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

    def fit() -> tuple[dict[str, np.ndarray], dict[str, object]]:
        """Fit this fixture through the public control-prior boundary."""
        return fit_control_family(
            catalog_path=catalog_path,
            main_family=main,
            geometry=geometry,
            partitions=partitions,
            priors=priors,
            device="cpu",
        )

    first, receipt = fit()
    assert set(priors) == {"modern_annotations", "ppi_spectral", "corum"}
    assert receipt["widths"] == {
        **dict.fromkeys(priors, 3),
        "modern_annotations": 6757,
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
    second, _ = fit()
    np.testing.assert_array_equal(first["family64_fit"], second["family64_fit"])
    np.testing.assert_array_equal(first["perts_hold"], ["T"])
    payload["state"]["family_target"] *= -1
    torch.save(payload, geometry)
    changed, _ = fit()
    np.testing.assert_allclose(changed["family64_fit"], -first["family64_fit"])
    obsolete = priors["modern_annotations"]
    np.savez(obsolete, hgnc_ids=ids, matrix=np.ones((4, 8810), np.float32))
    with pytest.raises(ValueError, match="6,757 binary"):
        fit()
    np.savez(obsolete, hgnc_ids=ids, matrix=np.ones((4, 6757), np.float32))
    bad = priors["corum"]
    np.savez(bad, hgnc_ids=[ids[0]] * 4, E=np.ones((4, 3), np.float32))
    with pytest.raises(ValueError, match="corum identities"):
        fit()
