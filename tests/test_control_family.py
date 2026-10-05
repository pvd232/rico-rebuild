"""Observe control-prior identity joins and FIT-only supervision."""

from pathlib import Path

import numpy as np
import pytest
import torch

from rico.domain.control_state import PerturbationSplitOrder
from rico.domain.mil.serialization import file_sha256
from rico.identifiers import GeneCatalog, GeneIdentity
from rico.priors.control import CONTROL_PRIOR_PENALTIES, fit_control_family


def test_control_family_aligns_prior_rows_and_ignores_main_response_target(
    tmp_path: Path,
) -> None:
    """Keep FIT control coordinates fixed when unrelated main targets change."""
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
    memberships = tmp_path / "memberships.npz"
    np.savez(
        memberships,
        hgnc_ids=ids,
        matrix=random.integers(0, 2, size=(4, 6757), dtype=np.uint8),
    )
    torch.save(
        {
            "hgnc_ids": [ids[2], ids[0], ids[1], ids[3]],
            "catalog_file_sha256": file_sha256(catalog_path),
            "memberships_sha256": file_sha256(memberships),
        },
        main,
    )
    priors = {}
    for name in CONTROL_PRIOR_PENALTIES:
        path = tmp_path / (name + ".npz")
        np.savez(
            path, hgnc_ids=ids[::-1], E=random.normal(size=(4, 3)).astype(np.float32)
        )
        priors[name] = path
    geometry = tmp_path / "geometry.pt"
    payload = {
        "perturbations": partitions.fit,
        "state": {
            "control_target": torch.from_numpy(
                random.normal(size=(2, 64)).astype(np.float32)
            ),
            "family_target": torch.ones(2, 64),
        },
    }
    torch.save(payload, geometry)

    def fit() -> tuple[dict[str, np.ndarray], dict[str, object]]:
        """Fit this fixture through the public control-prior boundary."""
        return fit_control_family(
            memberships=memberships,
            catalog_path=catalog_path,
            main_family=main,
            geometry=geometry,
            partitions=partitions,
            priors=priors,
            device="cpu",
        )

    first, receipt = fit()
    assert receipt["widths"] == {"modern_annotations": 6757, **dict.fromkeys(priors, 3)}
    assert receipt["fit_only"] is True
    payload["state"]["family_target"] *= 100
    torch.save(payload, geometry)
    priors = dict(reversed(list(priors.items())))
    second, _ = fit()
    np.testing.assert_array_equal(first["family64_fit"], second["family64_fit"])
    np.testing.assert_array_equal(first["perts_hold"], ["T"])
    bad = priors["corum"]
    np.savez(bad, hgnc_ids=[ids[0]] * 4, E=np.ones((4, 3), np.float32))
    with pytest.raises(ValueError, match="corum identities"):
        fit()
