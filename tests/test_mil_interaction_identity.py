"""Observe FIT-only interaction projection and preservation of the caller's RNG."""

from pathlib import Path

import numpy as np
import torch

from rico.domain.control_state import PerturbationSplitOrder
from rico.identifiers import GeneCatalog, GeneIdentity
from rico.priors.mil_identity import fit_interaction_identity


def test_query_interactions_do_not_change_fit_identity(tmp_path: Path) -> None:
    """Change every query row while preserving FIT preprocessing and coordinates."""
    names = [f"G{index}" for index in range(120)]
    ids = [f"HGNC:{index + 1}" for index in range(120)]
    catalog = GeneCatalog(
        genes=tuple(
            GeneIdentity(hgnc_id=identity, symbol=name, biotype="protein")
            for identity, name in zip(ids, names, strict=True)
        )
    )
    catalog_path = tmp_path / "catalog.json"
    catalog_path.write_text(catalog.model_dump_json())
    partitions = PerturbationSplitOrder(
        fit=tuple(names[:116]), tune=tuple(names[116:118]), hold=tuple(names[118:])
    )
    path = tmp_path / "union.npz"
    values = np.random.default_rng(19).normal(size=(120, 128)).astype(np.float32)

    def fit() -> dict[str, object]:
        np.savez(path, E=values[::-1], hgnc_ids=ids[::-1])
        return fit_interaction_identity(path, catalog_path, partitions, device="cpu")

    before = torch.get_rng_state().clone()
    first = fit()
    torch.testing.assert_close(before, torch.get_rng_state(), rtol=0, atol=0)
    values[116:] *= np.arange(128, dtype=np.float32)[None] + 1
    second = fit()
    assert isinstance(first["features"], torch.Tensor)
    assert isinstance(second["features"], torch.Tensor)
    torch.testing.assert_close(
        first["features"][:116], second["features"][:116], rtol=0, atol=0
    )
    assert not torch.equal(first["features"][116:], second["features"][116:])
    assert first["fit_hgnc_ids"] == ids[:116]
    assert first["features"].shape == (120, 112)
