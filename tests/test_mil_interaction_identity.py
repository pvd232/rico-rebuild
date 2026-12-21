"""Observe FIT-only interaction projection and preservation of the caller's RNG."""

from functools import partial
from pathlib import Path

import numpy as np
import pytest
import torch

from rico.domain.control_state import PerturbationSplitOrder
from rico.identifiers import GeneCatalog, GeneIdentity
from rico.priors.mil_identity import fit_interaction_identity
from tests.stage_inputs import LocalInput


@pytest.mark.parametrize("width", [112, 128])
def test_query_interactions_do_not_change_fit_identity(
    tmp_path: Path, width: int
) -> None:
    """Change every query row while preserving FIT preprocessing and coordinates."""
    names = [f"G{index}" for index in range(137)]
    ids = [f"HGNC:{index + 1}" for index in range(137)]
    catalog = GeneCatalog(
        genes=tuple(
            GeneIdentity(hgnc_id=identity, symbol=name, biotype="protein")
            for identity, name in zip(ids, names, strict=True)
        )
    )
    catalog_path = tmp_path / "catalog.json"
    catalog_path.write_text(catalog.model_dump_json())
    partitions = PerturbationSplitOrder(
        fit=tuple(names[:132]), tune=tuple(names[132:134]), hold=tuple(names[134:])
    )
    path = tmp_path / "union.npz"
    values = np.random.default_rng(19).normal(size=(137, 144)).astype(np.float32)

    fit = partial(
        fit_interaction_identity,
        LocalInput(path),
        LocalInput(catalog_path),
        partitions,
        device="cpu",
        width=width,
    )
    before = torch.get_rng_state().clone()
    np.savez(path, E=values[::-1], hgnc_ids=ids[::-1])
    first = fit()
    torch.testing.assert_close(before, torch.get_rng_state(), rtol=0, atol=0)
    values[132:] *= np.arange(144, dtype=np.float32)[None] + 1
    np.savez(path, E=values[::-1], hgnc_ids=ids[::-1])
    second = fit()
    assert isinstance(first["features"], torch.Tensor)
    assert isinstance(second["features"], torch.Tensor)
    torch.testing.assert_close(
        first["features"][:132], second["features"][:132], rtol=0, atol=0
    )
    assert not torch.equal(first["features"][132:], second["features"][132:])
    assert first["fit_hgnc_ids"] == ids[:132]
    assert first["features"].shape == (137, width)
