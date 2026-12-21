"""Check exact symbol matching, restricted source parsing and FIT-only projection."""

import hashlib
import pickle
import zipfile
from functools import partial
from pathlib import Path

import numpy as np
import pytest
import torch

from rico.domain.control_state import PerturbationSplitOrder
from rico.identifiers import GeneCatalog, GeneIdentity
from rico.priors import genept
from tests.stage_inputs import LocalInput


def _archive(path: Path, vectors: dict[str, object]) -> None:
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(genept.GENEPT_MEMBER, pickle.dumps(vectors, protocol=4))


def test_source_parser_rejects_executable_classes_and_conflicting_symbols(
    tmp_path: Path,
) -> None:
    """Reject forbidden constructors and two different embeddings for one symbol."""
    path = tmp_path / "source.zip"
    _archive(path, {"A": eval})
    with pytest.raises(pickle.UnpicklingError, match="Unsupported serialized class"):
        genept.read_genept_embeddings(path, ("A",))
    _archive(path, {"A": np.ones(1536), "a": np.zeros(1536) + 2})
    with pytest.raises(ValueError, match="Ambiguous"):
        genept.read_genept_embeddings(path, ("A",))


def _fit_embeddings(
    path: Path,
    catalog_path: Path,
    parts: PerturbationSplitOrder,
    names: list[str],
    values: np.ndarray,
    monkeypatch: pytest.MonkeyPatch,
) -> dict[str, object]:
    """Fit the same gene split after replacing the fixture archive."""
    _archive(path, dict(zip(names, values, strict=True)))
    monkeypatch.setattr(
        genept, "GENEPT_ARCHIVE_SHA256", hashlib.sha256(path.read_bytes()).hexdigest()
    )
    return genept.fit_genept_identity(
        LocalInput(path), LocalInput(catalog_path), parts, device="cpu"
    )


def test_query_text_does_not_change_fit_projection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Changing query embeddings preserves FIT coordinates and the caller's RNG."""
    names = [f"G{i}" for i in range(90)]
    catalog = GeneCatalog(
        genes=tuple(
            GeneIdentity(hgnc_id=f"HGNC:{i + 1}", symbol=name, biotype="protein")
            for i, name in enumerate(names)
        )
    )
    catalog_path = tmp_path / "catalog.json"
    catalog_path.write_text(catalog.model_dump_json())
    parts = PerturbationSplitOrder(
        fit=tuple(names[:80]), tune=tuple(names[80:85]), hold=tuple(names[85:])
    )
    values = np.random.default_rng(17).normal(size=(90, 1536)).astype(np.float32)
    path = tmp_path / "source.zip"

    fit = partial(
        _fit_embeddings, path, catalog_path, parts, names, values, monkeypatch
    )
    before = torch.get_rng_state().clone()
    first = fit()
    assert torch.equal(before, torch.get_rng_state())
    values[80:] *= np.arange(1536, dtype=np.float32)[None] + 1
    values[89] = 0
    second = fit()
    assert isinstance(first["features"], torch.Tensor)
    assert isinstance(second["features"], torch.Tensor)
    assert isinstance(second["present"], torch.Tensor)
    assert torch.equal(first["features"][:80], second["features"][:80])
    assert not torch.equal(first["features"][80:], second["features"][80:])
    assert not second["present"][89]
    assert torch.count_nonzero(second["features"][89]) == 0
