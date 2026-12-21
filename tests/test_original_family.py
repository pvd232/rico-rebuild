"""Verify biological Family fitting and split alignment from rebuilt responses."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from rico.domain.control_state import PerturbationSplitOrder
from rico.domain.mil.serialization import file_sha256
from rico.identifiers import GeneCatalog, GeneIdentity
from rico.priors.family_alignment import align_family
from rico.stages.priors.family import fit_annotation_coordinates


def _write_metadata(path: Path, catalog: Path, memberships: Path) -> None:
    path.write_text(
        json.dumps(
            {
                "columns": {"HGNC_GROUP:": 0, "GO:": 17, "KW:": 0},
                "source_hashes": {"catalog": file_sha256(catalog)},
                "memberships_sha256": file_sha256(memberships),
            }
        )
    )


def test_original_family_joins_catalog_and_shares_all_model_coordinates(
    tmp_path: Path,
) -> None:
    """Fit biological columns in perturbation order and align the Hopfield consumer."""
    catalog = GeneCatalog(
        genes=tuple(
            GeneIdentity(hgnc_id=f"HGNC:{index + 1}", symbol=name, biotype="protein")
            for index, name in enumerate(("H", "B", "T", "A", "C"))
        )
    )
    catalog_path = tmp_path / "catalog.json"
    catalog_path.write_text(catalog.model_dump_json())
    metadata = tmp_path / "metadata.json"
    members = tmp_path / "members.npz"
    random = np.random.default_rng(9)
    matrix = random.integers(0, 2, (5, 17)).astype(np.float32)
    np.savez(
        members,
        hgnc_ids=[gene.hgnc_id for gene in catalog.genes],
        columns=[f"GO:{index:07d}" for index in range(17)],
        matrix=matrix,
    )
    _write_metadata(metadata, catalog_path, members)
    geometry = tmp_path / "geometry.pt"
    target = torch.from_numpy(random.normal(size=(3, 64)).astype(np.float32))
    torch.save(
        {"perturbations": ("A", "B", "C"), "state": {"family_target": target}},
        geometry,
    )
    partitions = PerturbationSplitOrder(fit=("A", "B", "C"), tune=("T",), hold=("H",))
    result = fit_annotation_coordinates(
        memberships=members,
        annotation_metadata=metadata,
        catalog_path=catalog_path,
        geometry=geometry,
        partitions=partitions,
        device="cpu",
    )
    assert result["hgnc_ids"] == ["HGNC:4", "HGNC:2", "HGNC:5", "HGNC:3", "HGNC:1"]
    assert result["fit_hgnc_ids"] == ["HGNC:4", "HGNC:2", "HGNC:5"]
    assert isinstance(result["family"], torch.Tensor)
    assert isinstance(result["student_family"], torch.Tensor)
    assert isinstance(result["proxy_family"], torch.Tensor)
    torch.testing.assert_close(result["student_family"], result["family"])
    torch.testing.assert_close(result["proxy_family"], result["family"])
    # H and T are catalog rows 0 and 2. Flipping their annotations should
    # change their predictions while leaving the fitted coefficients alone.
    changed = matrix.copy()
    changed[[0, 2]] = 1 - changed[[0, 2]]
    query_members = tmp_path / "changed_queries.npz"
    np.savez(
        query_members,
        hgnc_ids=[gene.hgnc_id for gene in catalog.genes],
        columns=[f"GO:{index:07d}" for index in range(17)],
        matrix=changed,
    )
    with pytest.raises(ValueError, match="membership matrix"):
        fit_annotation_coordinates(
            memberships=query_members,
            annotation_metadata=metadata,
            catalog_path=catalog_path,
            geometry=geometry,
            partitions=partitions,
            device="cpu",
        )
    query_metadata = tmp_path / "changed_queries.json"
    _write_metadata(query_metadata, catalog_path, query_members)
    refit = fit_annotation_coordinates(
        memberships=query_members,
        annotation_metadata=query_metadata,
        catalog_path=catalog_path,
        geometry=geometry,
        partitions=partitions,
        device="cpu",
    )
    assert isinstance(refit["family"], torch.Tensor)
    assert refit["receipt"] == result["receipt"]
    assert torch.equal(refit["family"][:3], result["family"][:3])
    assert not torch.equal(refit["family"][3:], result["family"][3:])
    family_path = tmp_path / "family.pt"
    torch.save(result, family_path)
    aligned, identities = align_family(
        torch.load(family_path, weights_only=True),
        {"fit": partitions.fit, "tune": partitions.tune, "hold": partitions.hold},
        catalog,
        supervised_partition="fit",
    )
    assert identities["hold"] == ["HGNC:1"]
    torch.testing.assert_close(aligned["fit"], result["family"][:3])
    with pytest.raises(ValueError, match="FIT order"):
        fit_annotation_coordinates(
            memberships=members,
            annotation_metadata=metadata,
            catalog_path=catalog_path,
            geometry=geometry,
            partitions=PerturbationSplitOrder(
                fit=("B", "A", "C"), tune=("T",), hold=("H",)
            ),
            device="cpu",
        )
    columns = [f"GO:{index:07d}" for index in range(17)]
    columns[0] = "JOUNG:feature"
    np.savez(
        members,
        hgnc_ids=[gene.hgnc_id for gene in catalog.genes],
        columns=columns,
        matrix=matrix,
    )
    _write_metadata(metadata, catalog_path, members)
    with pytest.raises(ValueError, match="only HGNC and UniProt"):
        fit_annotation_coordinates(
            memberships=members,
            annotation_metadata=metadata,
            catalog_path=catalog_path,
            geometry=geometry,
            partitions=partitions,
            device="cpu",
        )
