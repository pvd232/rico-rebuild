import pytest
import torch
from rico.identifiers import GeneCatalog, GeneIdentity
from rico.priors.family64_transfer import align_family64


def fixture():
    catalog = GeneCatalog(
        genes=tuple(
            GeneIdentity(hgnc_id=f"HGNC:{i}", symbol=f"G{i}", biotype="protein_coding")
            for i in range(1, 4)
        )
    )
    family = dict(
        hgnc_ids=["HGNC:3", "HGNC:1", "HGNC:2"],
        family=torch.arange(192, dtype=torch.float32).reshape(3, 64),
        fit_hgnc_ids=["HGNC:1"],
    )
    return catalog, family, dict(fit=["G1"], tune=["G2"], hold=["G3"])


def test_canonical_alignment_and_scale():
    catalog, family, splits = fixture()
    aligned, _ = align_family64(family, splits, catalog, scale=1.4)
    assert torch.equal(aligned["fit"], family["family"][[1]] * 1.4)
    assert torch.equal(aligned["tune"], family["family"][[2]] * 1.4)
    assert torch.equal(aligned["hold"], family["family"][[0]] * 1.4)


def test_reject_supervised_split_leakage():
    catalog, family, splits = fixture()
    family["fit_hgnc_ids"] = ["HGNC:1", "HGNC:3"]
    with pytest.raises(ValueError, match="FIT membership"):
        align_family64(family, splits, catalog)


def test_reject_overlapping_queries():
    catalog, family, splits = fixture()
    splits["hold"] = ["G1"]
    with pytest.raises(ValueError, match="overlapping"):
        align_family64(family, splits, catalog)
