"""Verify K562 identity resolution and deterministic UniProt request planning."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from viper.authoring import DownloadSpecDraft, input
from viper.config import BuildConfig
from viper.roles import DataRole
from viper.stages import StageContext

from rico.domain.identifiers import (
    TARGET_GENE_COUNT,
    UNIPROT_CHUNK_SIZE,
    UNIPROT_FIELDS,
    K562PerturbationIdentityMap,
    UniProtFeatureRequestManifest,
    _index_hgnc_records,
    _source_ensembl_status,
    build_k562_gene_catalog,
)
from rico.identifiers import GeneCatalog
from rico.plans.identifiers import (
    declare_gene_catalog_build_experiment,
    declare_gene_catalog_experiment,
)
from rico.serialization import canonical_model_json_bytes
from rico.stages.identifiers import gene_catalog
from tests.stage_inputs import LocalInput


def _write_identity_sources(tmp_path: Path) -> tuple[Path, Path]:
    """Write one complete synthetic perturbation axis and HGNC response."""
    generic_count = TARGET_GENE_COUNT - 10
    generic_targets = [
        (f"GENE{index:04d}", f"ENSG9{index:010d}") for index in range(generic_count)
    ]
    targets = list(generic_targets)
    targets.extend(
        (
            ("ALG1L", "ENSG00000189366"),
            ("ARHGAP11B", "ENSG00000284906"),
            ("CCDC144NL", "ENSG00000205212"),
            ("F8A1", "ENSG00000277203"),
            ("HIST2H2AA3", "ENSG00000203812"),
            ("HSPA14", "ENSG00000284024"),
            ("MTRNR2L1", "ENSG00000256618"),
            ("QARS", "ENSG00000172053"),
            ("SOD2", "ENSG00000112096"),
            ("TBCE", "ENSG00000285053"),
        )
    )
    targets.sort()
    observations = pd.DataFrame(
        {
            "gene": ["non-targeting", *(label for label, _ in targets)],
            "gene_id": ["non-targeting", *(gene_id for _, gene_id in targets)],
        },
        index=pd.Index(
            [
                "control-cell",
                *(f"target-cell-{index}" for index in range(len(targets))),
            ],
            name="cell_barcode",
        ),
    )
    variables = pd.DataFrame(
        {"gene_name": ["TEST"]},
        index=pd.Index(["ENSG80000000000"], name="gene_id"),
    )
    slim_h5ad = tmp_path / "slim.h5ad"
    ad.AnnData(
        X=np.zeros((len(observations), 1), dtype=np.float32),
        obs=observations,
        var=variables,
    ).write_h5ad(slim_h5ad)

    documents: list[dict[str, object]] = [
        {
            "hgnc_id": f"HGNC:{100_000 + index}",
            "symbol": label,
            "ensembl_gene_id": gene_id,
            "entrez_id": str(500_000 + index),
            "locus_type": "gene with protein product",
            "uniprot_ids": [f"P{index:05d}"],
        }
        for index, (label, gene_id) in enumerate(generic_targets)
    ]
    documents.extend(
        (
            {
                "hgnc_id": "HGNC:33721",
                "symbol": "ALG1L1P",
                "ensembl_gene_id": "ENSG00000189366",
                "entrez_id": "200810",
                "locus_type": "pseudogene",
                "prev_symbol": ["ALG1L"],
            },
            {
                "hgnc_id": "HGNC:15782",
                "symbol": "ARHGAP11B",
                "ensembl_gene_id": "ENSG00000285077",
                "entrez_id": "89839",
                "locus_type": "gene with protein product",
                "uniprot_ids": ["Q3KRB8"],
            },
            {
                "hgnc_id": "HGNC:33735",
                "symbol": "CCDC144NL",
                "ensembl_gene_id": "ENSG00000205212",
                "entrez_id": "339184",
                "locus_type": "pseudogene",
                "uniprot_ids": ["Q6NUI1"],
            },
            {
                "hgnc_id": "HGNC:3547",
                "symbol": "F8A1",
                "ensembl_gene_id": "ENSG00000288722",
                "entrez_id": "8263",
                "locus_type": "gene with protein product",
                "uniprot_ids": ["P0C0S5"],
            },
            {
                "hgnc_id": "HGNC:4736",
                "symbol": "H2AC18",
                "ensembl_gene_id": "ENSG00000288825",
                "entrez_id": "8337",
                "locus_type": "gene with protein product",
                "prev_symbol": ["HIST2H2AA3"],
                "uniprot_ids": ["Q6FI13"],
            },
            {
                "hgnc_id": "HGNC:29526",
                "symbol": "HSPA14",
                "ensembl_gene_id": "ENSG00000187522",
                "entrez_id": "51182",
                "locus_type": "gene with protein product",
                "uniprot_ids": ["Q0VDF9"],
            },
            {
                "hgnc_id": "HGNC:37155",
                "symbol": "MTRNR2L1",
                "entrez_id": "100462977",
                "locus_type": "pseudogene",
                "uniprot_ids": ["P0CJ68"],
            },
            {
                "hgnc_id": "HGNC:9751",
                "symbol": "QARS1",
                "ensembl_gene_id": "ENSG00000172053",
                "entrez_id": "5859",
                "locus_type": "gene with protein product",
                "prev_symbol": ["QARS"],
                "uniprot_ids": ["P47897"],
            },
            {
                "hgnc_id": "HGNC:11180",
                "symbol": "SOD2",
                "ensembl_gene_id": "ENSG00000291237",
                "entrez_id": "6648",
                "locus_type": "gene with protein product",
                "uniprot_ids": ["P04179"],
            },
            {
                "hgnc_id": "HGNC:11582",
                "symbol": "TBCE",
                "ensembl_gene_id": "ENSG00000284770",
                "entrez_id": "6905",
                "locus_type": "gene with protein product",
                "uniprot_ids": ["Q15813"],
            },
            {
                "hgnc_id": "HGNC:3418",
                "symbol": "EPRS1",
                "ensembl_gene_id": "ENSG00000136628",
                "entrez_id": "2058",
                "locus_type": "gene with protein product",
                "prev_symbol": ["QARS"],
                "uniprot_ids": ["P07814"],
            },
            {
                "hgnc_id": "HGNC:56248",
                "symbol": "MSANTD7",
                "ensembl_gene_id": "ENSG00000284024",
                "entrez_id": "100132111",
                "locus_type": "gene with protein product",
                "uniprot_ids": ["A0A1W2PQ72"],
            },
        )
    )
    for document in documents:
        document["status"] = "Approved"
    hgnc_json = tmp_path / "hgnc_complete_set.json"
    hgnc_json.write_text(
        json.dumps({"response": {"docs": documents}}, sort_keys=True),
        encoding="utf-8",
    )
    return slim_h5ad, hgnc_json


def _catalog_input(name: str):
    """Use each file stem as the name of its catalog input."""
    return input(Path(name).stem, path=f"inputs/k562/{name}", data_role=DataRole.TRAIN)


def test_builds_complete_catalog_and_protein_request_manifest(tmp_path: Path) -> None:
    """Preserve pseudogenes while requesting proteins only for eligible genes."""
    slim_h5ad, hgnc_json = _write_identity_sources(tmp_path)

    catalog, identity_map, manifest = build_k562_gene_catalog(slim_h5ad, hgnc_json)

    assert len(catalog.genes) == TARGET_GENE_COUNT
    assert len(identity_map.records) == TARGET_GENE_COUNT
    by_source = {record.source_label: record for record in identity_map.records}
    assert by_source["ALG1L"].symbol == "ALG1L1P"
    assert by_source["ALG1L"].resolution_route == "previous_symbol"
    assert by_source["QARS"].symbol == "QARS1"
    assert by_source["QARS"].resolution_route == "ensembl_disambiguated"
    assert by_source["HSPA14"].source_ensembl_status == "reviewed_override"
    assert by_source["HSPA14"].ensembl_gene_id == "ENSG00000187522"
    assert by_source["MTRNR2L1"].source_ensembl_status == "historical"

    genes = {gene.hgnc_id: gene for gene in catalog.genes}
    assert genes["HGNC:33721"].biotype == "pseudogene"
    assert genes["HGNC:33721"].aliases == ("ALG1L",)
    assert genes["HGNC:33735"].biotype == "pseudogene"
    assert genes["HGNC:37155"].biotype == "pseudogene"
    assert {record.hgnc_id for record in manifest.excluded_genes} == {
        "HGNC:33721",
        "HGNC:33735",
        "HGNC:37155",
    }
    assert "Q6NUI1" not in manifest.accessions
    assert "P0CJ68" not in manifest.accessions
    assert manifest.protein_gene_count == TARGET_GENE_COUNT - 3
    assert all(len(chunk.accessions) <= UNIPROT_CHUNK_SIZE for chunk in manifest.chunks)
    assert all(chunk.fields == UNIPROT_FIELDS for chunk in manifest.chunks)
    assert UNIPROT_FIELDS == (
        "accession",
        "go_f",
        "go_p",
        "go_c",
        "keyword",
        "xref_pfam",
        "xref_interpro",
    )
    assert (
        tuple(accession for chunk in manifest.chunks for accession in chunk.accessions)
        == manifest.accessions
    )
    accession_bytes = ("\n".join(manifest.accessions) + "\n").encode("utf-8")
    assert manifest.accession_list_sha256 == hashlib.sha256(accession_bytes).hexdigest()


def test_catalog_outputs_are_byte_deterministic(tmp_path: Path) -> None:
    """Serialize identical source bytes to identical retained artifacts."""
    slim_h5ad, hgnc_json = _write_identity_sources(tmp_path)

    first = build_k562_gene_catalog(slim_h5ad, hgnc_json)
    second = build_k562_gene_catalog(slim_h5ad, hgnc_json)

    assert tuple(canonical_model_json_bytes(model) for model in first) == tuple(
        canonical_model_json_bytes(model) for model in second
    )
    manifest = first[2]
    assert (
        manifest.catalog_sha256
        == hashlib.sha256(canonical_model_json_bytes(first[0])).hexdigest()
    )


def test_rejects_unreviewed_cross_gene_ensembl_conflict() -> None:
    """Refuse a source Ensembl ID owned by another current HGNC gene."""
    conflicting_owner = {
        "hgnc_id": "HGNC:56248",
        "symbol": "MSANTD7",
    }

    with pytest.raises(ValueError, match="no reviewed override"):
        _source_ensembl_status(
            "OTHER",
            "ENSG00000284024",
            "HGNC:29526",
            "ENSG00000187522",
            {"ENSG00000284024": (conflicting_owner,)},
            set(),
        )


def test_rejects_unreviewed_absent_ensembl_identifier() -> None:
    """Reject an absent Ensembl identifier unless the reviewed map names it."""
    with pytest.raises(ValueError, match="no reviewed override"):
        _source_ensembl_status(
            "TP53",
            "ENSG99999999999",
            "HGNC:11998",
            "ENSG00000141510",
            {},
            set(),
        )


def test_stage_writes_three_valid_atomic_outputs(tmp_path: Path) -> None:
    """Publish the catalog, crosswalk, and request manifest from one build."""
    slim_h5ad, hgnc_json = _write_identity_sources(tmp_path)
    outputs = {
        "gene_catalog": tmp_path / "outputs" / "gene_catalog.json",
        "perturbation_identity_map": tmp_path
        / "outputs"
        / "perturbation_identity_map.json",
        "uniprot_request_manifest": tmp_path
        / "outputs"
        / "uniprot_feature_requests.json",
    }
    context = StageContext(
        config=BuildConfig(),
        inputs={
            "slim_atlas": LocalInput(slim_h5ad),
            "hgnc_complete_set": LocalInput(hgnc_json),
        },
        outputs=outputs,
        metrics={},
        numpy_generators={},
    )

    gene_catalog(context)

    assert len(
        GeneCatalog.model_validate_json(outputs["gene_catalog"].read_text()).genes
    ) == (TARGET_GENE_COUNT)
    assert (
        len(
            K562PerturbationIdentityMap.model_validate_json(
                outputs["perturbation_identity_map"].read_text()
            ).records
        )
        == TARGET_GENE_COUNT
    )
    UniProtFeatureRequestManifest.model_validate_json(
        outputs["uniprot_request_manifest"].read_text()
    )
    assert not tuple((tmp_path / "outputs").glob("*.tmp"))


def test_plan_reuses_pinned_hgnc_source_and_exposes_all_outputs(
    tmp_path: Path,
) -> None:
    """Connect the shared HGNC download to one three-output identity build."""
    repository_root = Path(__file__).resolve().parents[1]
    slim_atlas = _catalog_input("slim_atlas.h5ad")

    study = declare_gene_catalog_experiment(
        slim_atlas=slim_atlas,
        source_catalog_path=repository_root
        / "configs"
        / "priors"
        / "source_catalog.json",
    )
    selected = study.variants["canonical"]

    assert tuple(selected.stages) == (
        "download_hgnc_complete_set",
        "build_k562_gene_catalog",
    )
    acquisition = selected.stages["download_hgnc_complete_set"]
    assert isinstance(acquisition.spec, DownloadSpecDraft)
    request = acquisition.spec.inputs["source"]
    assert request.expected_body_bytes == 33_129_110
    assert request.expected_body_sha256 == (
        "54b5b60ab82d1640a66e98fb4eec2f30ba5807c2d5c684150f17f72554cd39aa"
    )
    build = selected.stages["build_k562_gene_catalog"]
    assert set(build.spec.outputs.keys()) == {
        "gene_catalog",
        "perturbation_identity_map",
        "uniprot_request_manifest",
    }
    assert selected.estimator.output_name == "gene_catalog"


def test_build_experiment_accepts_completed_source_artifacts(tmp_path: Path) -> None:
    """Run the identity build from already verified source bytes."""
    study = declare_gene_catalog_build_experiment(
        slim_atlas=_catalog_input("slim_atlas.h5ad"),
        hgnc_complete_set=_catalog_input("hgnc_complete_set.json"),
    )
    selected = study.variants["canonical"]

    assert tuple(selected.stages) == ("build_k562_gene_catalog",)
    assert selected.estimator.output_name == "gene_catalog"


@pytest.mark.parametrize(
    ("symbol", "atlas_id", "target", "current", "owners"),
    [
        ("SOD2", "ENSG00000112096", "HGNC:11180", "ENSG00000291237", ("HGNC:1",)),
        ("HSPA14", "ENSG00000284024", "HGNC:29526", "ENSG00000187522", ("HGNC:1",)),
        ("HSPA14", "ENSG00000284024", "HGNC:29526", "ENSG00000000001", ("HGNC:56248",)),
        (
            "TP53",
            "ENSG00000141510",
            "HGNC:11998",
            "ENSG00000141510",
            ("HGNC:11998", "HGNC:1"),
        ),
    ],
)
def test_rejects_changed_ensembl_assignments(
    symbol: str, atlas_id: str, target: str, current: str, owners: tuple[str, ...]
) -> None:
    """A matching symbol cannot excuse a change in Ensembl ownership."""
    index = {atlas_id: tuple({"hgnc_id": owner} for owner in owners)}
    with pytest.raises(ValueError, match="no reviewed override"):
        _source_ensembl_status(symbol, atlas_id, target, current, index, set())


def test_duplicate_hgnc_id_with_different_symbols_is_ambiguous() -> None:
    record = {"hgnc_id": "HGNC:1", "symbol": "A", "status": "Approved"}
    with pytest.raises(ValueError, match="repeats ID"):
        _index_hgnc_records([record, {**record, "symbol": "B"}])
    with pytest.raises(ValueError, match="approved status"):
        _index_hgnc_records([{**record, "status": "Entry Withdrawn"}])
