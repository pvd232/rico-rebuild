"""Verify source-derived non-interaction priors and deterministic 64D fusion."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from viper.artifacts import StageArtifactRef
from viper.authoring import BuildSpecDraft, StageDraftOutputRef, run_artifact
from viper.references import LocalFileRef, ResolvedRunRef

from rico.cell_types.k562.identifiers import UniProtFeatureRequestManifest
from rico.identifiers import GeneCatalog, GeneIdentity
from rico.plans.priors.family64 import declare_noninteraction_family64_experiment
from rico.priors.family64 import (
    Family64Config,
    GeneFamilyConfig,
    JoungAtlasConfig,
    PathwayHallmarkConfig,
    SubcellularConfig,
    assemble_family64,
    build_gene_family,
    build_joung_tfatlas,
    build_pathway_hallmark,
    build_subcellular,
    compare_baselines,
    load_prior_build,
)
from rico.priors.uniprot import UniProtFeatureRow


def _catalog(count: int = 70) -> GeneCatalog:
    return GeneCatalog(
        genes=tuple(
            GeneIdentity(
                hgnc_id=f"HGNC:{index}",
                symbol=f"G{index}",
                ensembl_gene_id=f"ENSG{index:011d}",
                entrez_gene_id=str(index),
                biotype="gene with protein product",
                aliases=((f"OLD{index}",) if index == 1 else ()),
            )
            for index in range(1, count + 1)
        )
    )


def _artifact(tmp_path: Path, name: str):
    return run_artifact(
        ResolvedRunRef(
            sha256="d" * 64,
            bytes=1,
            stored_at=LocalFileRef(
                workspace=tmp_path.resolve(),
                store_id="e" * 32,
                commit="f" * 64,
                path=f"experiments/{name}/runs/canonical/run/resolved.yaml",
            ),
        ),
        StageArtifactRef(stage_id=f"build_{name}", artifact_name=name),
        path=f"inputs/{name}",
        data_role="training",
    )


def test_gene_family_uses_hgnc_identity_and_catalog_order() -> None:
    """Join raw HGNC and UniProt annotations without using retained derived rows."""
    catalog = _catalog(3)
    hgnc = json.dumps(
        {
            "response": {
                "docs": [
                    {"hgnc_id": "HGNC:1", "symbol": "G1", "gene_group": ["Kinases"]},
                    {
                        "hgnc_id": "HGNC:2",
                        "symbol": "G2",
                        "gene_group": ["Transcription factors"],
                    },
                    {"hgnc_id": "HGNC:3", "symbol": "G3", "gene_group": []},
                ]
            }
        }
    ).encode()
    requests = cast(
        UniProtFeatureRequestManifest,
        SimpleNamespace(
            gene_accessions=(
                SimpleNamespace(hgnc_id="HGNC:1", accessions=("A1",)),
                SimpleNamespace(hgnc_id="HGNC:2", accessions=("A2",)),
                SimpleNamespace(hgnc_id="HGNC:3", accessions=()),
            )
        ),
    )
    rows = (
        UniProtFeatureRow(
            accession="A1",
            molecular_functions=("kinase activity [GO:0001]",),
            biological_processes=(),
            cellular_components=(),
            keywords=("Activator",),
            pfam_ids=(),
            interpro_ids=(),
        ),
        UniProtFeatureRow(
            accession="A2",
            molecular_functions=("DNA binding [GO:0002]",),
            biological_processes=(),
            cellular_components=(),
            keywords=(),
            pfam_ids=(),
            interpro_ids=(),
        ),
    )

    result = build_gene_family(
        catalog,
        hgnc,
        requests,
        rows,
        GeneFamilyConfig(
            maximum_document_fraction=1.0,
            maximum_go_dimensions=10,
            disambiguation_buckets=8,
            maximum_active_per_gene=8,
        ),
    )

    assert result.hgnc_ids == ("HGNC:1", "HGNC:2", "HGNC:3")
    assert result.mask.tolist() == [True, True, True]
    assert result.matrix[0, 0] == 1.0
    assert result.matrix[1, 1] == 1.0
    assert "feature:GOF:GO:0001" in result.metadata.columns


def test_subcellular_resolves_aliases_and_applies_evidence_threshold() -> None:
    """Resolve provider labels once and retain the historical 21-column encoding."""
    source = (
        "x\tOLD1\tx\tnucleus\t5.0\n"
        "x\tG1\tx\tcytosol\t3.0\n"
        "x\tG2\tx\tmitochondrion\t2.0\n"
        "x\tUNKNOWN\tx\tnucleus\t5.0\n"
    )

    result = build_subcellular(_catalog(3), source, SubcellularConfig())

    assert result.matrix.shape == (3, 21)
    assert result.mask.tolist() == [True, True, False]
    assert result.matrix[0].sum() == 3.0
    assert result.matrix[1, 10] == 1.0
    assert result.metadata.unresolved_labels == ("UNKNOWN",)


def test_hallmark_builds_source_ordered_membership_and_rejects_missing_sets() -> None:
    """Preserve the pinned GMT order while joining members through the catalog."""
    gmt = "HALLMARK_A\tdesc\tG1\tOLD1\tG2\nHALLMARK_B\tdesc\tG3\n"
    config = PathwayHallmarkConfig(expected_pathway_count=2)

    result = build_pathway_hallmark(_catalog(3), gmt, config)

    assert result.metadata.columns == ("HALLMARK_A", "HALLMARK_B")
    assert result.matrix.tolist() == [[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
    with pytest.raises(ValueError, match="pathway count"):
        build_pathway_hallmark(
            _catalog(3),
            gmt,
            PathwayHallmarkConfig(expected_pathway_count=50),
        )


def test_joung_builder_streams_controls_and_signed_tf_responses(tmp_path: Path) -> None:
    """Turn TF and control cell means into signed canonical response rows."""
    path = tmp_path / "joung.h5ad"
    obs = pd.DataFrame(
        {"TF": ["screen-GFP", "screen-MCHERRY", "screen-G1", "screen-G1"]},
        index=pd.Index(["c1", "c2", "c3", "c4"]),
    )
    var = pd.DataFrame(index=pd.Index(["G1", "G2", "G3"]))
    values = np.asarray(
        [[0.0, 1.0, 1.0], [0.0, 1.0, 1.0], [2.0, 3.0, 0.0], [2.0, 3.0, 0.0]],
        dtype=np.float32,
    )
    ad.AnnData(X=values, obs=obs, var=var).write_h5ad(path)

    result = build_joung_tfatlas(
        _catalog(3),
        path,
        JoungAtlasConfig(minimum_cells=2, response_threshold=0.5, row_chunk_size=2),
    )

    assert result.mask.tolist() == [True, False, False]
    assert result.matrix[0].tolist() == [0.0, 1.0, -1.0]


def test_family64_is_repeatable_and_rejects_row_substitution() -> None:
    """Bind source outputs by canonical row identity before deterministic reduction."""
    catalog = _catalog()
    source_names = Family64Config(dimensions=64).source_names
    blocks = {}
    for source_index, name in enumerate(source_names):
        matrix = np.zeros((70, 10), dtype=np.float32)
        for row in range(70):
            matrix[row, (row + source_index) % 10] = float(source_index + 1)
        blocks[name] = build_pathway_hallmark(
            catalog,
            "\n".join(f"{name}_{column}\tdesc\tG{column + 1}" for column in range(10)),
            PathwayHallmarkConfig(expected_pathway_count=10),
        )
    config = Family64Config(dimensions=64)

    first = assemble_family64(catalog, blocks, config)
    second = assemble_family64(catalog, blocks, config)

    assert first.matrix.shape == (70, 64)
    assert np.array_equal(first.matrix, second.matrix)
    assert compare_baselines(first, repeated_modern=second).classification == (
        "repeated_modern_baseline"
    )
    different_repeat = type(second)(
        matrix=second.matrix.copy(),
        mask=second.mask,
        hgnc_ids=second.hgnc_ids,
        metadata=second.metadata,
    )
    different_repeat.matrix[0, 0] += 1.0
    assert (
        compare_baselines(first, repeated_modern=different_repeat).classification
        == "repeat_mismatch"
    )
    bad = dict(blocks)
    changed = bad["corum"]
    bad["corum"] = type(changed)(
        matrix=changed.matrix,
        mask=changed.mask,
        hgnc_ids=tuple(reversed(changed.hgnc_ids)),
        metadata=changed.metadata,
    )
    with pytest.raises(ValueError, match="row axis"):
        assemble_family64(catalog, bad, config)


def test_plan_binds_builder_outputs_as_future_inputs(tmp_path: Path) -> None:
    """Make the final assembler consume stage outputs instead of hidden local files."""

    def artifact(name: str):
        return _artifact(tmp_path, name)

    experiment = declare_noninteraction_family64_experiment(
        gene_catalog=artifact("gene_catalog"),
        hgnc_complete_set=artifact("hgnc_complete_set"),
        request_manifest=artifact("request_manifest"),
        source_index=artifact("source_index"),
        response_chunks={"chunk_000": artifact("chunk_000")},
        jensen_compartments=artifact("jensen_compartments"),
        joung_h5ad=artifact("joung_h5ad"),
        hallmark_gmt=artifact("hallmark_gmt"),
        protein_domains=artifact("protein_domains"),
        corum=artifact("corum"),
        ppi_spectral=artifact("ppi_spectral"),
    )

    assembler = experiment.variants["canonical"].stages[
        "assemble_family64_noninteraction"
    ]
    assert isinstance(assembler.spec, BuildSpecDraft)
    assert isinstance(assembler.spec.inputs["gene_family"], StageDraftOutputRef)
    assert isinstance(assembler.spec.inputs["subcellular"], StageDraftOutputRef)
    assert isinstance(assembler.spec.inputs["joung_tfatlas"], StageDraftOutputRef)
    assert isinstance(assembler.spec.inputs["pathway_hallmark"], StageDraftOutputRef)


def test_legacy_comparison_rows_are_resolved_and_reordered(tmp_path: Path) -> None:
    """Compare retained symbol-keyed arrays without making symbols the new row identity."""
    path = tmp_path / "legacy.npz"
    with path.open("wb") as stream:
        np.savez_compressed(
            stream,
            E=np.asarray([[2.0], [1.0], [3.0]], dtype=np.float32),
            mask=np.asarray([True, True, False]),
            pert_names=np.asarray(["G2", "OLD1", "G3"], dtype=object),
        )

    result = load_prior_build(path, catalog=_catalog(3))

    assert result.hgnc_ids == ("HGNC:1", "HGNC:2", "HGNC:3")
    assert result.matrix[:, 0].tolist() == [1.0, 2.0, 3.0]
