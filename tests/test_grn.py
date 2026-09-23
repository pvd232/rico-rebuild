"""Verify deterministic parsing and selection of K562 regulatory edges."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from viper.artifacts import StageArtifactRef
from viper.authoring import run_artifact
from viper.benchmark import RunArtifactDraft
from viper.config import BuildConfig
from viper.references import LocalFileRef, ResolvedRunRef
from viper.stages import StageContext

from rico.identifiers import GeneCatalog, GeneIdentity
from rico.plans.priors.grn import declare_grn_build_experiment
from rico.priors.grn import (
    RegulatoryEvidence,
    parse_collectri,
    parse_dorothea,
    select_fusion_donor_faithful_mixed,
)
from rico.stages.priors.graph_diffusion import (
    MultiplexGraphConfig,
    _selected_grn_adjacency,
)
from rico.stages.priors.grn import fusion_donor_faithful_mixed


def _dorothea_tsv(*rows: tuple[str, str, str, str, str]) -> str:
    """Encode focused DoRothEA rows in the pinned OmniPath column shape."""
    header = (
        "source_genesymbol\ttarget_genesymbol\tconsensus_stimulation\t"
        "consensus_inhibition\tdorothea_level"
    )
    return "\n".join((header, *("\t".join(row) for row in rows))) + "\n"


def _collectri_row(
    source: str,
    target: str,
    *,
    stimulation: bool = True,
    inhibition: bool = False,
    positive_resources: tuple[str, ...] = (),
    negative_resources: tuple[str, ...] = (),
) -> dict[str, object]:
    """Build one focused record in the current OmniPath CollecTRI shape."""
    return {
        "source_genesymbol": source,
        "target_genesymbol": target,
        "consensus_stimulation": stimulation,
        "consensus_inhibition": inhibition,
        "evidences": {
            "positive": [{"resource": item} for item in positive_resources],
            "negative": [{"resource": item} for item in negative_resources],
        },
    }


def _run_artifact(tmp_path: Path, name: str) -> RunArtifactDraft:
    """Return one completed source-run artifact for plan declarations."""
    artifact_id = name.replace(".", "_")
    return run_artifact(
        ResolvedRunRef(
            sha256="a" * 64,
            bytes=1,
            stored_at=LocalFileRef(
                workspace=tmp_path.resolve(),
                store_id="b" * 32,
                commit="c" * 64,
                path=f"experiments/{name}/runs/canonical/run/resolved.yaml",
            ),
        ),
        StageArtifactRef(
            stage_id=f"download_{artifact_id}",
            artifact_name="source",
        ),
        path=f"inputs/priors/{name}",
        data_role="training",
    )


def _catalog() -> GeneCatalog:
    """Return one focused gene catalog for GRN adjacency tests."""
    return GeneCatalog(
        genes=(
            GeneIdentity(
                hgnc_id="HGNC:1",
                symbol="TF1",
                ensembl_gene_id="ENSG00000000001",
                entrez_gene_id="1",
                biotype="gene with protein product",
            ),
            GeneIdentity(
                hgnc_id="HGNC:2",
                symbol="TARGET",
                ensembl_gene_id="ENSG00000000002",
                entrez_gene_id="2",
                biotype="gene with protein product",
                aliases=("TARGET_ALIAS",),
            ),
            GeneIdentity(
                hgnc_id="HGNC:3",
                symbol="OTHER",
                ensembl_gene_id="ENSG00000000003",
                entrez_gene_id="3",
                biotype="gene with protein product",
            ),
        )
    )


def test_selected_grn_adjacency_supports_curated_and_union_modes(
    tmp_path: Path,
) -> None:
    """Convert curated GRN edges without deleting retained Joung edges."""
    curated_edges = tmp_path / "unsigned_edges.json"
    curated_edges.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "variant": "fusion_donor_faithful_mixed",
                "edges": [
                    {
                        "source_gene": "TF1",
                        "target_gene": "TARGET_ALIAS",
                        "providers": ["collectri"],
                    },
                    {
                        "source_gene": "MISSING",
                        "target_gene": "TARGET",
                        "providers": ["collectri"],
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    joung_matrix = np.zeros((3, 3), dtype=np.float32)
    joung_matrix[2, 1] = -1.0

    curated = _selected_grn_adjacency(
        catalog=_catalog(),
        joung_matrix=joung_matrix,
        curated_edges_path=curated_edges,
        grn_source="curated",
    )
    union = _selected_grn_adjacency(
        catalog=_catalog(),
        joung_matrix=joung_matrix,
        curated_edges_path=curated_edges,
        grn_source="union",
    )

    assert np.array_equal(
        curated,
        np.asarray(
            [
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0],
            ],
            dtype=np.float32,
        ),
    )
    assert np.array_equal(
        union,
        np.asarray(
            [
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
            ],
            dtype=np.float32,
        ),
    )


def test_multiplex_graph_config_accepts_mps_device() -> None:
    """Allow local Apple GPU execution for graph diffusion ablations."""
    config = MultiplexGraphConfig(grn_source="union", device="mps")

    assert config.grn_source == "union"
    assert config.device == "mps"


def test_parse_dorothea_merges_levels_and_orders_edges() -> None:
    """Merge duplicate claims and make the result independent of provider row order."""
    source = _dorothea_tsv(
        (" smad3 ", "jun", "True", "False", "B;D"),
        ("TP53", "CDKN1A", "False", "True", "C"),
        ("SMAD3", "JUN", "1", "0", "A"),
        ("DROP", "AMBIGUOUS", "True", "True", "A"),
    )

    parsed = parse_dorothea(source)

    assert parsed == (
        RegulatoryEvidence(
            source_gene="DROP",
            target_gene="AMBIGUOUS",
            sign=None,
            provider="dorothea_omnipath",
            dorothea_levels=("A",),
        ),
        RegulatoryEvidence(
            source_gene="SMAD3",
            target_gene="JUN",
            sign=1,
            provider="dorothea_omnipath",
            dorothea_levels=("A", "B;D"),
        ),
        RegulatoryEvidence(
            source_gene="TP53",
            target_gene="CDKN1A",
            sign=-1,
            provider="dorothea_omnipath",
            dorothea_levels=("C",),
        ),
    )


def test_parse_collectri_uses_only_evidence_for_the_consensus_sign() -> None:
    """Count resources from the positive or negative bucket selected by consensus."""
    rows = [
        _collectri_row(
            "TP53",
            "CDKN1A",
            stimulation=False,
            inhibition=True,
            positive_resources=("WRONG",),
            negative_resources=("TRRUST", "SIGNOR"),
        ),
        _collectri_row(
            " tp53 ",
            "cdkn1a",
            stimulation=False,
            inhibition=True,
            negative_resources=("TRRUST",),
        ),
        _collectri_row("DROP", "AMBIGUOUS", stimulation=False, inhibition=False),
    ]

    parsed = parse_collectri(json.dumps(rows))

    assert parsed == (
        RegulatoryEvidence(
            source_gene="TP53",
            target_gene="CDKN1A",
            sign=-1,
            provider="collectri",
            evidence_resources=("SIGNOR", "TRRUST"),
        ),
    )


def test_select_fusion_donor_faithful_mixed_applies_each_edge_rule() -> None:
    """Keep broad unsigned coverage while requiring stronger signed evidence."""
    dorothea = parse_dorothea(
        _dorothea_tsv(
            ("A_TF", "SHARED", "True", "False", "A"),
            ("B_TF", "B_TARGET", "False", "True", "B"),
            ("C_TF", "C_TARGET", "True", "False", "C"),
            ("UNSIGNED", "TARGET", "False", "False", "A"),
        )
    )
    collectri = parse_collectri(
        json.dumps(
            [
                _collectri_row(
                    "A_TF",
                    "SHARED",
                    positive_resources=("TRRUST", "SIGNOR"),
                ),
                _collectri_row(
                    "ALL_ONLY",
                    "TARGET",
                    positive_resources=("TRRUST",),
                ),
                _collectri_row(
                    "NO_CURATED",
                    "TARGET",
                    positive_resources=("SIGNALINK", "KEGG"),
                ),
            ]
        )
    )

    selected = select_fusion_donor_faithful_mixed(dorothea, collectri)

    assert [
        (edge.source_gene, edge.target_gene) for edge in selected.unsigned_edges
    ] == [
        ("ALL_ONLY", "TARGET"),
        ("A_TF", "SHARED"),
        ("B_TF", "B_TARGET"),
        ("C_TF", "C_TARGET"),
        ("NO_CURATED", "TARGET"),
        ("UNSIGNED", "TARGET"),
    ]
    assert [
        (edge.source_gene, edge.target_gene, edge.sign)
        for edge in selected.signed_edges
    ] == [
        ("A_TF", "SHARED", 1),
        ("B_TF", "B_TARGET", -1),
    ]
    shared_unsigned = selected.unsigned_edges[1]
    shared_signed = selected.signed_edges[0]
    assert shared_unsigned.providers == ("collectri", "dorothea_omnipath")
    assert shared_unsigned.evidence_resources == ("SIGNOR", "TRRUST")
    assert shared_unsigned.dorothea_levels == ("A",)
    assert shared_signed.providers == ("collectri", "dorothea_omnipath")


def test_parsers_reject_wrong_source_shapes() -> None:
    """Fail before malformed provider bytes can become a partial graph."""
    with pytest.raises(ValueError, match="missing columns"):
        parse_dorothea("source_genesymbol\ttarget_genesymbol\nTP53\tCDKN1A\n")
    with pytest.raises(ValueError, match="top-level array"):
        parse_collectri("{}")
    with pytest.raises(ValueError, match="no regulatory evidence"):
        parse_dorothea(
            "source_genesymbol\ttarget_genesymbol\tconsensus_stimulation\t"
            "consensus_inhibition\tdorothea_level\n"
        )
    with pytest.raises(ValueError, match="no signed regulatory evidence"):
        parse_collectri("[]")


def test_composite_dorothea_level_is_not_an_exact_signed_level() -> None:
    """Exclude A;D and B;D rows from the donor-faithful signed graph."""
    dorothea = parse_dorothea(
        _dorothea_tsv(
            ("COMPOSITE", "TARGET", "True", "False", "A;D"),
            ("EXACT", "TARGET", "True", "False", "A"),
        )
    )
    collectri = parse_collectri(
        json.dumps(
            [
                _collectri_row(
                    "COLLECTRI",
                    "TARGET",
                    positive_resources=("TRRUST", "SIGNOR"),
                )
            ]
        )
    )

    selected = select_fusion_donor_faithful_mixed(dorothea, collectri)

    signed_pairs = {
        (edge.source_gene, edge.target_gene) for edge in selected.signed_edges
    }
    assert ("EXACT", "TARGET") in signed_pairs
    assert ("COMPOSITE", "TARGET") not in signed_pairs


def test_selection_rejects_swapped_provider_records() -> None:
    """Prevent callers from applying one provider's selection rule to another."""
    collectri = parse_collectri(
        json.dumps([_collectri_row("TP53", "CDKN1A", positive_resources=("TRRUST",))])
    )

    with pytest.raises(ValueError, match="expected only dorothea_omnipath"):
        select_fusion_donor_faithful_mixed(collectri, ())


def test_stage_persists_selected_edges_and_counts(tmp_path: Path) -> None:
    """Retain both edge sets and their deterministic summary in one build."""
    dorothea = tmp_path / "dorothea.tsv"
    dorothea.write_text(
        _dorothea_tsv(("A_TF", "TARGET", "True", "False", "A")),
        encoding="utf-8",
    )
    collectri = tmp_path / "collectri.json"
    collectri.write_text(
        json.dumps(
            [
                _collectri_row(
                    "C_TF",
                    "TARGET",
                    positive_resources=("TRRUST", "SIGNOR"),
                )
            ]
        ),
        encoding="utf-8",
    )
    outputs = {
        name: tmp_path / "outputs" / f"{name}.json"
        for name in ("unsigned_edges", "signed_edges", "summary")
    }
    context = StageContext(
        run_id="0" * 26,
        attempt_id=1,
        stage_id="build_fusion_donor_faithful_mixed_grn",
        config=BuildConfig(),
        inputs={"dorothea": dorothea, "collectri": collectri},
        outputs=outputs,
        metrics={},
        numpy_generators={},
    )

    fusion_donor_faithful_mixed(context)

    assert json.loads(outputs["summary"].read_text()) == {
        "schema_version": 1,
        "variant": "fusion_donor_faithful_mixed",
        "unsigned_edge_count": 2,
        "signed_edge_count": 2,
    }
    assert len(json.loads(outputs["unsigned_edges"].read_text())["edges"]) == 2
    assert len(json.loads(outputs["signed_edges"].read_text())["edges"]) == 2
    assert not tuple((tmp_path / "outputs").glob("*.tmp"))


def test_plan_binds_both_completed_source_runs(tmp_path: Path) -> None:
    """Connect the provider receipts to one source-backed GRN build."""
    study = declare_grn_build_experiment(
        dorothea=_run_artifact(tmp_path, "dorothea.tsv"),
        collectri=_run_artifact(tmp_path, "collectri.json"),
    )

    selected = study.variants["canonical"]
    assert tuple(selected.stages) == ("build_fusion_donor_faithful_mixed_grn",)
    graph = selected.stages["build_fusion_donor_faithful_mixed_grn"]
    assert set(graph.spec.inputs) == {"dorothea", "collectri"}
    assert set(graph.spec.outputs.keys()) == {
        "unsigned_edges",
        "signed_edges",
        "summary",
    }
    assert selected.estimator.output_name == "summary"
