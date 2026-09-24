"""Verify the graph-convolutional family64 producer."""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import numpy as np
import yaml
from viper.artifacts import StageArtifactRef
from viper.authoring import BuildSpecDraft, run_artifact
from viper.references import LocalFileRef, ResolvedRunRef

from rico.commands.family64_gnn import _graph_family64_sources_from_multiplex_run
from rico.identifiers import GeneCatalog, GeneIdentity
from rico.plans.priors.family64_gnn import (
    GraphFamily64SourceArtifacts,
    declare_graph_family64_experiment,
)
from rico.priors.family64 import PriorBuild, PriorBuildMetadata
from rico.priors.family64_gnn import Family64GNNConfig, assemble_family64_gnn


def _catalog(count: int = 12) -> GeneCatalog:
    return GeneCatalog(
        genes=tuple(
            GeneIdentity(
                hgnc_id=f"HGNC:{index}",
                symbol=f"G{index}",
                ensembl_gene_id=f"ENSG{index:011d}",
                entrez_gene_id=str(index),
                biotype="gene with protein product",
            )
            for index in range(1, count + 1)
        )
    )


def _prior(catalog: GeneCatalog, name: str, width: int) -> PriorBuild:
    rng = np.random.default_rng(abs(hash(name)) % 2**32)
    matrix = rng.normal(size=(len(catalog.genes), width)).astype(np.float32)
    return PriorBuild(
        matrix=matrix,
        mask=np.ones(len(catalog.genes), dtype=bool),
        hgnc_ids=tuple(gene.hgnc_id for gene in catalog.genes),
        metadata=PriorBuildMetadata(
            prior_id=name,
            hgnc_ids=tuple(gene.hgnc_id for gene in catalog.genes),
            columns=tuple(f"{name}_{index}" for index in range(width)),
            covered_gene_count=len(catalog.genes),
            unresolved_labels=(),
            transformation={},
            matrix_sha256="a" * 64,
            mask_sha256="b" * 64,
        ),
    )


def _artifact(tmp_path: Path, name: str) -> Any:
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


def _external_input_spec(path: Path) -> dict[str, Any]:
    return {
        "kind": "external",
        "source": {"kind": "local", "path": str(path)},
        "data_role": "training",
    }


def test_graph_family64_emits_frozen_split_schema(tmp_path: Path) -> None:
    """Train the graph encoder without hold targets and preserve split labels."""
    catalog = _catalog()
    source_names = (
        "gene_family",
        "protein_domains",
        "subcellular",
        "corum",
        "pathway_hallmark",
        "ppi_spectral",
        "grn_ppr_src",
        "grn_ppr_snk",
        "grn_ripple",
    )
    blocks = {
        name: _prior(
            catalog, name, len(catalog.genes) if name == "joung_tfatlas" else 5
        )
        for name in (*source_names, "joung_tfatlas")
    }
    split_identity = tmp_path / "split_identity.npz"
    coefficient_targets = tmp_path / "coefficients.npz"
    np.savez_compressed(
        split_identity,
        perts_fit=np.asarray([f"G{index}" for index in range(1, 8)], dtype=object),
        perts_tune=np.asarray(["G8", "G9"], dtype=object),
        perts_hold=np.asarray(["G10", "G11", "G12"], dtype=object),
    )
    rng = np.random.default_rng(7)
    np.savez_compressed(
        coefficient_targets,
        coefficient_targets_fit=rng.normal(size=(7, 10)).astype(np.float32),
        coefficient_targets_tune=rng.normal(size=(2, 10)).astype(np.float32),
        perts_fit=np.asarray([f"G{index}" for index in range(1, 8)], dtype=object),
        perts_tune=np.asarray(["G8", "G9"], dtype=object),
    )

    result = assemble_family64_gnn(
        catalog,
        blocks,
        split_identity,
        coefficient_targets,
        Family64GNNConfig(
            dimensions=4,
            source_names=source_names,
            input_projection_dim=8,
            hidden_dims=(8,),
            dropout=0.0,
            max_epochs=3,
            patience=2,
            graph_top_k=3,
            device="cpu",
        ),
    )

    assert result.family64.features["fit"].shape == (7, 4)
    assert result.family64.features["tune"].shape == (2, 4)
    assert result.family64.features["hold_proxy"].shape == (3, 4)
    assert result.family64.labels["hold_proxy"] == ("G10", "G11", "G12")
    assert result.family64.metadata.target_mode == "direct_whiten_svd64"
    assert result.graph_metadata["encoder"] == "simplified_graph_convolution"
    assert np.isfinite(result.family64.features["hold_proxy"]).all()


def test_graph_family64_plan_preserves_multiplex_stage_contract(tmp_path: Path) -> None:
    """Expose the stage and artifact names consumed by the Hopfield command."""

    def artifact(name: str) -> Any:
        return _artifact(tmp_path, name)

    experiment = declare_graph_family64_experiment(
        GraphFamily64SourceArtifacts(
            gene_catalog=artifact("gene_catalog"),
            gene_family=artifact("gene_family"),
            protein_domains=artifact("protein_domains"),
            subcellular=artifact("subcellular"),
            corum=artifact("corum"),
            pathway_hallmark=artifact("pathway_hallmark"),
            ppi_spectral=artifact("ppi_spectral"),
            joung_tfatlas=artifact("joung_tfatlas"),
            split_identity=artifact("split_identity"),
            coefficient_targets=artifact("coefficient_targets"),
            grn_ppr_src=artifact("grn_ppr_src"),
            grn_ppr_snk=artifact("grn_ppr_snk"),
            grn_ripple=artifact("grn_ripple"),
            curated_grn_edges=artifact("curated_grn_edges"),
        ),
        config=Family64GNNConfig(
            grn_source="union",
            source_names=(
                "gene_family",
                "protein_domains",
                "subcellular",
                "corum",
                "pathway_hallmark",
                "ppi_spectral",
                "grn_ppr_src",
                "grn_ppr_snk",
                "grn_ripple",
            ),
        ),
    )

    stage = experiment.variants["graph_family64"].stages["build_multiplex_family64"]
    assert isinstance(stage.spec, BuildSpecDraft)
    assert isinstance(stage.spec.config, Family64GNNConfig)
    assert stage.spec.config.grn_source == "union"
    assert set(stage.spec.inputs) == {
        "gene_catalog",
        "gene_family",
        "protein_domains",
        "subcellular",
        "corum",
        "pathway_hallmark",
        "ppi_spectral",
        "joung_tfatlas",
        "split_identity",
        "coefficient_targets",
        "grn_ppr_src",
        "grn_ppr_snk",
        "grn_ripple",
        "curated_grn_edges",
    }


def test_graph_family64_sources_can_reuse_multiplex_stage_inputs(
    tmp_path: Path,
) -> None:
    """Bind graph-family64 inputs from an existing multiplex run directory."""
    run_dir = tmp_path / "experiments" / "multiplex" / "runs" / "canonical" / "run"
    family_stage_dir = run_dir / "stages" / "build_multiplex_family64"
    graph_stage_dir = run_dir / "stages" / "build_multiplex_graph_diffusion"
    family_stage_dir.mkdir(parents=True)
    graph_stage_dir.mkdir(parents=True)
    (run_dir / "resolved.yaml").write_text("kind: run\n", encoding="utf-8")
    input_paths = {
        name: Path("inputs") / f"{name}.dat"
        for name in (
            "gene_catalog",
            "gene_family",
            "protein_domains",
            "subcellular",
            "corum",
            "pathway_hallmark",
            "ppi_spectral",
            "split_identity",
            "coefficient_targets",
            "joung_tfatlas",
            "curated_grn_edges",
        )
    }
    graph_outputs = {
        "ppr_src": Path("family64") / "graph" / "ppr_src.npz",
        "ppr_snk": Path("family64") / "graph" / "ppr_snk.npz",
        "ripple": Path("family64") / "graph" / "ripple.npz",
    }
    for path in input_paths.values():
        target = tmp_path / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("input\n", encoding="utf-8")
    for path in graph_outputs.values():
        target = tmp_path / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("output\n", encoding="utf-8")
    family_stage_dir.joinpath("spec.yaml").write_text(
        yaml.safe_dump(
            {
                "inputs": {
                    name: _external_input_spec(input_paths[name])
                    for name in (
                        "gene_catalog",
                        "gene_family",
                        "protein_domains",
                        "subcellular",
                        "corum",
                        "pathway_hallmark",
                        "ppi_spectral",
                        "split_identity",
                        "coefficient_targets",
                    )
                },
            }
        ),
        encoding="utf-8",
    )
    graph_stage_dir.joinpath("spec.yaml").write_text(
        yaml.safe_dump(
            {
                "inputs": {
                    "joung_tfatlas": _external_input_spec(input_paths["joung_tfatlas"]),
                    "curated_grn_edges": _external_input_spec(
                        input_paths["curated_grn_edges"]
                    ),
                },
                "outputs": {
                    name: {"path": str(path)} for name, path in graph_outputs.items()
                },
            }
        ),
        encoding="utf-8",
    )

    sources = _graph_family64_sources_from_multiplex_run(
        tmp_path, run_dir / "resolved.yaml", grn_source="union"
    )

    assert cast(Any, sources.gene_catalog).path == str(input_paths["gene_catalog"])
    assert cast(Any, sources.joung_tfatlas).path == str(input_paths["joung_tfatlas"])
    assert sources.grn_ppr_src is not None
    assert sources.grn_ppr_snk is not None
    assert sources.grn_ripple is not None
    assert cast(Any, sources.grn_ppr_src).path == str(graph_outputs["ppr_src"])
    assert cast(Any, sources.grn_ppr_snk).path == str(graph_outputs["ppr_snk"])
    assert cast(Any, sources.grn_ripple).path == str(graph_outputs["ripple"])
    assert sources.curated_grn_edges is not None
    assert cast(Any, sources.curated_grn_edges).path == str(
        input_paths["curated_grn_edges"]
    )
