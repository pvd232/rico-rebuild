"""Verify source-derived non-interaction priors and deterministic 64D fusion."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import torch
from viper.artifacts import StageArtifactRef
from viper.authoring import BuildSpecDraft, StageDraftOutputRef, run_artifact
from viper.references import LocalFileRef, ResolvedRunRef

from rico.commands.family64 import _execute
from rico.domain.identifiers import UniProtFeatureRequestManifest
from rico.identifiers import GeneCatalog, GeneIdentity
from rico.plans.priors.family64 import (
    Family64BaselineArtifacts,
    Family64SourceArtifacts,
    declare_noninteraction_family64_experiment,
)
from rico.plans.priors.multiplex_diffusion import (
    MultiplexSourceArtifacts,
    declare_multiplex_diffusion_experiment,
)
from rico.priors.family64 import (
    Family64Config,
    GeneFamilyConfig,
    JoungAtlasConfig,
    PathwayHallmarkConfig,
    SubcellularConfig,
    _direct_svd64_coefficient_targets,
    assemble_family64,
    build_gene_family,
    build_joung_tfatlas,
    build_pathway_hallmark,
    build_subcellular,
    compare_family64_baselines,
    load_prior_build,
)
from rico.priors.uniprot import UniProtFeatureRow
from rico.stages.priors.graph_diffusion import MultiplexGraphConfig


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


def test_execute_rejects_failed_viper_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Stop prior-chain execution before a failed run can be used as input."""
    experiment = SimpleNamespace(experiment_id="prior_stage")

    def fake_plan(*args: object, **kwargs: object) -> object:
        return ("plan", args, kwargs)

    def fake_run(selected_plan: object, *, repository_root: Path) -> SimpleNamespace:
        return SimpleNamespace(status="failed")

    monkeypatch.setattr("rico.commands.family64.plan", fake_plan)
    monkeypatch.setattr("rico.commands.family64.execution.run", fake_run)

    with pytest.raises(RuntimeError, match="prior_stage failed: failed"):
        _execute(
            tmp_path,
            cast(Any, experiment),
            cast(Any, object()),
            cast(Any, object()),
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


def test_family64_fits_only_fit_targets_and_preserves_frozen_splits(
    tmp_path: Path,
) -> None:
    """Fit grouped ridge without hold truth and preserve all three split orders."""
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
    split_identity = tmp_path / "core83.npz"
    coefficients = tmp_path / "coefficients.npz"
    fit_labels = np.asarray([f"G{index}" for index in range(1, 65)], dtype=object)
    tune_labels = np.asarray(["G65", "G66", "G67"], dtype=object)
    hold_labels = np.asarray(["G68", "G69", "G70"], dtype=object)
    with split_identity.open("wb") as stream:
        np.savez_compressed(
            stream,
            perts_fit=fit_labels,
            perts_tune=tune_labels,
            perts_hold=hold_labels,
        )
    rng = np.random.default_rng(7)
    with coefficients.open("wb") as stream:
        np.savez_compressed(
            stream,
            C_fit=rng.normal(size=(64, 70)).astype(np.float32),
            C_tune=rng.normal(size=(3, 70)).astype(np.float32),
            perts_fit=fit_labels,
            perts_tune=tune_labels,
        )
    config = Family64Config(dimensions=64)

    first = assemble_family64(catalog, blocks, split_identity, coefficients, config)
    second = assemble_family64(catalog, blocks, split_identity, coefficients, config)

    assert first.features["fit"].shape == (64, 64)
    assert first.features["tune"].shape == (3, 64)
    assert first.features["hold_proxy"].shape == (3, 64)
    assert np.array_equal(first.features["fit"], second.features["fit"])
    assert first.metadata.fit_target_only is True
    assert first.labels["hold_proxy"] == ("G68", "G69", "G70")
    changed_tune = tmp_path / "changed_tune_coefficients.npz"
    with np.load(coefficients, allow_pickle=True) as original:
        with changed_tune.open("wb") as stream:
            np.savez_compressed(
                stream,
                C_fit=original["C_fit"],
                C_tune=np.full((3, 70), 1_000_000.0, dtype=np.float32),
                perts_fit=original["perts_fit"],
                perts_tune=original["perts_tune"],
            )
    tune_substitution = assemble_family64(
        catalog, blocks, split_identity, changed_tune, config
    )
    assert np.array_equal(
        first.features["hold_proxy"], tune_substitution.features["hold_proxy"]
    )
    historical = tmp_path / "historical_family64.npz"
    with historical.open("wb") as stream:
        np.savez_compressed(
            stream,
            family64_fit=first.features["fit"],
            family64_tune=first.features["tune"],
            family64_hold_proxy=first.features["hold_proxy"],
            perts_fit=np.asarray(first.labels["fit"]),
            perts_tune=np.asarray(first.labels["tune"]),
            perts_hold_proxy=np.asarray(first.labels["hold_proxy"]),
        )
    assert (
        compare_family64_baselines(first, historical_path=historical).classification
        == "exact_historical"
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
        assemble_family64(catalog, bad, split_identity, coefficients, config)

    forbidden = tmp_path / "leaking_coefficients.npz"
    with forbidden.open("wb") as stream:
        np.savez_compressed(
            stream,
            C_fit=np.zeros((64, 70), dtype=np.float32),
            C_tune=np.zeros((3, 70), dtype=np.float32),
            C_hold=np.zeros((3, 70), dtype=np.float32),
            perts_fit=fit_labels,
            perts_tune=tune_labels,
        )
    with pytest.raises(ValueError, match="forbidden hold"):
        assemble_family64(catalog, blocks, split_identity, forbidden, config)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_family64_cuda_dual_matches_cpu_primal(tmp_path: Path) -> None:
    """Keep the optimized row-space solve numerically aligned with canonical ridge."""
    catalog = _catalog()
    source_names = Family64Config(dimensions=32).source_names
    blocks = {
        name: build_pathway_hallmark(
            catalog,
            "\n".join(
                f"{name}_{column}\tdesc\tG{column + 1}" for column in range(10)
            ),
            PathwayHallmarkConfig(expected_pathway_count=10),
        )
        for name in source_names
    }
    split_identity = tmp_path / "core83.npz"
    coefficients = tmp_path / "coefficients.npz"
    fit_labels = np.asarray([f"G{index}" for index in range(1, 65)], dtype=object)
    tune_labels = np.asarray(["G65", "G66", "G67"], dtype=object)
    hold_labels = np.asarray(["G68", "G69", "G70"], dtype=object)
    np.savez_compressed(
        split_identity,
        perts_fit=fit_labels,
        perts_tune=tune_labels,
        perts_hold=hold_labels,
    )
    rng = np.random.default_rng(19)
    np.savez_compressed(
        coefficients,
        coefficient_targets_fit=rng.normal(size=(64, 70)).astype(np.float32),
        coefficient_targets_tune=rng.normal(size=(3, 70)).astype(np.float32),
        perts_fit=fit_labels,
        perts_tune=tune_labels,
    )
    base = dict(
        target_mode="direct_svd64",
        dimensions=32,
        ridge_scale=10_000.0,
    )
    cpu = assemble_family64(
        catalog,
        blocks,
        split_identity,
        coefficients,
        Family64Config(**base, compute_device="cpu"),
    )
    cuda = assemble_family64(
        catalog,
        blocks,
        split_identity,
        coefficients,
        Family64Config(**base, compute_device="cuda"),
    )
    for split in ("fit", "tune", "hold_proxy"):
        np.testing.assert_allclose(
            cuda.features[split],
            cpu.features[split],
            rtol=5.0e-4,
            atol=5.0e-5,
        )


def test_family64_direct_svd64_fits_raw_coefficient_svd_targets(
    tmp_path: Path,
) -> None:
    """Fit family64 directly to raw fit+tune coefficient SVD coordinates."""
    catalog = _catalog()
    source_names = Family64Config(dimensions=64).source_names
    blocks = {}
    for source_index, name in enumerate(source_names):
        blocks[name] = build_pathway_hallmark(
            catalog,
            "\n".join(f"{name}_{column}\tdesc\tG{column + 1}" for column in range(10)),
            PathwayHallmarkConfig(expected_pathway_count=10),
        )
    split_identity = tmp_path / "core83.npz"
    coefficients = tmp_path / "coefficients.npz"
    fit_labels = np.asarray([f"G{index}" for index in range(1, 65)], dtype=object)
    tune_labels = np.asarray(["G65", "G66", "G67"], dtype=object)
    hold_labels = np.asarray(["G68", "G69", "G70"], dtype=object)
    with split_identity.open("wb") as stream:
        np.savez_compressed(
            stream,
            perts_fit=fit_labels,
            perts_tune=tune_labels,
            perts_hold=hold_labels,
        )
    rng = np.random.default_rng(11)
    with coefficients.open("wb") as stream:
        np.savez_compressed(
            stream,
            coefficient_targets_fit=rng.normal(size=(64, 70)).astype(np.float32),
            coefficient_targets_tune=rng.normal(size=(3, 70)).astype(np.float32),
            perts_fit=fit_labels,
            perts_tune=tune_labels,
        )

    result = assemble_family64(
        catalog,
        blocks,
        split_identity,
        coefficients,
        Family64Config(target_mode="direct_svd64", dimensions=64),
    )

    assert result.metadata.target_mode == "direct_svd64"
    assert result.metadata.coefficient_width == 70
    assert result.features["fit"].shape == (64, 64)
    assert result.features["tune"].shape == (3, 64)
    assert result.features["hold_proxy"].shape == (3, 64)
    assert np.isfinite(result.metadata.tune_coefficient_row_correlation)


def test_family64_direct_whiten_svd64_scales_target_coordinates(
    tmp_path: Path,
) -> None:
    """Fit family64 directly to whitened fit+tune coefficient SVD coordinates."""
    catalog = _catalog()
    source_names = Family64Config(dimensions=64).source_names
    blocks = {}
    for name in source_names:
        blocks[name] = build_pathway_hallmark(
            catalog,
            "\n".join(f"{name}_{column}\tdesc\tG{column + 1}" for column in range(10)),
            PathwayHallmarkConfig(expected_pathway_count=10),
        )
    split_identity = tmp_path / "core83.npz"
    coefficients = tmp_path / "coefficients.npz"
    fit_labels = np.asarray([f"G{index}" for index in range(1, 65)], dtype=object)
    tune_labels = np.asarray(["G65", "G66", "G67"], dtype=object)
    hold_labels = np.asarray(["G68", "G69", "G70"], dtype=object)
    with split_identity.open("wb") as stream:
        np.savez_compressed(
            stream,
            perts_fit=fit_labels,
            perts_tune=tune_labels,
            perts_hold=hold_labels,
        )
    rng = np.random.default_rng(13)
    with coefficients.open("wb") as stream:
        np.savez_compressed(
            stream,
            coefficient_targets_fit=rng.normal(size=(64, 70)).astype(np.float32),
            coefficient_targets_tune=rng.normal(size=(3, 70)).astype(np.float32),
            perts_fit=fit_labels,
            perts_tune=tune_labels,
        )

    raw = assemble_family64(
        catalog,
        blocks,
        split_identity,
        coefficients,
        Family64Config(target_mode="direct_svd64", dimensions=64),
    )
    whitened = assemble_family64(
        catalog,
        blocks,
        split_identity,
        coefficients,
        Family64Config(target_mode="direct_whiten_svd64", dimensions=64),
    )

    assert whitened.metadata.target_mode == "direct_whiten_svd64"
    assert whitened.metadata.coefficient_width == 70
    assert whitened.features["fit"].shape == (64, 64)
    assert whitened.features["tune"].shape == (3, 64)
    assert not np.array_equal(whitened.features["fit"], raw.features["fit"])
    assert np.isfinite(whitened.metadata.tune_coefficient_row_correlation)


def test_direct_whiten_svd64_matches_scratch_float32_centering() -> None:
    rng = np.random.default_rng(17)
    coefficients = {
        "fit": rng.normal(size=(68, 75)).astype(np.float32),
        "tune": rng.normal(size=(7, 75)).astype(np.float32),
        "hold_proxy": rng.normal(size=(5, 75)).astype(np.float32),
    }
    basis_rows = np.concatenate([coefficients["fit"], coefficients["tune"]], axis=0)
    mean = basis_rows.mean(axis=0, keepdims=True)
    centered = basis_rows - mean
    _, singular, vt = np.linalg.svd(centered.astype(np.float64), full_matrices=False)
    basis = vt[:64].T.astype(np.float32)
    scale = np.maximum(singular[:64].astype(np.float32), 1.0e-6)

    targets = _direct_svd64_coefficient_targets(coefficients, 64, whiten=True)

    assert np.array_equal(
        targets["fit"],
        ((coefficients["fit"] - mean) @ basis / scale).astype(np.float32),
    )
    assert np.array_equal(
        targets["tune"],
        ((coefficients["tune"] - mean) @ basis / scale).astype(np.float32),
    )


def test_plan_binds_builder_outputs_as_future_inputs(tmp_path: Path) -> None:
    """Make the final assembler consume stage outputs instead of hidden local files."""

    def artifact(name: str):
        return _artifact(tmp_path, name)

    experiment = declare_noninteraction_family64_experiment(
        Family64SourceArtifacts(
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
            split_identity=artifact("core83"),
            coefficient_targets=artifact("coefficient_targets"),
        )
    )

    assembler = experiment.variants["canonical"].stages[
        "assemble_family64_noninteraction"
    ]
    assert isinstance(assembler.spec, BuildSpecDraft)
    assert isinstance(assembler.spec.inputs["gene_family"], StageDraftOutputRef)
    assert isinstance(assembler.spec.inputs["subcellular"], StageDraftOutputRef)
    assert isinstance(assembler.spec.inputs["joung_tfatlas"], StageDraftOutputRef)
    assert isinstance(assembler.spec.inputs["pathway_hallmark"], StageDraftOutputRef)
    assert "split_identity" in assembler.spec.inputs
    assert "coefficient_targets" in assembler.spec.inputs


def test_multiplex_plan_binds_curated_grn_edges_when_declared(
    tmp_path: Path,
) -> None:
    """Let the multiplex diffusion stage replace or union Joung with curated GRN."""

    def artifact(name: str):
        return _artifact(tmp_path, name)

    experiment = declare_multiplex_diffusion_experiment(
        MultiplexSourceArtifacts(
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
            curated_grn_edges=artifact("curated_grn_edges"),
        ),
        diffusion_config=MultiplexGraphConfig(grn_source="union"),
    )

    diffusion = experiment.variants["multiplex_closed_form"].stages[
        "build_multiplex_graph_diffusion"
    ]

    assert isinstance(diffusion.spec, BuildSpecDraft)
    assert isinstance(diffusion.spec.config, MultiplexGraphConfig)
    assert diffusion.spec.config.grn_source == "union"
    assert set(diffusion.spec.inputs) == {
        "gene_catalog",
        "gene_family",
        "ppi_spectral",
        "joung_tfatlas",
        "curated_grn_edges",
    }


def test_plan_labels_modern_repeat_inputs_separately_from_history(
    tmp_path: Path,
) -> None:
    """Keep reproducibility evidence distinct from historical parity evidence."""

    def artifact(name: str):
        return _artifact(tmp_path, name)

    experiment = declare_noninteraction_family64_experiment(
        Family64SourceArtifacts(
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
            split_identity=artifact("core83"),
            coefficient_targets=artifact("coefficient_targets"),
        ),
        Family64BaselineArtifacts(
            gene_family_repeated=artifact("repeat_gene_family"),
            subcellular_repeated=artifact("repeat_subcellular"),
            pathway_hallmark_repeated=artifact("repeat_pathway_hallmark"),
        ),
    )

    stages = experiment.variants["canonical"].stages
    for stage_id in (
        "build_gene_family",
        "build_subcellular",
        "build_pathway_hallmark",
    ):
        spec = stages[stage_id].spec
        assert isinstance(spec, BuildSpecDraft)
        assert "repeated_modern" in spec.inputs
        assert "historical" not in spec.inputs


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
