"""Verify the distinct K562 immediate-early, control, and response panels."""

import zipfile
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest

from rico.cell_types.k562.atlas import CellQcRecord
from rico.cell_types.k562.gene_panels import (
    CORE_IMMEDIATE_EARLY_GENES,
    ImmediateEarlyGeneSet,
    build_control_program_panel,
    build_immediate_early_gene_set,
    build_response_program_panel,
    ordered_values_sha256,
)
from rico.plans.k562.gene_panels import (
    GEARS_K562_ARCHIVE_SHA256,
    GEARS_K562_POLICY,
    GEARS_K562_REQUEST,
    declare_control_program_panel_experiment,
    declare_gene_panel_build_experiment,
    declare_gene_panel_experiment,
    declare_gears_download_experiment,
)
from viper.artifacts import StageArtifactRef
from viper.authoring import run_artifact
from viper.references import LocalFileRef, ResolvedRunRef


def _write_panel_atlas(path: Path, *, treated_offset: int = 0) -> CellQcRecord:
    """Write raw counts with excluded genes and separable control/treated cells."""
    rng = np.random.default_rng(17)
    excluded_symbols = (
        "MT-CO1",
        "RPL3",
        "RPS4X",
        "HBA1",
        "HBG1",
        "MALAT1",
        "FOS",
        "JUNB",
    )
    eligible_symbols = tuple(f"GENE{index}" for index in range(24))
    symbols = (*excluded_symbols, *eligible_symbols)
    means = np.linspace(1.0, 30.0, len(symbols))
    counts = rng.poisson(means, size=(48, len(symbols))).astype(np.float32)
    counts[24:] += treated_offset
    cell_ids = tuple(f"cell-{index}" for index in range(48))
    atlas = ad.AnnData(
        X=counts,
        obs=pd.DataFrame(
            {
                "gene": ["non-targeting"] * 24 + ["PERT1"] * 24,
            },
            index=pd.Index(cell_ids, name="cell_barcode"),
        ),
        var=pd.DataFrame(
            {
                "gene_name": symbols,
                "chr": ["chrM", *["chr1"] * (len(symbols) - 1)],
            },
            index=pd.Index(
                [f"ENSG{index:011d}" for index in range(len(symbols))],
                name="gene_id",
            ),
        ),
    )
    atlas.write_h5ad(path)
    return CellQcRecord(
        source_cells=48,
        selected_cells=48,
        selected_indices=tuple(range(48)),
        selected_cell_ids=cell_ids,
        mitochondrial_ceiling_percent=15.0,
        median_absolute_deviations=5.0,
        bounds={},
    )


def _run_ref(tmp_path: Path, marker: str) -> ResolvedRunRef:
    """Return one deterministic completed-run reference for plan tests."""
    return ResolvedRunRef(
        sha256=marker * 64,
        bytes=1,
        stored_at=LocalFileRef(
            workspace=tmp_path.resolve(),
            store_id="b" * 32,
            commit="c" * 64,
            path=f"experiments/{marker}/runs/canonical/run/resolved.yaml",
        ),
    )


def _write_gears_archive(
    archive_path: Path,
    raw_path: Path,
    response_indices: tuple[int, ...],
) -> tuple[str, ...]:
    """Write a small official-layout GEARS archive from selected atlas genes."""
    raw = ad.read_h5ad(raw_path)
    gene_ids = tuple(str(raw.var_names[index]) for index in response_indices)
    symbols = tuple(str(raw.var.iloc[index]["gene_name"]) for index in response_indices)
    benchmark = ad.AnnData(
        X=np.zeros((2, len(gene_ids)), dtype=np.float32),
        var=pd.DataFrame(
            {"gene_name": symbols},
            index=pd.Index(gene_ids, name="gene_id"),
        ),
    )
    benchmark_path = archive_path.parent / "perturb_processed.h5ad"
    benchmark.write_h5ad(benchmark_path)
    with zipfile.ZipFile(archive_path, mode="w") as archive:
        archive.write(
            benchmark_path,
            arcname="replogle_k562_essential/perturb_processed.h5ad",
        )
    benchmark_path.unlink()
    return gene_ids


def test_freezes_the_retained_core_immediate_early_genes() -> None:
    """Persist the exact 12-gene legacy sequence and reject a changed digest."""
    record = build_immediate_early_gene_set()

    assert record.symbols == CORE_IMMEDIATE_EARLY_GENES
    assert len(record.symbols) == 12
    assert record.source_commit == "83af6df07a3958307b33bcd80b93592e80acbe51"
    with pytest.raises(ValueError, match="digest"):
        ImmediateEarlyGeneSet.model_validate(
            {**record.model_dump(), "symbols_sha256": "0" * 64}
        )


def test_builds_ieg_excluded_control_program_panel(tmp_path: Path) -> None:
    """Fit only selected controls and retain ranked Seurat v3 statistics."""
    raw = tmp_path / "raw.h5ad"
    qc_record = _write_panel_atlas(raw)

    panel = build_control_program_panel(
        raw,
        qc_record,
        build_immediate_early_gene_set(),
        n_top_genes=5,
    )

    assert panel.method == "scanpy.pp.highly_variable_genes"
    assert panel.flavor == "seurat_v3"
    assert panel.fitted_cell_count == 24
    assert panel.source_gene_count == 32
    assert panel.eligible_gene_count == 24
    assert panel.selected_gene_count == 5
    assert len(panel.variability) == 24
    assert tuple(item.rank for item in panel.variability if item.rank is not None) != ()
    assert set(panel.selected_gene_symbols).isdisjoint(
        {"MT-CO1", "RPL3", "RPS4X", "HBA1", "HBG1", "MALAT1", "FOS", "JUNB"}
    )
    reasons = {item.symbol: set(item.reasons) for item in panel.excluded_genes}
    assert reasons["MT-CO1"] == {"mitochondrial"}
    assert reasons["RPL3"] == {"ribosomal"}
    assert reasons["HBA1"] == {"globin"}
    assert reasons["MALAT1"] == {"malat1"}
    assert reasons["FOS"] == {"core_immediate_early"}


def test_treated_expression_cannot_change_control_panel(tmp_path: Path) -> None:
    """Prove that HVG fitting reads selected non-targeting cells only."""
    first = tmp_path / "first.h5ad"
    second = tmp_path / "second.h5ad"
    first_qc = _write_panel_atlas(first, treated_offset=0)
    second_qc = _write_panel_atlas(second, treated_offset=10_000)
    ieg = build_immediate_early_gene_set()

    first_panel = build_control_program_panel(first, first_qc, ieg, n_top_genes=5)
    second_panel = build_control_program_panel(second, second_qc, ieg, n_top_genes=5)

    assert first_panel.selected_gene_ids == second_panel.selected_gene_ids
    assert first_panel.selected_gene_ids_sha256 == second_panel.selected_gene_ids_sha256
    assert first_panel.variability == second_panel.variability


def test_rebuilds_ordered_gears_response_panel_and_retains_iegs(
    tmp_path: Path,
) -> None:
    """Join the official GEARS order by Ensembl ID without excluding response IEGs."""
    raw = tmp_path / "raw.h5ad"
    qc_record = _write_panel_atlas(raw)
    ieg = build_immediate_early_gene_set()
    control = build_control_program_panel(raw, qc_record, ieg, n_top_genes=5)
    response_indices = (8, 6, 12, 7, 15)
    archive = tmp_path / "gears.zip"
    gene_ids = _write_gears_archive(archive, raw, response_indices)

    response = build_response_program_panel(
        archive,
        raw,
        ieg,
        control,
        archive_member="replogle_k562_essential/perturb_processed.h5ad",
        expected_gene_count=len(gene_ids),
        expected_gene_ids_sha256=ordered_values_sha256(gene_ids),
        source_archive_sha256="a" * 64,
    )

    assert tuple(gene.ensembl_gene_id for gene in response.genes) == gene_ids
    assert response.core_immediate_early_genes_present == ("FOS", "JUNB")
    assert response.gene_ids_sha256 == ordered_values_sha256(gene_ids)
    assert response.control_program_overlap_gene_ids == tuple(
        gene_id for gene_id in control.selected_gene_ids if gene_id in set(gene_ids)
    )


def test_rejects_changed_gears_response_order(tmp_path: Path) -> None:
    """Reject a benchmark whose ordered Ensembl axis differs from the pinned digest."""
    raw = tmp_path / "raw.h5ad"
    qc_record = _write_panel_atlas(raw)
    ieg = build_immediate_early_gene_set()
    control = build_control_program_panel(raw, qc_record, ieg, n_top_genes=5)
    archive = tmp_path / "gears.zip"
    gene_ids = _write_gears_archive(archive, raw, (6, 7, 8))

    with pytest.raises(ValueError, match="pinned axis"):
        build_response_program_panel(
            archive,
            raw,
            ieg,
            control,
            archive_member="replogle_k562_essential/perturb_processed.h5ad",
            expected_gene_count=len(gene_ids),
            expected_gene_ids_sha256="0" * 64,
            source_archive_sha256="a" * 64,
        )


def test_panel_plan_consumes_verified_atlas_and_cell_selection(tmp_path: Path) -> None:
    """Connect the IEG record and prior-run artifacts without copying their bytes."""
    raw_atlas = run_artifact(
        _run_ref(tmp_path, "a"),
        StageArtifactRef(stage_id="download_k562_gwps", artifact_name="raw_atlas"),
        path="inputs/k562/raw.h5ad",
        data_role="training",
    )
    cell_qc = run_artifact(
        _run_ref(tmp_path, "d"),
        StageArtifactRef(stage_id="select_cells", artifact_name="cell_qc"),
        path="inputs/k562/cell_qc.json",
        data_role="training",
    )

    study = declare_control_program_panel_experiment(
        raw_atlas=raw_atlas,
        cell_qc=cell_qc,
    )
    selected = study.variants["canonical"]

    assert tuple(selected.stages) == (
        "freeze_immediate_early_genes",
        "build_control_program_panel",
    )
    panel_stage = selected.stages["build_control_program_panel"]
    assert panel_stage.spec.inputs["raw_atlas"] == raw_atlas
    assert panel_stage.spec.inputs["cell_qc"] == cell_qc
    assert selected.estimator.output_name == "control_program_panel"


def test_declares_the_pinned_official_gears_download() -> None:
    """Pin the GEARS archive byte count, digest, and bounded retrieval policy."""
    study = declare_gears_download_experiment()
    selected = study.variants["harvard_dataverse_7458695"]

    assert str(GEARS_K562_REQUEST.url) == (
        "https://dataverse.harvard.edu/api/access/datafile/7458695"
    )
    assert GEARS_K562_REQUEST.expected_body_bytes == 669_703_049
    assert GEARS_K562_REQUEST.expected_body_sha256 == GEARS_K562_ARCHIVE_SHA256
    assert GEARS_K562_POLICY.max_body_bytes == 669_703_049
    assert tuple(selected.stages) == ("download_gears_k562",)
    assert selected.estimator.output_name == "gears_archive"


def test_gene_panel_build_emits_two_distinct_outputs(tmp_path: Path) -> None:
    """Build control and response panels once from three verified prior runs."""
    raw_atlas = run_artifact(
        _run_ref(tmp_path, "a"),
        StageArtifactRef(stage_id="download_k562_gwps", artifact_name="raw_atlas"),
        path="inputs/k562/raw.h5ad",
        data_role="training",
    )
    cell_qc = run_artifact(
        _run_ref(tmp_path, "d"),
        StageArtifactRef(stage_id="select_cells", artifact_name="cell_qc"),
        path="inputs/k562/cell_qc.json",
        data_role="training",
    )
    gears_archive = run_artifact(
        _run_ref(tmp_path, "e"),
        StageArtifactRef(stage_id="download_gears_k562", artifact_name="gears_archive"),
        path="inputs/k562/replogle_k562_essential.zip",
        data_role="training",
    )

    study = declare_gene_panel_build_experiment(
        raw_atlas=raw_atlas,
        cell_qc=cell_qc,
        gears_archive=gears_archive,
    )
    selected = study.variants["canonical"]
    panels = selected.stages["build_gene_panels"]

    assert tuple(selected.stages) == (
        "freeze_immediate_early_genes",
        "build_gene_panels",
    )
    assert panels.spec.inputs["raw_atlas"] == raw_atlas
    assert panels.spec.inputs["cell_qc"] == cell_qc
    assert panels.spec.inputs["gears_archive"] == gears_archive
    assert {name for name, _ in panels.spec.outputs} == {
        "control_program_panel",
        "response_program_panel",
    }
    assert selected.estimator.output_name == "response_program_panel"


def test_complete_gene_panel_plan_downloads_then_builds(tmp_path: Path) -> None:
    """Connect the official source download to the one two-panel build stage."""
    raw_atlas = run_artifact(
        _run_ref(tmp_path, "a"),
        StageArtifactRef(stage_id="download_k562_gwps", artifact_name="raw_atlas"),
        path="inputs/k562/raw.h5ad",
        data_role="training",
    )
    cell_qc = run_artifact(
        _run_ref(tmp_path, "d"),
        StageArtifactRef(stage_id="select_cells", artifact_name="cell_qc"),
        path="inputs/k562/cell_qc.json",
        data_role="training",
    )

    study = declare_gene_panel_experiment(raw_atlas=raw_atlas, cell_qc=cell_qc)
    selected = study.variants["canonical"]

    assert tuple(selected.stages) == (
        "download_gears_k562",
        "freeze_immediate_early_genes",
        "build_gene_panels",
    )
    assert selected.estimator.output_name == "response_program_panel"
