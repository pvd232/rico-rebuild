"""Verify the K562 immediate-early and control-program gene panels."""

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
)
from rico.plans.k562.gene_panels import declare_control_program_panel_experiment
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
