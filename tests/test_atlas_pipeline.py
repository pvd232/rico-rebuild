"""Verify the pinned K562 acquisition and canonical atlas transformation."""

from pathlib import Path
from typing import Any, cast

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse
from viper.authoring import (
    ComputationDraft,
    DownloadSpecDraft,
    StageDraftOutputRef,
    input,
)
from viper.http import CustomHttpDraft, HttpContext
from viper.roles import DataRole

from rico.config import Aria2Config, SlimAtlasConfig
from rico.domain.atlas import (
    CellQcRecord,
    build_slim_atlas,
    calculate_cell_qc,
    read_slim_atlas_metadata,
)
from rico.http import ARIA2_EXECUTABLE, _aria2_command
from rico.plans.atlas_foundation import (
    CELL_LINES,
    K562_GWPS_POLICY,
    K562_GWPS_REQUEST,
    RPE1_REQUEST,
    declare_atlas_build_experiment,
    declare_atlas_download_experiment,
    declare_atlas_experiment,
    declare_atlas_pipeline,
    declare_slim_atlas_materialization_experiment,
)
from tests.stage_inputs import LocalInput


def _write_raw_atlas(path: Path) -> ad.AnnData:
    """Write a small raw-count atlas with the fields used by the real source."""
    expression = np.full((10, 25), 4, dtype=np.float32)
    for row in range(9):
        expression[row, row + 1] += row + 1
    expression[9, 0] = 80
    obs = pd.DataFrame(
        {
            "gene": ["non-targeting"] * 10,
            "gene_id": [f"ENSG{index:011d}" for index in range(10)],
            "gene_transcript": [f"ENST{index:011d}" for index in range(10)],
            "sgID_AB": [f"sg-{index}" for index in range(10)],
            "mitopercent": [4.0] * 9 + [45.0],
            "cell_cycle": ["G1"] * 10,
        },
        index=pd.Index([f"cell-{index}" for index in range(10)], name="cell_barcode"),
    )
    var = pd.DataFrame(
        {
            "gene_name": ["MT-TEST", *[f"GENE{index}" for index in range(24)]],
            "chr": ["MT", *["1"] * 24],
            "derived_score": np.arange(25),
        },
        index=pd.Index(
            [f"ENSG{index + 100:011d}" for index in range(25)], name="gene_id"
        ),
    )
    atlas = ad.AnnData(X=expression, obs=obs, var=var)
    atlas.layers["scaled"] = expression.copy()
    atlas.obsm["X_pca"] = np.ones((10, 2), dtype=np.float32)
    atlas.uns["legacy"] = {"remove": True}
    atlas.write_h5ad(path)
    return atlas


def test_restores_pinned_raw_atlas() -> None:
    """Declare the exact Figshare object and verified parallel transport."""
    stages = declare_atlas_pipeline()
    acquisition = stages["download_k562_gwps"]
    assert isinstance(acquisition.spec, DownloadSpecDraft)

    assert str(K562_GWPS_REQUEST.url) == (
        "https://ndownloader.figshare.com/files/35773219"
    )
    assert K562_GWPS_REQUEST.expected_body_bytes == 10_661_879_995
    assert K562_GWPS_REQUEST.expected_body_sha256 == (
        "3e5a63a9e892b21029bb55fca4e12517a49aad7af6c14133ca63d12cf68c6cee"
    )
    assert K562_GWPS_POLICY.max_body_bytes == K562_GWPS_REQUEST.expected_body_bytes
    assert isinstance(acquisition.spec.http, CustomHttpDraft)
    assert acquisition.spec.http.executables == (ARIA2_EXECUTABLE,)


def test_rejects_partial_or_changed_atlas() -> None:
    """Make source byte count and digest mandatory parts of the request."""
    assert K562_GWPS_REQUEST.expected_body_bytes is not None
    assert K562_GWPS_REQUEST.expected_body_sha256 is not None
    assert K562_GWPS_REQUEST.expected_body_bytes > 10_000_000_000
    assert len(K562_GWPS_REQUEST.expected_body_sha256) == 64


def test_aria2_starts_transfer_without_preallocating_signed_source(
    tmp_path: Path,
) -> None:
    """Use Figshare's short-lived signed URL before allocating the 10.6 GB file."""
    destination = tmp_path / "raw.h5ad"
    context = HttpContext(
        request=K562_GWPS_REQUEST,
        credential=None,
        workspace=tmp_path,
        destination=destination,
        policy=K562_GWPS_POLICY,
        config=Aria2Config(),
        executables={"aria2c": Path("/usr/local/bin/aria2c")},
    )

    command = _aria2_command(context, "https://example.com/signed-source")

    assert "--file-allocation=none" in command
    assert command[-1] == "https://example.com/signed-source"


def test_builds_three_metric_five_mad_cell_set(tmp_path: Path) -> None:
    """Reject count-distribution outliers and preserve source order."""
    raw = tmp_path / "raw.h5ad"
    _write_raw_atlas(raw)

    record = calculate_cell_qc(raw)

    assert "mitochondrial_ceiling_percent" not in record.model_dump()
    assert record.median_absolute_deviations == 5.0
    assert record.selected_indices == tuple(range(9))
    assert record.selected_cell_ids == tuple(f"cell-{index}" for index in range(9))
    assert set(record.bounds) == {
        "log1p_total_counts",
        "log1p_detected_genes",
        "top20_count_percent",
    }


def test_rejects_changed_threshold_or_downstream_cell_set(tmp_path: Path) -> None:
    """Bind the selected identifiers to the exact raw observation axis."""
    raw = tmp_path / "raw.h5ad"
    _write_raw_atlas(raw)
    record = calculate_cell_qc(raw).model_copy(
        update={
            "selected_cell_ids": ("wrong-cell", *[f"cell-{i}" for i in range(1, 9)])
        }
    )

    try:
        build_slim_atlas(
            raw,
            record,
            tmp_path / "slim.h5ad",
            SlimAtlasConfig(),
        )
    except ValueError as error:
        assert "does not match" in str(error)
    else:
        raise AssertionError("mismatched selected cells were accepted")


def test_builds_minimal_canonical_slim_atlas(tmp_path: Path) -> None:
    """Retain only selected identities and CP10K-log1p expression."""
    raw = tmp_path / "raw.h5ad"
    _write_raw_atlas(raw)
    record = calculate_cell_qc(raw)
    slim_path = tmp_path / "slim.h5ad"

    build_slim_atlas(
        raw,
        record,
        slim_path,
        SlimAtlasConfig(),
    )
    slim = ad.read_h5ad(slim_path)
    restored_counts = np.expm1(cast(Any, slim.X))

    assert slim.shape == (9, 25)
    np.testing.assert_allclose(restored_counts.sum(axis=1), 10_000.0, rtol=1e-5)
    assert slim.obs.index.name == "cell_barcode"
    assert slim.var.index.name == "gene_id"
    assert tuple(slim.obs.columns) == (
        "gene",
        "gene_id",
        "gene_transcript",
        "sgID_AB",
        "mitopercent",
    )
    assert tuple(slim.var.columns) == ("gene_name",)
    assert not slim.layers
    assert not slim.obsm
    assert not slim.varm
    assert not slim.obsp
    assert not slim.varp
    assert tuple(slim.uns) == ("rico_slim_atlas",)
    metadata = read_slim_atlas_metadata(slim_path)
    assert metadata.expression_surface == "log1p_cp10k"
    assert metadata.target_sum == 10_000.0
    assert metadata.source_cell_count == 10
    assert metadata.selected_cell_count == 9
    assert metadata.gene_count == 25


def test_rejects_missing_identity_or_extra_derived_fields(tmp_path: Path) -> None:
    """Require configured identities rather than silently weakening the slim schema."""
    raw = tmp_path / "raw.h5ad"
    _write_raw_atlas(raw)
    record = calculate_cell_qc(raw)

    try:
        build_slim_atlas(
            raw,
            record,
            tmp_path / "slim.h5ad",
            SlimAtlasConfig(obs_fields=("missing_identity",)),
        )
    except ValueError as error:
        assert "lacks required cell fields" in str(error)
    else:
        raise AssertionError("missing identity field was accepted")


def test_qc_and_slim_stages_consume_download_outputs() -> None:
    """Keep the raw atlas and cell mask as explicit future artifacts."""
    stages = declare_atlas_pipeline()
    qc_input = stages["select_cells"].spec.inputs["raw_atlas"]
    slim_inputs = stages["build_slim_atlas"].spec.inputs

    assert isinstance(qc_input, StageDraftOutputRef)
    assert isinstance(slim_inputs["raw_atlas"], StageDraftOutputRef)
    assert isinstance(slim_inputs["cell_qc"], StageDraftOutputRef)


def test_atlas_experiment_executes_the_three_stage_chain() -> None:
    """Expose one runnable experiment whose accepted result is the slim H5AD."""
    study = declare_atlas_experiment()
    selected = study.variants["canonical"]

    assert tuple(selected.stages) == (
        "download_k562_gwps",
        "select_cells",
        "build_slim_atlas",
    )
    assert selected.estimator.output_name == "slim_atlas"


def test_atlas_download_experiment_executes_only_the_source_retrieval() -> None:
    """Stop after VIPER verifies the raw atlas bytes."""
    study = declare_atlas_download_experiment()
    selected = study.variants["figshare_35773219"]

    assert study.experiment_id == "k562_atlas_download"
    assert tuple(selected.stages) == ("download_k562_gwps",)
    assert selected.estimator.output_name == "raw_atlas"


def test_atlas_build_experiment_consumes_verified_download(tmp_path: Path) -> None:
    """Build from a completed acquisition without downloading the source again."""
    raw_atlas = input(
        "raw_atlas",
        path="inputs/k562/K562_essential_raw_singlecell_01.h5ad",
        data_role=DataRole.TRAIN,
    )

    study = declare_atlas_build_experiment(raw_atlas)
    selected = study.variants["canonical"]

    assert study.experiment_id == "k562_atlas_slim_build"
    assert tuple(selected.stages) == ("select_cells", "build_slim_atlas")
    assert selected.stages["select_cells"].spec.inputs["raw_atlas"] == raw_atlas
    assert selected.stages["build_slim_atlas"].spec.inputs["raw_atlas"] == raw_atlas
    assert selected.estimator.output_name == "slim_atlas"


def test_slim_materialization_uses_the_accepted_qc_artifact(tmp_path: Path) -> None:
    """Rebuild only the slim H5AD without selecting a different cell set."""
    raw_atlas = input(
        "raw_atlas", path="inputs/k562/raw_atlas.h5ad", data_role=DataRole.TRAIN
    )
    cell_qc = input(
        "cell_qc", path="inputs/k562/cell_qc.json", data_role=DataRole.TRAIN
    )

    study = declare_slim_atlas_materialization_experiment(
        raw_atlas=raw_atlas,
        cell_qc=cell_qc,
    )
    selected = study.variants["canonical"]
    slim = selected.stages["build_slim_atlas"]

    assert tuple(selected.stages) == ("build_slim_atlas",)
    assert isinstance(slim.spec, ComputationDraft)
    assert slim.spec.inputs == {"raw_atlas": raw_atlas, "cell_qc": cell_qc}
    assert slim.spec.input_roots == "download"
    assert selected.estimator.output_name == "slim_atlas"


def test_qc_preserves_cells_with_matching_count_distributions(tmp_path: Path) -> None:
    """Mitochondrial annotation does not affect the three-metric selection."""
    raw = tmp_path / "mitochondrial.h5ad"
    expression = np.ones((10, 100), dtype=np.float32)
    expression[:9, 1] = 40
    expression[9, 0] = 40
    atlas = ad.AnnData(
        X=expression,
        obs=pd.DataFrame(
            {"gene": ["non-targeting"] * 10}, index=[f"cell-{i}" for i in range(10)]
        ),
        var=pd.DataFrame(
            {
                "gene_name": ["MT-TEST", *[f"GENE{i}" for i in range(99)]],
                "chr": ["MT", *["1"] * 99],
            },
            index=[f"gene-{i}" for i in range(100)],
        ),
    )
    atlas.write_h5ad(raw)
    record = calculate_cell_qc(raw)
    assert record.selected_indices == tuple(range(10))


def test_historical_qc_record_remains_readable(tmp_path: Path) -> None:
    """Historical provenance fields preserve the saved selection on read."""
    raw = tmp_path / "raw.h5ad"
    _write_raw_atlas(raw)
    record = calculate_cell_qc(raw)
    payload = record.model_dump()
    payload["mitochondrial_ceiling_percent"] = 15.0
    payload["bounds"]["mitochondrial_percent"] = {
        "median": 0.0,
        "mad": 0.0,
        "lower": 0.0,
        "upper": 0.0,
    }
    restored = CellQcRecord.model_validate(payload)
    assert restored.selected_indices == record.selected_indices
    assert restored.selected_cell_ids == record.selected_cell_ids
    assert "mitochondrial_ceiling_percent" not in restored.model_dump()


def test_sparse_and_dense_atlases_preserve_the_same_axes(tmp_path: Path) -> None:
    """Read both H5AD layouts through streams and compare the selected cells."""
    dense = tmp_path / "dense.h5ad"
    csr = tmp_path / "csr.h5ad"
    atlas = _write_raw_atlas(dense)
    atlas.X = sparse.csr_matrix(atlas.X)
    atlas.write_h5ad(csr)
    selection = calculate_cell_qc(LocalInput(csr))
    assert selection == calculate_cell_qc(LocalInput(dense))
    for path in (dense, csr):
        build_slim_atlas(
            LocalInput(path),
            selection,
            path.with_suffix(".slim.h5ad"),
            SlimAtlasConfig(chunk_size=4),
        )
    expected = ad.read_h5ad(dense.with_suffix(".slim.h5ad"))
    actual = ad.read_h5ad(csr.with_suffix(".slim.h5ad"))
    assert isinstance(actual.obs, pd.DataFrame)
    assert isinstance(actual.var, pd.DataFrame)
    assert expected.obs.equals(actual.obs)
    assert expected.var.equals(actual.var)
    np.testing.assert_allclose(cast(Any, actual.X).toarray(), expected.X, rtol=1e-6)


def test_normalization_skips_empty_chunks_and_keeps_the_partial_tail(
    tmp_path: Path,
) -> None:
    raw = tmp_path / "raw.h5ad"
    counts = _write_raw_atlas(raw)
    indices = (0, 2, 6, 9)
    record = calculate_cell_qc(raw).model_copy(
        update={
            "selected_indices": indices,
            "selected_cells": len(indices),
            "selected_cell_ids": tuple(counts.obs_names[list(indices)]),
        }
    )
    slim = tmp_path / "slim.h5ad"
    build_slim_atlas(raw, record, slim, SlimAtlasConfig(chunk_size=3))
    observed = ad.read_h5ad(slim)
    expected = np.asarray(counts.X)[list(indices)].copy()
    expected *= (10_000 / expected.sum(axis=1, dtype=np.float64)).astype(np.float32)[
        :, None
    ]
    np.testing.assert_array_equal(observed.X, np.log1p(expected))
    assert tuple(observed.obs_names) == record.selected_cell_ids


def test_qc_never_filters_treated_cells_or_uses_them_to_fit_bounds(
    tmp_path: Path,
) -> None:
    """Identical outliers have different eligibility according to treatment."""
    path = tmp_path / "atlas.h5ad"
    data = _write_raw_atlas(path)
    expected = calculate_cell_qc(path)
    treated = ad.AnnData(
        X=np.repeat(np.asarray(data.X)[9:10], 12, axis=0),
        obs=pd.DataFrame(index=[f"treated-{i}" for i in range(12)]),
        var=pd.DataFrame(index=data.var_names),
    )
    treated.obs["gene"] = "PERT"
    mixed = ad.concat([treated[:1], data, treated[1:]])
    mixed.write_h5ad(path)
    qc = calculate_cell_qc(path, chunk_size=3)
    assert qc.bounds == expected.bounds
    assert qc.selected_cell_ids == tuple(
        name for name in mixed.obs_names if name != "cell-9"
    )
    treated.write_h5ad(path)
    with pytest.raises(ValueError, match="requires non-targeting"):
        calculate_cell_qc(path)


def test_rpe1_uses_same_atlas_pipeline_with_its_own_source() -> None:
    """Select a cell line without changing the QC or normalization algorithm."""
    stages = declare_atlas_pipeline("rpe1")
    assert tuple(stages) == ("download_rpe1_atlas", "select_cells", "build_slim_atlas")
    download = stages["download_rpe1_atlas"]
    assert isinstance(download.spec, DownloadSpecDraft)
    assert download.spec.inputs["raw_atlas"] == RPE1_REQUEST
    assert RPE1_REQUEST.expected_body_bytes == 8_700_873_216
    assert RPE1_REQUEST.expected_body_sha256 == (
        "9b05ef1f81526216fa008d677e9e0d03dce9a2f7a95499a4fb81e505e9d88ef1"
    )
    qc = stages["select_cells"].spec
    slim = stages["build_slim_atlas"].spec
    assert isinstance(qc, ComputationDraft)
    assert isinstance(slim, ComputationDraft)
    assert isinstance(slim.config, SlimAtlasConfig)
    assert "gem_group" in slim.config.obs_fields
    assert slim.config.target_sum == 10_000.0
    assert tuple(declare_atlas_download_experiment("rpe1").variants) == (
        "figshare_35775606",
    )


def test_rpe1_can_reuse_the_verified_raw_atlas_and_qc() -> None:
    """Reused artifacts must retain the selected cell line's metadata policy."""
    raw_atlas = input("raw_atlas", path="inputs/rpe1/raw.h5ad", data_role=DataRole.TRAIN)
    cell_qc = input("cell_qc", path="inputs/rpe1/qc.json", data_role=DataRole.TRAIN)
    study = declare_atlas_build_experiment(raw_atlas, cell_line="rpe1")
    assert study.experiment_id == "rpe1_atlas_slim_build"
    assert tuple(study.variants["canonical"].stages) == (
        "select_cells",
        "build_slim_atlas",
    )
    materialize = declare_slim_atlas_materialization_experiment(
        raw_atlas=raw_atlas, cell_qc=cell_qc, cell_line="rpe1"
    )
    assert materialize.experiment_id == "rpe1_atlas_slim_materialization"
    slim = materialize.variants["canonical"].stages["build_slim_atlas"].spec
    assert isinstance(slim, ComputationDraft)
    assert isinstance(slim.config, SlimAtlasConfig)
    assert "gem_group" in slim.config.obs_fields
    assert slim.inputs == {"raw_atlas": raw_atlas, "cell_qc": cell_qc}


def test_cell_line_config_requires_a_verified_atlas() -> None:
    """A declared cell line cannot silently accept an unverified source."""
    config = CELL_LINES["rpe1"]
    assert config.cell_line == "rpe1"
    payload = config.model_dump(mode="json")
    payload["atlas_request"]["expected_body_sha256"] = None
    with pytest.raises(ValueError, match="requires an exact byte count and SHA-256"):
        type(config).model_validate(payload)
