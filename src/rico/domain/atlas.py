"""Build the selected-cell record and canonical slim MANTRA atlas."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal, Protocol, Self, cast

import anndata as ad
import h5py
import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, model_validator
from scipy import sparse

from rico.config import SlimAtlasConfig
from rico.data.fast_h5ad import FastH5ADLoader
from rico.files import FileSource, atomic_output, open_binary
from rico.hashing import ordered_strings_sha256


class AtlasRecord(BaseModel):
    """Make persisted atlas records immutable and reject unknown fields."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class MadBounds(AtlasRecord):
    """Record one median-based acceptance interval."""

    median: float = Field(description="Median of the metric across source cells.")
    mad: float = Field(description="Median absolute deviation across source cells.")
    lower: float = Field(description="Inclusive lower acceptance bound.")
    upper: float = Field(description="Inclusive upper acceptance bound.")


class CellQcRecord(AtlasRecord):
    """Persist the exact ordered cell selection and the policy that produced it."""

    source_cells: int = Field(gt=0, description="Number of cells in the raw atlas.")
    selected_cells: int = Field(
        gt=0,
        description="All perturbed cells plus controls within all three QC intervals.",
    )
    selected_indices: tuple[int, ...] = Field(
        description="Zero-based raw-atlas row indices retained in source order."
    )
    selected_cell_ids: tuple[str, ...] = Field(
        description="Raw-atlas observation identifiers retained in source order."
    )
    mitochondrial_ceiling_percent: float | None = Field(
        default=None,
        exclude=True,
        description="Read-only compatibility metadata from historical QC records.",
    )
    median_absolute_deviations: float = Field(
        description="Number of MADs used on each quality-control metric."
    )
    bounds: dict[str, MadBounds] = Field(
        description="Intervals estimated from non-targeting cells alone."
    )

    @model_validator(mode="after")
    def validate_selection(self) -> Self:
        """Require one ordered, index-aligned cell selection."""
        if self.selected_cells != len(self.selected_indices):
            raise ValueError("selected cell count differs from selected indices")
        if self.selected_cells != len(self.selected_cell_ids):
            raise ValueError("selected cell count differs from selected identifiers")
        if tuple(sorted(self.selected_indices)) != self.selected_indices:
            raise ValueError("selected indices must preserve source order")
        if len(set(self.selected_indices)) != len(self.selected_indices):
            raise ValueError("selected indices must be unique")
        if self.selected_indices and self.selected_indices[-1] >= self.source_cells:
            raise ValueError("selected index exceeds the source cell axis")
        return self


class SlimAtlasMetadata(AtlasRecord):
    """Identify the canonical expression transform and the axes it covers."""

    schema_version: Literal[1] = 1
    expression_surface: Literal["log1p_cp10k"] = "log1p_cp10k"
    target_sum: float = Field(gt=0.0)
    source_cell_count: int = Field(gt=0)
    selected_cell_count: int = Field(gt=0)
    gene_count: int = Field(gt=0)
    selected_cell_ids_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    gene_ids_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


def read_slim_atlas_metadata(path: FileSource) -> SlimAtlasMetadata:
    """Read the normalization target and axis digests without loading X."""
    with open_binary(path) as stream, h5py.File(stream, "r") as atlas:
        key = "uns/rico_slim_atlas"
        if key not in atlas:
            raise ValueError("slim atlas lacks canonical expression metadata")
        return SlimAtlasMetadata.model_validate(ad.io.read_elem(atlas[key]))


def _dense_rows(matrix: object) -> np.ndarray:
    """Return one bounded expression slice as a numeric two-dimensional array."""
    if sparse.issparse(matrix):
        dense = cast(Any, matrix).toarray()
    else:
        dense = np.asarray(matrix)
    if dense.ndim != 2:
        raise ValueError("expression matrix must be two-dimensional")
    if not np.isfinite(dense).all() or (dense < 0).any():
        raise ValueError("raw expression counts must be finite and non-negative")
    return dense


def _mad_bounds(values: np.ndarray, width: float) -> MadBounds:
    """Calculate one symmetric median plus-or-minus MAD interval."""
    median = float(np.median(values))
    mad = float(np.median(np.abs(values - median)))
    return MadBounds(
        median=median,
        mad=mad,
        lower=median - width * mad,
        upper=median + width * mad,
    )


def calculate_cell_qc(
    raw_h5ad: FileSource,
    *,
    control_label: str = "non-targeting",
    median_absolute_deviations: float = 5.0,
    chunk_size: int = 1024,
) -> CellQcRecord:
    """Keep every perturbed cell and screen only non-targeting controls.

    A perturbation can change library size, gene detection or expression
    concentration. Letting those changes influence QC would alter the
    control reference and could remove genuine perturbation responses.
    """
    with open_binary(raw_h5ad) as stream, FastH5ADLoader(stream) as atlas:
        controls = np.flatnonzero(atlas.read_obs_column("gene") == control_label)
        if not controls.size:
            raise ValueError("QC requires non-targeting controls")
        total_counts = np.empty(controls.size, dtype=np.float64)
        detected_genes = np.empty(controls.size, dtype=np.float64)
        top20_percent = np.empty(controls.size, dtype=np.float64)

        # Metric arrays use positions within the controls. The output record
        # uses positions in the original atlas, including every treated cell.
        for start in range(0, controls.size, chunk_size):
            block = slice(start, start + chunk_size)
            values = atlas.read_X_rows_cols(row_idx=controls[block])
            totals = values.sum(axis=1, dtype=np.float64)
            if (totals <= 0).any():
                raise ValueError("Control cells must have positive count totals")
            total_counts[block] = totals
            detected_genes[block] = np.count_nonzero(values, axis=1)
            top = min(20, values.shape[1])
            values.partition(values.shape[1] - top, axis=1)
            top20_percent[block] = (
                values[:, -top:].sum(axis=1, dtype=np.float64) / totals * 100.0
            )

        metrics = {
            "log1p_total_counts": np.log1p(total_counts),
            "log1p_detected_genes": np.log1p(detected_genes),
            "top20_count_percent": top20_percent,
        }
        bounds = {
            name: _mad_bounds(values, median_absolute_deviations)
            for name, values in metrics.items()
        }
        selected = np.ones(atlas.n_obs, dtype=bool)
        for name, values in metrics.items():
            interval = bounds[name]
            selected[controls] &= (values >= interval.lower) & (
                values <= interval.upper
            )

        indices = tuple(int(value) for value in np.flatnonzero(selected))
        if not selected[controls].any():
            raise ValueError("QC rejected every control cell")
        cell_ids = tuple(str(atlas.obs_names[value]) for value in indices)
        return CellQcRecord(
            source_cells=atlas.n_obs,
            selected_cells=len(indices),
            selected_indices=indices,
            selected_cell_ids=cell_ids,
            median_absolute_deviations=median_absolute_deviations,
            bounds=bounds,
        )


def _normalize_log1p(matrix: object, target_sum: float) -> object:
    """Normalize each cell to one count total and apply log1p in float32."""
    if sparse.issparse(matrix):
        normalized = cast(Any, matrix).astype(np.float32, copy=True).tocsr()
        totals = np.asarray(normalized.sum(axis=1)).ravel()
        if (totals <= 0).any():
            raise ValueError("selected cells must have positive count totals")
        scaled = sparse.diags(target_sum / totals).dot(normalized).tocsr()
        scaled.data = np.log1p(scaled.data).astype(np.float32, copy=False)
        return scaled

    normalized = np.asarray(matrix, dtype=np.float32).copy()
    totals = normalized.sum(axis=1, dtype=np.float64)
    if (totals <= 0).any():
        raise ValueError("selected cells must have positive count totals")
    normalized *= (target_sum / totals).astype(np.float32)[:, None]
    np.log1p(normalized, out=normalized)
    return normalized


class _SparseWriter(Protocol):
    """AnnData's backed sparse arrays support appending complete row blocks."""

    def append(self, block: object, /) -> None: ...


def _write_expression(
    source: h5py.Dataset | h5py.Group,
    destination: h5py.File,
    selection: CellQcRecord,
    genes: int,
    config: SlimAtlasConfig,
) -> None:
    """Read consecutive raw rows and write retained cells in their original order.

    Each cell's denominator includes every measured gene. Whole chunks may
    disappear after QC, so the output offset advances by retained rows only.
    """
    keep = np.zeros(selection.source_cells, dtype=bool)
    keep[list(selection.selected_indices)] = True
    writer = None
    dense = None
    if isinstance(source, h5py.Group):
        matrix = ad.io.sparse_dataset(source)
        ad.io.write_elem(
            destination,
            "X",
            sparse.csr_matrix((0, genes), dtype=np.float32),
            dataset_kwargs={"compression": "gzip", "indptr_dtype": np.int64},
        )
        writer = cast(_SparseWriter, ad.io.sparse_dataset(destination["X"]))
    else:
        matrix = source
        dense = destination.create_dataset(
            "X",
            shape=(selection.selected_cells, genes),
            dtype=np.float32,
            chunks=True,
            compression="gzip",
            compression_opts=1,
        )
        dense.attrs.update({"encoding-type": "array", "encoding-version": "0.2.0"})
    if matrix.shape != (selection.source_cells, genes):
        raise ValueError("Raw matrix dimensions disagree with the cell and gene axes")
    offset = 0
    for start in range(0, selection.source_cells, config.chunk_size):
        stop = start + config.chunk_size
        rows = keep[start:stop]
        retained = int(rows.sum())
        if not retained:
            continue
        slab = cast(
            np.ndarray | sparse.csr_matrix | sparse.csc_matrix, matrix[start:stop, :]
        )
        selected = slab if retained == len(rows) else slab[rows]
        normalized = _normalize_log1p(selected, config.target_sum)
        if writer is not None:
            writer.append(normalized)
        else:
            assert dense is not None
            dense[offset : offset + retained] = normalized
        offset += retained
    if offset != selection.selected_cells:
        raise ValueError("The normalized cell count differs from the QC selection")


def build_slim_atlas(
    raw_h5ad: FileSource,
    qc_record: CellQcRecord,
    destination: Path,
    config: SlimAtlasConfig,
) -> None:
    """Write selected log1p expression and only canonical identity annotations."""
    # AnnData's backed reader requires a filename. Read the metadata and
    # selected X rows through the open atlas to avoid a second 10 GB copy.
    with open_binary(raw_h5ad) as stream, h5py.File(stream, "r") as raw:
        raw_obs = cast(pd.DataFrame, ad.io.read_elem(raw["obs"]))
        raw_var = cast(pd.DataFrame, ad.io.read_elem(raw["var"]))
        observed_ids = tuple(
            str(raw_obs.index[index]) for index in qc_record.selected_indices
        )
        if observed_ids != qc_record.selected_cell_ids:
            raise ValueError("quality-control record does not match the raw cell axis")
        missing_obs = sorted(set(config.obs_fields) - set(raw_obs.columns))
        missing_var = sorted(set(config.var_fields) - set(raw_var.columns))
        if missing_obs:
            raise ValueError(f"raw atlas lacks required cell fields: {missing_obs}")
        if missing_var:
            raise ValueError(f"raw atlas lacks required gene fields: {missing_var}")

        indices = list(qc_record.selected_indices)
        matrix = raw.get("X")
        if matrix is None:
            raise ValueError("raw atlas has no expression matrix")
        observations = raw_obs.iloc[indices].loc[:, list(config.obs_fields)].copy()
        variables = raw_var.loc[:, list(config.var_fields)].copy()
        metadata = SlimAtlasMetadata(
            target_sum=config.target_sum,
            source_cell_count=qc_record.source_cells,
            selected_cell_count=qc_record.selected_cells,
            gene_count=len(variables),
            selected_cell_ids_sha256=ordered_strings_sha256(
                tuple(str(value) for value in observations.index)
            ),
            gene_ids_sha256=ordered_strings_sha256(
                tuple(str(value) for value in variables.index)
            ),
        )
        with (
            atomic_output(destination) as temporary,
            h5py.File(temporary, "w") as target,
        ):
            target.attrs.update(
                {"encoding-type": "anndata", "encoding-version": "0.1.0"}
            )
            ad.io.write_elem(target, "obs", observations)
            ad.io.write_elem(target, "var", variables)
            ad.io.write_elem(
                target, "uns", {"rico_slim_atlas": metadata.model_dump(mode="json")}
            )
            _write_expression(matrix, target, qc_record, len(variables), config)
