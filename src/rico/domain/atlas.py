"""Build the selected-cell record and canonical slim MANTRA atlas."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal, Self, cast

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
        gt=0, description="Number of cells retained by every rule."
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
        description="Acceptance interval for each declared quality-control metric."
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


def read_slim_atlas_metadata(path: Path) -> SlimAtlasMetadata:
    """Read the small canonical-atlas record without materializing expression."""
    atlas = ad.read_h5ad(path, backed="r")
    try:
        raw = atlas.uns.get("rico_slim_atlas")
        if raw is None:
            raise ValueError("slim atlas lacks canonical expression metadata")
        return SlimAtlasMetadata.model_validate(dict(raw))
    finally:
        atlas.file.close()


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
    median_absolute_deviations: float = 5.0,
    chunk_size: int = 1024,
) -> CellQcRecord:
    """Select one ordered cell set using the declared MANTRA quality policy."""
    with open_binary(raw_h5ad) as stream, FastH5ADLoader(stream) as atlas:
        total_counts = np.empty(atlas.n_obs, dtype=np.float64)
        detected_genes = np.empty(atlas.n_obs, dtype=np.float64)
        top20_percent = np.empty(atlas.n_obs, dtype=np.float64)

        for rows, values in atlas.iter_X_chunks(chunk_size=chunk_size):
            totals = values.sum(axis=1, dtype=np.float64)
            if (totals <= 0).any():
                raise ValueError("every source cell must have a positive count total")
            total_counts[rows] = totals
            detected_genes[rows] = np.count_nonzero(values, axis=1)
            top = min(20, values.shape[1])
            top_counts = np.partition(values, values.shape[1] - top, axis=1)[:, -top:]
            top20_percent[rows] = top_counts.sum(axis=1) / totals * 100.0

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
            selected &= (values >= interval.lower) & (values <= interval.upper)

        indices = tuple(int(value) for value in np.flatnonzero(selected))
        if not indices:
            raise ValueError("quality-control policy rejected every source cell")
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
        if isinstance(matrix, h5py.Group):
            matrix = ad.io.sparse_dataset(matrix)
        expression = _normalize_log1p(matrix[indices], config.target_sum)
        observations = raw_obs.iloc[indices].loc[:, list(config.obs_fields)].copy()
        variables = raw_var.loc[:, list(config.var_fields)].copy()
        slim = ad.AnnData(X=expression, obs=observations, var=variables)
        metadata = SlimAtlasMetadata(
            target_sum=config.target_sum,
            source_cell_count=qc_record.source_cells,
            selected_cell_count=qc_record.selected_cells,
            gene_count=slim.n_vars,
            selected_cell_ids_sha256=ordered_strings_sha256(
                tuple(str(value) for value in slim.obs_names)
            ),
            gene_ids_sha256=ordered_strings_sha256(
                tuple(str(value) for value in slim.var_names)
            ),
        )
        slim.uns["rico_slim_atlas"] = metadata.model_dump(mode="json")
        with atomic_output(destination) as temporary:
            slim.write_h5ad(temporary, compression="gzip")
