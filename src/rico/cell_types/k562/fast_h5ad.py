"""Compare the fast H5AD path with AnnData on the canonical K562 atlas."""

from __future__ import annotations

import hashlib
from pathlib import Path
import time
from typing import Any, Literal, cast

import anndata as ad
import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from rico.data.fast_h5ad import FastH5ADLoader, SelectedH5ADData


class FastH5ADRecord(BaseModel):
    """Make persisted fast-reader evidence immutable and reject unknown fields."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class AxisFieldComparison(FastH5ADRecord):
    """Record equality for one retained observation or variable field."""

    axis: Literal["obs", "var"] = Field(description="H5AD axis owning the field.")
    field: str = Field(description="Stored field name compared by both readers.")
    value_count: int = Field(ge=0, description="Number of compared field values.")
    fast_dtype: str = Field(description="NumPy dtype returned by the fast reader.")
    reference_dtype: str = Field(description="NumPy dtype returned by AnnData.")
    values_equal: bool = Field(
        description="Whether both readers returned equal values."
    )


class ReaderTiming(FastH5ADRecord):
    """Record one matched read of the same rows and genes."""

    iteration: int = Field(ge=0, description="Zero-based matched timing iteration.")
    first_reader: Literal["fast", "reference"] = Field(
        description="Reader executed first during this iteration."
    )
    fast_seconds: float = Field(ge=0.0, description="Fast-reader elapsed seconds.")
    reference_seconds: float = Field(
        ge=0.0, description="AnnData reference-reader elapsed seconds."
    )


class FastH5ADComparison(FastH5ADRecord):
    """Persist correctness and timing evidence for one canonical H5AD."""

    matrix_shape: tuple[int, int] = Field(
        description="Observation-by-variable shape declared by the H5AD."
    )
    matrix_storage: Literal["dense", "csr"] = Field(
        description="Physical storage form read by the fast path."
    )
    obs_fields: tuple[str, ...] = Field(
        description="Retained observation fields present in the canonical schema."
    )
    var_fields: tuple[str, ...] = Field(
        description="Retained variable fields present in the canonical schema."
    )
    obs_names_sha256: str = Field(
        pattern=r"^[0-9a-f]{64}$",
        description="Digest of the ordered observation index.",
    )
    var_names_sha256: str = Field(
        pattern=r"^[0-9a-f]{64}$",
        description="Digest of the ordered variable index.",
    )
    axis_names_equal: bool = Field(
        description="Whether fast and reference readers returned equal named axes."
    )
    field_comparisons: tuple[AxisFieldComparison, ...] = Field(
        description="Equality evidence for every retained axis field."
    )
    row_count: int = Field(
        gt=0, description="Requested row positions, including repeats."
    )
    requested_gene_count: int = Field(
        gt=0,
        description="Requested gene identifiers, including repeats and missing IDs.",
    )
    present_gene_count: int = Field(
        gt=0, description="Output columns corresponding to present requested genes."
    )
    missing_gene_ids: tuple[str, ...] = Field(
        description="Missing requested genes reported rather than zero-filled."
    )
    repeated_row_count: int = Field(
        ge=0, description="Repeated row requests preserved in the result."
    )
    repeated_gene_count: int = Field(
        ge=0, description="Repeated present-gene requests preserved in the result."
    )
    row_indices_sha256: str = Field(
        pattern=r"^[0-9a-f]{64}$",
        description="Digest of requested row positions in request order.",
    )
    requested_gene_ids_sha256: str = Field(
        pattern=r"^[0-9a-f]{64}$",
        description="Digest of requested gene identifiers in request order.",
    )
    output_shape: tuple[int, int] = Field(
        description="Shape returned by both readers after explicit missing-gene handling."
    )
    fast_dtype: str = Field(description="Matrix dtype returned by the fast reader.")
    reference_dtype: str = Field(description="Matrix dtype returned by AnnData.")
    fast_values_sha256: str = Field(
        pattern=r"^[0-9a-f]{64}$",
        description="Digest of the fast-reader matrix bytes.",
    )
    reference_values_sha256: str = Field(
        pattern=r"^[0-9a-f]{64}$",
        description="Digest of the AnnData matrix bytes.",
    )
    values_equal: bool = Field(
        description="Whether both readers returned byte-equal matrix values."
    )
    max_absolute_difference: float = Field(
        ge=0.0, description="Largest elementwise absolute difference between readers."
    )
    fast_open_seconds: float = Field(
        ge=0.0, description="Elapsed seconds to open and index the fast reader."
    )
    reference_open_seconds: float = Field(
        ge=0.0, description="Elapsed seconds to open the AnnData reference reader."
    )
    timings: tuple[ReaderTiming, ...] = Field(
        min_length=1, description="Alternating matched-read timing observations."
    )

    @model_validator(mode="after")
    def require_parity(self) -> FastH5ADComparison:
        """Reject a report that does not establish complete reader parity."""
        if not self.axis_names_equal:
            raise ValueError("fast and reference axis names differ")
        if any(
            not comparison.values_equal
            or comparison.fast_dtype != comparison.reference_dtype
            for comparison in self.field_comparisons
        ):
            raise ValueError("fast and reference axis fields differ")
        if not self.values_equal:
            raise ValueError("fast and reference matrix values differ")
        if self.fast_dtype != self.reference_dtype:
            raise ValueError("fast and reference matrix dtypes differ")
        if self.fast_values_sha256 != self.reference_values_sha256:
            raise ValueError("fast and reference matrix digests differ")
        return self


def compare_fast_h5ad(
    path: Path,
    *,
    seed: int,
    row_count: int,
    gene_count: int,
    iterations: int,
    missing_gene_id: str,
) -> FastH5ADComparison:
    """Compare identical deterministic selections through both H5AD readers."""
    if row_count < 2 or gene_count < 3 or iterations < 1:
        raise ValueError("comparison needs two rows, three genes, and one iteration")

    fast_open_started = time.perf_counter()
    fast = FastH5ADLoader(path).open()
    fast_open_seconds = time.perf_counter() - fast_open_started
    reference_open_started = time.perf_counter()
    reference = ad.read_h5ad(path, backed="r")
    reference_open_seconds = time.perf_counter() - reference_open_started
    try:
        if row_count - 1 > fast.n_obs:
            raise ValueError("row_count exceeds the available observation population")
        if gene_count - 2 > fast.n_vars:
            raise ValueError("gene_count exceeds the available variable population")
        if missing_gene_id in set(fast.var_names.tolist()):
            raise ValueError("missing_gene_id is present in the H5AD")

        rng = np.random.default_rng(seed)
        unique_row_count = row_count - 1
        max_start = fast.n_obs - unique_row_count
        row_start = seed % (max_start + 1)
        sampled_rows = np.arange(
            row_start,
            row_start + unique_row_count,
            dtype=np.int64,
        )[::-1]
        rows = np.concatenate((sampled_rows, sampled_rows[:1])).astype(np.int64)
        sampled_columns = rng.choice(fast.n_vars, size=gene_count - 2, replace=False)
        sampled_genes = tuple(str(fast.var_names[index]) for index in sampled_columns)
        requested_genes = (*sampled_genes, sampled_genes[0], missing_gene_id)

        field_comparisons = _compare_axis_fields(fast, reference)
        axis_names_equal = bool(
            np.array_equal(fast.obs_names, reference.obs_names.to_numpy(dtype=str))
            and np.array_equal(fast.var_names, reference.var_names.to_numpy(dtype=str))
        )

        timings: list[ReaderTiming] = []
        fast_result: SelectedH5ADData | None = None
        reference_result: SelectedH5ADData | None = None
        for iteration in range(iterations):
            first_reader: Literal["fast", "reference"] = (
                "fast" if iteration % 2 == 0 else "reference"
            )
            if first_reader == "fast":
                fast_result, fast_seconds = _time_fast(fast, rows, requested_genes)
                reference_result, reference_seconds = _time_reference(
                    reference, rows, requested_genes
                )
            else:
                reference_result, reference_seconds = _time_reference(
                    reference, rows, requested_genes
                )
                fast_result, fast_seconds = _time_fast(fast, rows, requested_genes)
            timings.append(
                ReaderTiming(
                    iteration=iteration,
                    first_reader=first_reader,
                    fast_seconds=fast_seconds,
                    reference_seconds=reference_seconds,
                )
            )

        assert fast_result is not None
        assert reference_result is not None
        if fast_result.present_gene_ids != reference_result.present_gene_ids:
            raise ValueError("fast and reference readers resolved different genes")
        if fast_result.missing_gene_ids != reference_result.missing_gene_ids:
            raise ValueError(
                "fast and reference readers reported different missing genes"
            )

        fast_values = fast_result.values
        reference_values = reference_result.values
        values_equal = bool(np.array_equal(fast_values, reference_values))
        max_absolute_difference = float(
            np.max(np.abs(fast_values - reference_values)) if fast_values.size else 0.0
        )
        return FastH5ADComparison(
            matrix_shape=(fast.n_obs, fast.n_vars),
            matrix_storage=cast(Literal["dense", "csr"], fast.matrix_storage),
            obs_fields=tuple(
                key for key in fast.obs_keys if key != fast.axis_index_field("obs")
            ),
            var_fields=tuple(
                key for key in fast.var_keys if key != fast.axis_index_field("var")
            ),
            obs_names_sha256=_ordered_strings_sha256(fast.obs_names),
            var_names_sha256=_ordered_strings_sha256(fast.var_names),
            axis_names_equal=axis_names_equal,
            field_comparisons=field_comparisons,
            row_count=rows.size,
            requested_gene_count=len(requested_genes),
            present_gene_count=len(fast_result.present_gene_ids),
            missing_gene_ids=fast_result.missing_gene_ids,
            repeated_row_count=rows.size - np.unique(rows).size,
            repeated_gene_count=len(fast_result.present_gene_ids)
            - len(set(fast_result.present_gene_ids)),
            row_indices_sha256=hashlib.sha256(rows.tobytes(order="C")).hexdigest(),
            requested_gene_ids_sha256=_ordered_strings_sha256(requested_genes),
            output_shape=cast(tuple[int, int], fast_values.shape),
            fast_dtype=str(fast_values.dtype),
            reference_dtype=str(reference_values.dtype),
            fast_values_sha256=_array_sha256(fast_values),
            reference_values_sha256=_array_sha256(reference_values),
            values_equal=values_equal,
            max_absolute_difference=max_absolute_difference,
            fast_open_seconds=fast_open_seconds,
            reference_open_seconds=reference_open_seconds,
            timings=tuple(timings),
        )
    finally:
        fast.close()
        reference.file.close()


def _time_fast(
    reader: FastH5ADLoader,
    rows: np.ndarray,
    requested_genes: tuple[str, ...],
) -> tuple[SelectedH5ADData, float]:
    """Time one fast-reader selection."""
    started = time.perf_counter()
    result = reader.read_selected(row_idx=rows, gene_ids=requested_genes)
    return result, time.perf_counter() - started


def _time_reference(
    reader: ad.AnnData,
    rows: np.ndarray,
    requested_genes: tuple[str, ...],
) -> tuple[SelectedH5ADData, float]:
    """Time the same explicit missing-gene policy through backed AnnData."""
    started = time.perf_counter()
    requested_columns = reader.var_names.get_indexer(requested_genes)
    present_mask = requested_columns >= 0
    columns = requested_columns[present_mask].astype(np.int64)
    row_unique, row_inverse = np.unique(rows, return_inverse=True)
    col_unique, col_inverse = np.unique(columns, return_inverse=True)
    matrix_source = cast(Any, reader.X)
    values = matrix_source[row_unique, :][:, col_unique]
    if hasattr(values, "toarray"):
        values = values.toarray()
    matrix = np.asarray(values, dtype=np.float32)[row_inverse][:, col_inverse]
    present = tuple(
        gene_id
        for gene_id, is_present in zip(
            requested_genes, present_mask.tolist(), strict=True
        )
        if is_present
    )
    missing = tuple(
        dict.fromkeys(
            gene_id
            for gene_id, is_present in zip(
                requested_genes, present_mask.tolist(), strict=True
            )
            if not is_present
        )
    )
    result = SelectedH5ADData(
        values=matrix,
        row_indices=tuple(int(index) for index in rows),
        requested_gene_ids=requested_genes,
        present_gene_ids=present,
        missing_gene_ids=missing,
    )
    return result, time.perf_counter() - started


def _compare_axis_fields(
    fast: FastH5ADLoader,
    reference: ad.AnnData,
) -> tuple[AxisFieldComparison, ...]:
    """Compare every non-index observation and variable field."""
    comparisons: list[AxisFieldComparison] = []
    for axis, keys in (("obs", fast.obs_keys), ("var", fast.var_keys)):
        index_field = fast.axis_index_field(axis)
        frame = reference.obs if axis == "obs" else reference.var
        for field in keys:
            if field == index_field:
                continue
            fast_values = (
                fast.read_obs_column(field)
                if axis == "obs"
                else fast.read_var_column(field)
            )
            reference_values = np.asarray(frame[field].to_numpy())
            comparisons.append(
                AxisFieldComparison(
                    axis=cast(Literal["obs", "var"], axis),
                    field=field,
                    value_count=fast_values.size,
                    fast_dtype=str(fast_values.dtype),
                    reference_dtype=str(reference_values.dtype),
                    values_equal=bool(np.array_equal(fast_values, reference_values)),
                )
            )
    return tuple(comparisons)


def _ordered_strings_sha256(values: tuple[str, ...] | np.ndarray) -> str:
    """Digest ordered strings with length prefixes to preserve boundaries."""
    digest = hashlib.sha256()
    for value in values:
        encoded = str(value).encode("utf-8")
        digest.update(len(encoded).to_bytes(8, "big"))
        digest.update(encoded)
    return digest.hexdigest()


def _array_sha256(values: np.ndarray) -> str:
    """Digest one C-contiguous matrix using its exact dtype bytes."""
    return hashlib.sha256(np.ascontiguousarray(values).tobytes(order="C")).hexdigest()
