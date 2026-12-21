"""Read selected H5AD rows and genes without materializing the whole atlas."""

from __future__ import annotations

import contextlib
import signal
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, cast

import h5py
import numpy as np
import scipy.sparse as sp

MatrixNode = h5py.Dataset | h5py.Group
IndexLike = Sequence[int] | np.ndarray


@dataclass(frozen=True)
class SelectedH5ADData:
    """Return selected values with the identities that define their two axes."""

    values: np.ndarray
    row_indices: tuple[int, ...]
    requested_gene_ids: tuple[str, ...]
    present_gene_ids: tuple[str, ...]
    missing_gene_ids: tuple[str, ...]


class FastH5ADLoader:
    """Read H5AD axes, dense matrices, and CSR matrices through HDF5."""

    def __init__(self, h5_path: str | Path | BinaryIO) -> None:
        """Accept a path or a binary stream that stays open until the loader closes."""
        self.h5_path = Path(h5_path) if isinstance(h5_path, (str, Path)) else h5_path
        self.file: h5py.File | None = None
        self._shape: tuple[int, int] | None = None
        self._obs_names: np.ndarray | None = None
        self._var_names: np.ndarray | None = None
        self._var_index: dict[str, int] | None = None

    def open(self) -> FastH5ADLoader:
        """Open the H5AD and validate its matrix against both named axes."""
        if self.file is None:
            self.file = h5py.File(self.h5_path, "r")
            try:
                self._shape = self._matrix_shape(self._matrix_node("X"))
                self._obs_names = self._read_axis_index("obs")
                self._var_names = self._read_axis_index("var")
                if self._shape != (self._obs_names.size, self._var_names.size):
                    raise ValueError(
                        "H5AD X shape does not match its observation and variable axes"
                    )
                if len(set(self._var_names.tolist())) != self._var_names.size:
                    raise ValueError(
                        "H5AD variable index must contain unique identifiers"
                    )
                self._var_index = {
                    str(gene_id): index
                    for index, gene_id in enumerate(self._var_names.tolist())
                }
            except Exception:
                self.close()
                raise
        return self

    def close(self) -> None:
        """Close the HDF5 handle and clear cached indexes."""
        if self.file is not None:
            self.file.close()
        self.file = None
        self._shape = None
        self._obs_names = None
        self._var_names = None
        self._var_index = None

    def __enter__(self) -> FastH5ADLoader:
        """Open the H5AD for context-manager use."""
        return self.open()

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        """Close the HDF5 handle when leaving a context manager."""
        self.close()

    @property
    def n_obs(self) -> int:
        """Return the number of observation rows in ``X``."""
        return self._x_shape()[0]

    @property
    def n_vars(self) -> int:
        """Return the number of variable columns in ``X``."""
        return self._x_shape()[1]

    @property
    def obs_names(self) -> np.ndarray:
        """Return the observation index as strings."""
        self._require_open()
        assert self._obs_names is not None
        return self._obs_names

    @property
    def var_names(self) -> np.ndarray:
        """Return the variable index as strings."""
        self._require_open()
        assert self._var_names is not None
        return self._var_names

    @property
    def obs_keys(self) -> tuple[str, ...]:
        """Return stored observation field names in lexical order."""
        return tuple(sorted(self._axis_group("obs").keys()))

    @property
    def var_keys(self) -> tuple[str, ...]:
        """Return stored variable field names in lexical order."""
        return tuple(sorted(self._axis_group("var").keys()))

    @property
    def matrix_storage(self) -> str:
        """Return the physical ``X`` representation used by this reader."""
        return "csr" if self._is_csr_node(self._matrix_node("X")) else "dense"

    def axis_index_field(self, axis: str) -> str:
        """Return the stored field that supplies one named axis."""
        if axis not in {"obs", "var"}:
            raise ValueError("axis must be 'obs' or 'var'")
        return self._axis_index_key(self._axis_group(axis))

    def read_obs_column(self, key: str) -> np.ndarray:
        """Read one observation column, including AnnData categoricals."""
        return self._read_axis_column("obs", key)

    def read_var_column(self, key: str) -> np.ndarray:
        """Read one variable column, including AnnData categoricals."""
        return self._read_axis_column("var", key)

    def read_X_rows_cols(
        self,
        *,
        row_idx: IndexLike | None = None,
        col_idx: IndexLike | None = None,
        use_shield: bool = True,
    ) -> np.ndarray:
        """Read selected ``X`` rows and columns as a float32 array."""
        return self._read_matrix_rows_cols(
            self._matrix_node("X"), row_idx, col_idx, use_shield
        )

    def read_selected(
        self,
        *,
        row_idx: IndexLike,
        gene_ids: Sequence[str],
        use_shield: bool = True,
    ) -> SelectedH5ADData:
        """Read present requested genes and report missing genes explicitly.

        Repeated rows and genes remain repeated in their requested order. Missing
        genes do not create synthetic zero columns; they are returned separately.
        """
        rows = self._index(row_idx)
        requested = tuple(str(gene_id) for gene_id in gene_ids)
        columns, present, missing = self._resolve_gene_ids(requested)
        values = self.read_X_rows_cols(
            row_idx=rows,
            col_idx=columns,
            use_shield=use_shield,
        )
        return SelectedH5ADData(
            values=values,
            row_indices=tuple(int(index) for index in rows),
            requested_gene_ids=requested,
            present_gene_ids=present,
            missing_gene_ids=missing,
        )

    def iter_X_chunks(
        self,
        *,
        row_idx: IndexLike | None = None,
        col_idx: IndexLike | None = None,
        chunk_size: int = 8192,
        use_shield: bool = True,
    ) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        """Yield row indexes and ``X`` chunks in requested row order."""
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        rows = (
            np.arange(self.n_obs, dtype=np.int64)
            if row_idx is None
            else self._index(row_idx)
        )
        for start in range(0, rows.size, chunk_size):
            chunk_rows = rows[start : start + chunk_size]
            yield (
                chunk_rows,
                self.read_X_rows_cols(
                    row_idx=chunk_rows,
                    col_idx=col_idx,
                    use_shield=use_shield,
                ),
            )

    @contextlib.contextmanager
    def _shield(self, enabled: bool) -> Iterator[None]:
        """Optionally ignore ``SIGINT`` during one HDF5 read block."""
        if not enabled:
            yield
            return
        original_handler = signal.getsignal(signal.SIGINT)
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        try:
            yield
        finally:
            signal.signal(signal.SIGINT, original_handler)

    def _require_open(self) -> h5py.File:
        """Return the open HDF5 handle or raise when the loader is closed."""
        if self.file is None:
            raise RuntimeError(
                "FastH5ADLoader is closed; open it before reading the H5AD"
            )
        return self.file

    def _x_shape(self) -> tuple[int, int]:
        """Return the cached ``(n_obs, n_vars)`` shape for ``X``."""
        self._require_open()
        assert self._shape is not None
        return self._shape

    def _axis_group(self, axis: str) -> h5py.Group:
        """Return a required H5AD axis group."""
        node = self._require_open()[axis]
        if not isinstance(node, h5py.Group):
            raise TypeError(f"H5AD {axis} node must be a group")
        return node

    def _matrix_node(self, key: str) -> MatrixNode:
        """Return a dense dataset or sparse matrix group."""
        node = self._require_open()[key]
        if not isinstance(node, h5py.Dataset | h5py.Group):
            raise TypeError(f"H5AD matrix node must be a dataset or group: {key}")
        return node

    def _dataset(self, group: h5py.Group, key: str) -> h5py.Dataset:
        """Return one required dataset from an HDF5 group."""
        node = group[key]
        if not isinstance(node, h5py.Dataset):
            raise TypeError(f"HDF5 node must be a dataset: {node.name}")
        return node

    def _read_axis_index(self, axis: str) -> np.ndarray:
        """Read the AnnData index vector for ``obs`` or ``var``."""
        group = self._axis_group(axis)
        index = self._dataset(group, self._axis_index_key(group))
        return self._decode_array(index[:]).astype(str)

    def _axis_index_key(self, group: h5py.Group) -> str:
        """Return the dataset key used as an AnnData axis index."""
        key = self._decode_scalar(group.attrs.get("_index"))
        if isinstance(key, str) and key in group:
            return key
        if "_index" in group:
            return "_index"
        raise KeyError(f"{group.name} does not declare an AnnData axis index")

    def _read_axis_column(self, axis: str, key: str) -> np.ndarray:
        """Read one decoded field from ``obs`` or ``var``."""
        group = self._axis_group(axis)
        if key not in group:
            raise KeyError(f"{axis} column not found: {key}")
        node = group[key]
        if not isinstance(node, h5py.Dataset | h5py.Group):
            raise TypeError(f"unsupported HDF5 node: {node.name}")
        legacy_categories = group.get("__categories")
        if (
            isinstance(node, h5py.Dataset)
            and isinstance(legacy_categories, h5py.Group)
            and key in legacy_categories
        ):
            categories = self._decode_array(self._dataset(legacy_categories, key)[:])
            return self._decode_categorical(categories, node[:])
        return self._decode_node(node)

    def _decode_node(self, node: h5py.Dataset | h5py.Group) -> np.ndarray:
        """Decode a dense dataset or AnnData categorical group."""
        if isinstance(node, h5py.Dataset):
            return self._decode_array(node[:])
        if "categories" not in node or "codes" not in node:
            raise TypeError(f"unsupported non-categorical HDF5 group: {node.name}")
        categories = self._decode_array(self._dataset(node, "categories")[:])
        return self._decode_categorical(categories, self._dataset(node, "codes")[:])

    def _decode_categorical(
        self, categories: np.ndarray, raw_codes: np.ndarray
    ) -> np.ndarray:
        """Decode current or legacy AnnData categorical integer codes."""
        codes = np.asarray(raw_codes, dtype=np.int64)
        if np.any(codes >= len(categories)):
            raise ValueError("AnnData categorical code exceeds its category axis")
        decoded = np.empty(codes.shape, dtype=object)
        valid = codes >= 0
        decoded[valid] = categories[codes[valid]]
        decoded[~valid] = None
        return decoded

    def _decode_array(self, values: np.ndarray) -> np.ndarray:
        """Decode byte-string arrays while preserving numeric arrays."""
        array = np.asarray(values)
        if array.dtype.kind == "S":
            return array.astype(str)
        if array.dtype.kind == "O":
            return np.asarray(
                [self._decode_scalar(value) for value in array], dtype=object
            )
        return array

    def _decode_scalar(self, value: object) -> object:
        """Convert HDF5 scalar values to plain Python values."""
        if isinstance(value, bytes | np.bytes_):
            return value.decode("utf-8")
        return value.item() if isinstance(value, np.generic) else value

    def _resolve_gene_ids(
        self, requested: tuple[str, ...]
    ) -> tuple[np.ndarray, tuple[str, ...], tuple[str, ...]]:
        """Map present genes to columns and retain missing genes once in order."""
        self._require_open()
        assert self._var_index is not None
        columns: list[int] = []
        present: list[str] = []
        missing: list[str] = []
        for gene_id in requested:
            column = self._var_index.get(gene_id)
            if column is None:
                if gene_id not in missing:
                    missing.append(gene_id)
                continue
            columns.append(column)
            present.append(gene_id)
        return np.asarray(columns, dtype=np.int64), tuple(present), tuple(missing)

    def _read_matrix_rows_cols(
        self,
        node: MatrixNode,
        row_idx: IndexLike | None,
        col_idx: IndexLike | None,
        use_shield: bool,
    ) -> np.ndarray:
        """Read selected rows and columns from one dense or CSR matrix node."""
        n_rows, n_cols = self._matrix_shape(node)
        rows = (
            np.arange(n_rows, dtype=np.int64)
            if row_idx is None
            else self._index(row_idx)
        )
        cols = (
            np.arange(n_cols, dtype=np.int64)
            if col_idx is None
            else self._index(col_idx)
        )
        self._check_bounds("row_idx", rows, n_rows)
        self._check_bounds("col_idx", cols, n_cols)
        if rows.size == 0 or cols.size == 0:
            return np.zeros((rows.size, cols.size), dtype=np.float32)
        if self._is_csr_node(node):
            return self._read_csr_rows_cols(cast(h5py.Group, node), rows, cols, n_cols)
        if isinstance(node, h5py.Dataset):
            return self._read_dense_rows_cols(node, rows, cols, use_shield)
        raise TypeError(f"unsupported matrix group: {node.name}")

    def _read_dense_rows_cols(
        self,
        dataset: h5py.Dataset,
        rows: np.ndarray,
        cols: np.ndarray,
        use_shield: bool,
    ) -> np.ndarray:
        """Read dense matrix rows and columns while preserving request order."""
        # QC reads each gene in contiguous cell blocks. A slice preserves both
        # axes directly and gives partition() a private writable array.
        if (
            rows.size
            and cols.size == dataset.shape[1]
            and np.all(np.diff(rows) == 1)
            and np.array_equal(cols, np.arange(cols.size))
        ):
            with self._shield(use_shield):
                return np.asarray(dataset[rows[0] : rows[-1] + 1, :], dtype=np.float32)

        row_unique, row_inverse = np.unique(rows, return_inverse=True)
        col_unique, col_inverse = np.unique(cols, return_inverse=True)
        with self._shield(use_shield):
            if row_unique.size / dataset.shape[0] > 0.1:
                # Column-first access is the retained MANTRA speed path for dense
                # cell selections; it avoids reading every unrequested gene.
                data = dataset[:, col_unique][row_unique]
            else:
                data = dataset[row_unique, :][:, col_unique]
        return np.asarray(data[row_inverse][:, col_inverse], dtype=np.float32)

    def _read_csr_rows_cols(
        self,
        group: h5py.Group,
        rows: np.ndarray,
        cols: np.ndarray,
        n_cols: int,
    ) -> np.ndarray:
        """Read CSR rows and columns by contiguous row runs."""
        row_unique, row_inverse = np.unique(rows, return_inverse=True)
        col_unique, col_inverse = np.unique(cols, return_inverse=True)
        blocks = []
        indptr_dataset = self._dataset(group, "indptr")
        data_dataset = self._dataset(group, "data")
        indices_dataset = self._dataset(group, "indices")
        for start, stop in self._contiguous_runs(row_unique):
            indptr = np.asarray(indptr_dataset[start : stop + 1], dtype=np.int64)
            data_start, data_end = int(indptr[0]), int(indptr[-1])
            block = sp.csr_matrix(
                (
                    np.asarray(data_dataset[data_start:data_end], dtype=np.float32),
                    np.asarray(indices_dataset[data_start:data_end], dtype=np.int64),
                    indptr - data_start,
                ),
                shape=(stop - start, n_cols),
                dtype=np.float32,
            )
            selected = cast(sp.csr_matrix, block[:, col_unique])
            blocks.append(selected.toarray())
        data = (
            np.vstack(blocks)
            if blocks
            else np.zeros((0, col_unique.size), dtype=np.float32)
        )
        return np.asarray(data[row_inverse][:, col_inverse], dtype=np.float32)

    def _matrix_shape(self, node: MatrixNode) -> tuple[int, int]:
        """Return ``(n_rows, n_cols)`` for a dense or CSR matrix node."""
        if isinstance(node, h5py.Dataset):
            return int(node.shape[0]), int(node.shape[1])
        if self._is_csr_node(node):
            group = cast(h5py.Group, node)
            shape = np.asarray(group.attrs["shape"], dtype=np.int64)
            return int(shape[0]), int(shape[1])
        raise TypeError(f"unsupported matrix group: {node.name}")

    def _is_csr_node(self, node: MatrixNode) -> bool:
        """Return whether ``node`` is an AnnData CSR matrix group."""
        if not isinstance(node, h5py.Group):
            return False
        return self._decode_scalar(node.attrs.get("encoding-type")) == "csr_matrix"

    def _index(self, values: IndexLike) -> np.ndarray:
        """Normalize row or column indexes to a one-dimensional int64 array."""
        return np.asarray(values, dtype=np.int64).reshape(-1)

    def _check_bounds(self, name: str, values: np.ndarray, size: int) -> None:
        """Raise when an index falls outside the named axis."""
        if values.size and (int(values.min()) < 0 or int(values.max()) >= size):
            raise IndexError(f"{name} contains values outside [0, {size})")

    def _contiguous_runs(self, sorted_index: np.ndarray) -> list[tuple[int, int]]:
        """Convert a sorted unique row index into half-open contiguous runs."""
        run_starts = np.r_[0, np.flatnonzero(np.diff(sorted_index) != 1) + 1]
        run_stops = np.r_[run_starts[1:], sorted_index.size]
        return [
            (int(sorted_index[start]), int(sorted_index[stop - 1]) + 1)
            for start, stop in zip(run_starts, run_stops, strict=True)
        ]


def read_selected(
    h5_path: str | Path,
    *,
    row_idx: IndexLike,
    gene_ids: Sequence[str],
) -> SelectedH5ADData:
    """Read selected rows and genes from one H5AD through the fast path."""
    with FastH5ADLoader(h5_path) as loader:
        return loader.read_selected(row_idx=row_idx, gene_ids=gene_ids)
