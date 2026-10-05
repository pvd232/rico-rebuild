"""Provide repository-neutral data access primitives."""

from __future__ import annotations

from rico.data.fast_h5ad import FastH5ADLoader, SelectedH5ADData, read_selected

__all__ = ["FastH5ADLoader", "SelectedH5ADData", "read_selected"]
