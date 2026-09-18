"""Expose MANTRA evaluation functions used by source-derived model runs."""

from mantra.eval.eval import pearson_delta, pearson_delta_rows

__all__ = ["pearson_delta", "pearson_delta_rows"]
