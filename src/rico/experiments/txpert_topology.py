"""Pure topology-only TxPert edge substitution."""

from __future__ import annotations

from collections import Counter
from typing import Mapping

import numpy as np


def substitute_edges(
    original: np.ndarray, projection: Mapping[str, object]
) -> tuple[np.ndarray, dict[str, object]]:
    """Replace mapped induced edges only, retaining publisher coverage outside it."""
    n = int(projection["publisher_gene_nodes"]) + 1  # type: ignore[arg-type]
    if (
        original.ndim != 2
        or original.shape[0] != 2
        or original.min() < 0
        or original.max() >= n
    ):
        raise ValueError("Unexpected publisher edge axis")
    base = list(map(tuple, original.T.astype(int).tolist()))
    mapped = set(projection["mapped"])  # type: ignore[arg-type]
    replacement = set(map(tuple, projection["edges"]))  # type: ignore[arg-type]
    if any(a not in mapped or b not in mapped or a == b for a, b in replacement):
        raise ValueError("Invalid projected edge")
    retained = [e for e in base if e[0] not in mapped or e[1] not in mapped]
    result = retained + sorted(replacement)
    before_degree = np.bincount([e[1] for e in base], minlength=n)
    after_degree = np.bincount([e[1] for e in result], minlength=n)
    fallback_nodes = set(
        np.flatnonzero((before_degree > 0) & (after_degree == 0)).tolist()
    )
    fallback = [e for e in base if e[1] in fallback_nodes]
    result += fallback
    after_degree = np.bincount([e[1] for e in result], minlength=n)

    def stats(nodes: list[int]) -> dict[str, object]:
        rows = np.asarray(nodes, dtype=int)
        return {
            "nodes": len(nodes),
            "mapped": sum(i in mapped for i in nodes),
            "original_incoming": int((before_degree[rows] > 0).sum()),
            "adapted_incoming": int((after_degree[rows] > 0).sum()),
            "original_mean_indegree": float(before_degree[rows].mean()),
            "adapted_mean_indegree": float(after_degree[rows].mean()),
        }

    report = {
        "original_edges": len(base),
        "original_duplicate_occurrences": len(base) - len(set(base)),
        "retained_outside_induced": len(retained),
        "original_induced": len(base) - len(retained),
        "projection_edges": len(replacement),
        "fallback_nodes": len(fallback_nodes),
        "fallback_edges": len(fallback),
        "adapted_edges": len(result),
        "original_shared": sum((Counter(base) & Counter(result)).values()),
        "removed": sum((Counter(base) - Counter(result)).values()),
        "added": sum((Counter(result) - Counter(base)).values()),
        "splits": {k: stats(v) for k, v in projection["split_indices"].items()},  # type: ignore[union-attr]
        "all_nodes": stats(list(range(n))),
    }
    return np.asarray(result, dtype=np.int64).T, report
