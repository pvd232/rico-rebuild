"""Compute held-out global-control targets from original treated counts."""

from __future__ import annotations

import numpy as np

from rico.data.fast_h5ad import FastH5ADLoader
from rico.domain.control_state import PerturbationSplitOrder
from rico.domain.response_populations import normalize_original_counts
from rico.files import FileSource, open_binary


def build_hold_truth(
    *,
    raw_atlas: FileSource,
    slim_atlas: FileSource,
    control_state: FileSource,
    populations: FileSource,
    partitions: PerturbationSplitOrder,
) -> dict[str, np.ndarray]:
    """Subtract the same QC control mean used by FIT and TUNE scoring."""
    with (
        open_binary(populations) as stream,
        np.load(stream, allow_pickle=False) as archive,
    ):
        genes = archive["response_gene_ids"].astype(str)
    with (
        open_binary(control_state) as stream,
        np.load(stream, allow_pickle=False) as archive,
    ):
        controls = archive["cell_ids"][archive["split_labels"].astype(str) == "control"]
    if len(controls) == 0:
        raise ValueError("Benchmark truth requires the declared control population")
    with open_binary(slim_atlas) as stream, FastH5ADLoader(stream) as slim:
        index = {str(name): row for row, name in enumerate(slim.obs_names)}
        values = slim.read_selected(
            row_idx=np.asarray([index[str(name)] for name in controls]),
            gene_ids=tuple(genes),
        ).values
    control_mean = values.astype(np.float64).mean(0)
    means: list[np.ndarray] = []
    counts: list[int] = []
    with open_binary(raw_atlas) as stream, FastH5ADLoader(stream) as raw:
        labels = raw.read_obs_column("gene").astype(str)
        columns = {str(name): row for row, name in enumerate(raw.var_names)}
        selected = np.asarray([columns[str(name)] for name in genes], dtype=np.int64)
        for name in partitions.hold:
            rows = np.flatnonzero(labels == name)
            if len(rows) == 0:
                raise ValueError(f"Original atlas lacks HOLD perturbation {name}")
            counts.append(len(rows))
            expression = normalize_original_counts(
                raw.read_selected(row_idx=rows, gene_ids=tuple(raw.var_names)).values
            )
            means.append(expression[:, selected].astype(np.float64).mean(0))
    truth = (np.asarray(means) - control_mean).astype(np.float32)
    if not np.isfinite(truth).all():
        raise ValueError("HOLD scoring targets must be finite")
    return {
        "historical": truth,
        "genes": genes,
        "perts": np.asarray(partitions.hold),
        "counts": np.asarray(counts),
    }
