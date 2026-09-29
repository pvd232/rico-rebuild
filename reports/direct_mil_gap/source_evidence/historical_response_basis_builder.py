"""Rebuild the DIRECT SVD basis with the historical numerical operations.

Context and purpose:
This module loads only fit/tune treated cells plus controls from the declared
routing file, computes gene-space OT residuals with the historical functions,
fits the signed SVD decoder, ridge-encodes cells, fits the cell-code rotation,
and writes fit/tune coefficients.

Top-level functions:
`build_direct_response_basis()` executes the numerical rebuild.

Example:
`PYTHONPATH=src:. python -c "from experiments.v1938_sota_clean_repro.src.step00.direct_response_basis.builder import build_direct_response_basis; print(build_direct_response_basis.__name__)"`
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any, Callable

import numpy as np

from ...shared.io import sha256_file, write_json
from .config import DirectResponseBasisConfig


def _load_historical_functions(source_root: Path) -> dict[str, Any]:
    root = str(source_root)
    if root not in sys.path:
        sys.path.insert(0, root)
    from step01_hopfield.response_programs.perturbation_mean_cell_svd import (
        aggregate_by_label,
        encode_rows_with_decoder,
        fit_cell_rotation,
        load_expression_rows,
        load_projection_inputs,
        matched_control_gene_rows,
    )
    from step01_hopfield.response_programs.sparse_dictionary import fit_torch_svd_sparse_dictionary
    from step01_hopfield.response_programs.sparse_dictionary import atomic_savez

    return {
        "aggregate_by_label": aggregate_by_label,
        "encode_rows_with_decoder": encode_rows_with_decoder,
        "fit_cell_rotation": fit_cell_rotation,
        "load_expression_rows": load_expression_rows,
        "load_projection_inputs": load_projection_inputs,
        "matched_control_gene_rows": matched_control_gene_rows,
        "fit_torch_svd_sparse_dictionary": fit_torch_svd_sparse_dictionary,
        "atomic_savez": atomic_savez,
    }


def build_direct_response_basis(config: DirectResponseBasisConfig, *, emit: Callable[[str], None]) -> dict[str, Any]:
    """Run the historical DIRECT SVD operations for fit and tune."""
    for path in (
        config.raw_atlas_h5ad,
        config.routing_projection_npz,
        config.response_genes_json,
        config.split_contract_npz,
        config.reference_coefficients_npz,
        config.historical_producer_module,
    ):
        if not path.is_file():
            raise FileNotFoundError(path)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = config.cublas_workspace_config
    fn = _load_historical_functions(config.historical_source_root)
    with config.response_genes_json.open("r", encoding="utf-8") as handle:
        genes = [str(item) for item in json.load(handle)]
    projection = fn["load_projection_inputs"](config.routing_projection_npz)
    with np.load(config.split_contract_npz, allow_pickle=True) as split:
        perts = {name: np.asarray(split[f"perts_{name}"], dtype=object).astype(str) for name in ("fit", "tune")}
    expression = fn["load_expression_rows"](config.raw_atlas_h5ad, genes, projection)
    emit(
        "DIAGNOSTIC experiment=direct_response_basis stage=expression "
        f"rows={expression.shape[0]} genes={expression.shape[1]} mean_abs={float(np.mean(np.abs(expression))):.12f}"
    )
    matched = fn["matched_control_gene_rows"](
        expression=expression,
        projection=projection,
        max_treated_rows_per_batch=config.max_treated_rows_per_batch,
        device=config.device,
        ot_eps=config.ot_eps,
        ot_tau=config.ot_tau,
        ot_iters=config.ot_iters,
        emit=emit,
    )
    treated_rows = np.flatnonzero(~projection.control_mask).astype(np.int64)
    treated_labels = projection.perturbation_labels[treated_rows]
    residual_gene = np.asarray(expression[treated_rows] - matched[treated_rows], dtype=np.float32, order="C")
    del expression, matched
    matrices = {
        name: fn["aggregate_by_label"](
            residual_gene[np.isin(treated_labels, perts[name])],
            treated_labels[np.isin(treated_labels, perts[name])],
            perts[name],
        ).astype(np.float32)
        for name in ("fit", "tune")
    }
    fit_tune_mask = np.isin(treated_labels, np.concatenate([perts["fit"], perts["tune"]]))
    train = np.asarray(residual_gene[fit_tune_mask], dtype=np.float32, order="C")
    emit(
        "DIAGNOSTIC experiment=direct_response_basis stage=svd_train "
        f"rows={train.shape[0]} genes={train.shape[1]} backend={config.svd_backend}"
    )
    decoder, _codes, solver = fn["fit_torch_svd_sparse_dictionary"](
        train=train,
        matrices=matrices,
        n_components=config.component_count,
        alpha=config.sparse_threshold,
        ridge=config.dictionary_ridge,
        device=config.device,
        svd_backend=config.svd_backend,
    )
    cell_coeff = fn["encode_rows_with_decoder"](
        residual_gene,
        decoder,
        ridge=config.projection_ridge,
        chunk_rows=config.expression_chunk_rows,
        device=config.device,
        emit=emit,
    )
    components, rotated = fn["fit_cell_rotation"](cell_coeff, fit_tune_mask, device=config.device)
    payload: dict[str, np.ndarray] = {
        "W": (decoder @ components.T).astype(np.float32),
        "components": components.astype(np.float32),
        "scale": np.ones((components.shape[0],), dtype=np.float32),
        "perturbation_mean_decoder_W": decoder.astype(np.float32),
    }
    for name in ("fit", "tune"):
        mask = np.isin(treated_labels, perts[name])
        payload[f"C_{name}"] = fn["aggregate_by_label"](rotated[mask], treated_labels[mask], perts[name]).astype(np.float32)
        payload[f"perts_{name}"] = perts[name].astype(object)
    config.output_npz.parent.mkdir(parents=True, exist_ok=True)
    fn["atomic_savez"](config.output_npz, payload)
    meta = {
        "schema_version": "direct_response_basis_producer.v1",
        "status": "completed",
        "operation": "gene-space OT residual then direct-cell SVD decoder and fit/tune cell-code rotation",
        "output_path": str(config.output_npz),
        "output_sha256": sha256_file(config.output_npz),
        "raw_atlas": str(config.raw_atlas_h5ad),
        "routing_projection": str(config.routing_projection_npz),
        "historical_producer_module": str(config.historical_producer_module),
        "shapes": {
            "residual_gene": list(residual_gene.shape),
            "dictionary_train": list(train.shape),
            "cell_coefficients": list(cell_coeff.shape),
            "decoder": list(decoder.shape),
        },
        "parameters": {
            "component_count": config.component_count,
            "sparse_threshold": config.sparse_threshold,
            "dictionary_ridge": config.dictionary_ridge,
            "projection_ridge": config.projection_ridge,
            "ot_eps": config.ot_eps,
            "ot_tau": config.ot_tau,
            "ot_iters": config.ot_iters,
            "svd_backend": config.svd_backend,
            "cublas_workspace_config": config.cublas_workspace_config,
        },
        "solver": solver,
    }
    write_json(config.producer_meta_json, meta)
    return meta
