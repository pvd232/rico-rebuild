"""Tests for variable-width cluster probability Hopfield descriptors."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from rico.domain.graph_svd_impute import refine_hold_svd_with_ppi
from rico.domain.hopfield import HopfieldArrays, HopfieldInferenceConfig
from rico.domain.hopfield.inference import (_apply_prior_fusion, _prepare_prior_fusion, _apply_residual_correction, _fit_residual_correction)
from rico.domain.cluster64 import build_cluster64_descriptors


def _write_descriptor_inputs(
    tmp_path: Path,
    *,
    cluster_dimensions: int,
    response_rotation: np.ndarray | None = None,
) -> tuple:
    tmp_path.mkdir(parents=True, exist_ok=True)
    fit_count = 40
    tune_count = 30
    hold_count = 5
    coefficient_width = 70

    response_targets = tmp_path / "response_targets.npz"
    np.savez(
        response_targets,
        response_rotation=(
            np.eye(coefficient_width, dtype=np.float32)
            if response_rotation is None
            else response_rotation
        ),
        control_coefficients_fit=np.arange(
            fit_count * coefficient_width, dtype=np.float32
        ).reshape(fit_count, coefficient_width),
        control_coefficients_tune=np.arange(
            tune_count * coefficient_width, dtype=np.float32
        ).reshape(tune_count, coefficient_width),
        perts_fit=np.asarray([f"fit_{i}" for i in range(fit_count)]),
        perts_tune=np.asarray([f"tune_{i}" for i in range(tune_count)]),
        perts_hold=np.asarray([f"hold_{i}" for i in range(hold_count)]),
    )

    holdout = tmp_path / "ctrl19_holdout.npz"
    np.savez(
        holdout,
        cluster_probability_fit=np.full(
            (fit_count, cluster_dimensions), 1.0 / cluster_dimensions, dtype=np.float32
        ),
        cluster_probability_tune=np.full(
            (tune_count, cluster_dimensions),
            1.0 / cluster_dimensions,
            dtype=np.float32,
        ),
        cluster_probability_hold=np.full(
            (hold_count, cluster_dimensions),
            1.0 / cluster_dimensions,
            dtype=np.float32,
        ),
    )

    family64 = tmp_path / "family64.npz"
    np.savez(
        family64,
        family64_fit=np.eye(fit_count, 64, dtype=np.float32),
        family64_tune=np.eye(tune_count, 64, dtype=np.float32),
        family64_hold_proxy=np.eye(hold_count, 64, dtype=np.float32),
    )
    return response_targets, holdout, family64


def test_cluster_descriptor_width_follows_cluster_probability_width(
    tmp_path: Path,
) -> None:
    response_targets, holdout, family64 = _write_descriptor_inputs(
        tmp_path, cluster_dimensions=32
    )

    build = build_cluster64_descriptors(
        response_targets_path=response_targets,
        ctrl19_holdout_path=holdout,
        family64_path=family64,
        knn_k=4,
        expected_cluster_dimensions=32,
        expected_dimensions=160,
    )

    assert build.arrays["feature_fit"].shape == (40, 160)
    assert build.arrays["feature_tune"].shape == (30, 160)
    assert build.arrays["feature_hold_proxy"].shape == (5, 160)
    assert build.metadata.cluster_dimensions == 32
    assert build.metadata.dimensions == 160


def test_cluster_descriptor_svd_tail_ignores_response_rotation(
    tmp_path: Path,
) -> None:
    first_inputs = _write_descriptor_inputs(tmp_path / "first", cluster_dimensions=32)

    rotated = np.flipud(np.eye(70, dtype=np.float32))
    second_inputs = _write_descriptor_inputs(
        tmp_path / "second",
        cluster_dimensions=32,
        response_rotation=rotated,
    )

    first_build = build_cluster64_descriptors(
        response_targets_path=first_inputs[0],
        ctrl19_holdout_path=first_inputs[1],
        family64_path=first_inputs[2],
        knn_k=4,
        expected_cluster_dimensions=32,
        expected_dimensions=160,
    )
    second_build = build_cluster64_descriptors(
        response_targets_path=second_inputs[0],
        ctrl19_holdout_path=second_inputs[1],
        family64_path=second_inputs[2],
        knn_k=4,
        expected_cluster_dimensions=32,
        expected_dimensions=160,
    )

    np.testing.assert_allclose(
        first_build.arrays["feature_fit"],
        second_build.arrays["feature_fit"],
        rtol=0.0,
        atol=0.0,
    )
    np.testing.assert_allclose(
        first_build.arrays["feature_tune"],
        second_build.arrays["feature_tune"],
        rtol=0.0,
        atol=0.0,
    )
    np.testing.assert_allclose(
        first_build.arrays["feature_hold_proxy"],
        second_build.arrays["feature_hold_proxy"],
        rtol=0.0,
        atol=0.0,
    )


def test_ppi_refinement_changes_only_hold_response_svd_block(tmp_path: Path) -> None:
    catalog = tmp_path / "gene_catalog.json"
    catalog.write_text(
        json.dumps(
            {
                "genes": [
                    {"hgnc_id": "HGNC:1", "symbol": "A", "biotype": "protein_coding"},
                    {"hgnc_id": "HGNC:2", "symbol": "B", "biotype": "protein_coding"},
                    {"hgnc_id": "HGNC:3", "symbol": "C", "biotype": "protein_coding"},
                ]
            }
        ),
        encoding="utf-8",
    )
    descriptors = tmp_path / "descriptors.npz"
    feature_fit = np.asarray([[1.0, 2.0, 10.0, 10.0, 5.0, 6.0]], dtype=np.float32)
    feature_tune = np.asarray([[3.0, 4.0, 20.0, 20.0, 7.0, 8.0]], dtype=np.float32)
    feature_hold = np.asarray([[9.0, 9.0, 2.0, 2.0, 1.0, 1.0]], dtype=np.float32)
    np.savez(
        descriptors,
        feature_fit=feature_fit,
        feature_tune=feature_tune,
        feature_hold_proxy=feature_hold,
        perts_fit=np.asarray(["fit_a"]),
        perts_tune=np.asarray(["tune_b"]),
        perts_hold=np.asarray(["hold_c"]),
    )
    family64 = tmp_path / "family64.npz"
    np.savez(
        family64,
        family64_fit=np.zeros((1, 2), dtype=np.float32),
        family64_tune=np.zeros((1, 2), dtype=np.float32),
        family64_hold_proxy=np.zeros((1, 2), dtype=np.float32),
        hgnc_ids_fit=np.asarray(["HGNC:1"]),
        hgnc_ids_tune=np.asarray(["HGNC:2"]),
        hgnc_ids_hold_proxy=np.asarray(["HGNC:3"]),
    )
    ppi = tmp_path / "ppi.npz"
    np.savez(
        ppi,
        E=np.asarray([[1.0, 0.0], [0.0, 1.0], [0.0, 1.0]], dtype=np.float32),
        mask=np.ones(3, dtype=bool),
        hgnc_ids=np.asarray(["HGNC:1", "HGNC:2", "HGNC:3"]),
    )

    result = refine_hold_svd_with_ppi(
        cluster64_descriptors_path=descriptors,
        family64_path=family64,
        gene_catalog_path=catalog,
        ppi_spectral_path=ppi,
        response_svd_start=2,
        response_svd_end=4,
        neighbor_count=1,
        alpha=0.5,
        ppi_power=1.0,
        steps=1,
        expected_dimensions=6,
    )

    np.testing.assert_allclose(result.arrays["feature_fit"], feature_fit)
    np.testing.assert_allclose(result.arrays["feature_tune"], feature_tune)
    np.testing.assert_allclose(result.arrays["feature_hold_proxy"][:, :2], 9.0)
    np.testing.assert_allclose(result.arrays["feature_hold_proxy"][:, 4:], 1.0)
    np.testing.assert_allclose(result.arrays["feature_hold_proxy"][:, 2:4], 11.0)
    assert (
        result.metadata["method"]
        == "ppi_only_hold_response_svd_descriptor_refinement_v1"
    )
    assert result.metadata["changed_column_start"] == 2


def test_prior_fusion_uses_family64_tail_block_for_variable_width_descriptor() -> None:
    feature = {
        "fit": np.zeros((3, 160), dtype=np.float32),
        "tune": np.zeros((1, 160), dtype=np.float32),
        "hold": np.zeros((1, 160), dtype=np.float32),
    }
    feature["fit"][:, -64:-61] = np.eye(3, dtype=np.float32)
    feature["hold"][0, -64] = 1.0
    arrays = HopfieldArrays(
        feature=feature,
        coefficient={},
        matched_delta={},
        gene_shift={"hold": np.zeros((1, 2), dtype=np.float32)},
        perturbations={},
        genes=np.asarray(["g0", "g1"]),
        response_decoder=np.zeros((2, 2), dtype=np.float32),
        bundle_digest="0" * 64,
        response_target_bundle_id="bundle",
        source_digests={},
    )
    config = HopfieldInferenceConfig(
        prior_fusion_enabled=True,
        prior_ridge_lambda=1.0e-6,
        prior_blend_thresh=100.0,
        prior_blend_weight=1.0,
    )

    state = _prepare_prior_fusion(
        memory_features=torch.as_tensor(feature["fit"]),
        memory_values=torch.tensor([[2.0, 0.0], [0.0, 3.0], [0.0, 0.0]], dtype=torch.float32),
        arrays=arrays, config=config, device=torch.device("cpu"), decoder=None,
    )
    fused = _apply_prior_fusion(
        prediction=torch.zeros((1, 2), dtype=torch.float32),
        query_features=torch.as_tensor(feature["hold"]), arrays=arrays,
        config=config, split="hold", prior_state=state,
    )

    assert float(fused[0, 0]) > 1.9
    assert abs(float(fused[0, 1])) < 1.0e-4


def test_residual_correction_uses_configured_response_prior_slice() -> None:
    feature = {
        "fit": np.asarray(
            [
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [10.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float32,
        ),
        "tune": np.zeros((1, 4), dtype=np.float32),
        "hold": np.asarray([[99.0, 1.0, 0.0, 0.0]], dtype=np.float32),
    }
    arrays = HopfieldArrays(
        feature=feature,
        coefficient={
            "fit": np.zeros((3, 2), dtype=np.float32),
            "tune": np.zeros((1, 2), dtype=np.float32),
            "hold": np.zeros((1, 2), dtype=np.float32),
        },
        matched_delta={},
        gene_shift={"hold": np.zeros((1, 2), dtype=np.float32)},
        perturbations={},
        genes=np.asarray(["g0", "g1"]),
        response_decoder=np.zeros((2, 2), dtype=np.float32),
        bundle_digest="0" * 64,
        response_target_bundle_id="bundle",
        source_digests={},
    )
    config = HopfieldInferenceConfig(
        prior_feature_start=1,
        prior_feature_end=3,
        residual_correction_enabled=True,
        residual_correction_mode="attention_residual",
        residual_ridge_lambda=1.0e-6,
        residual_weight=1.0,
    )

    residual_weights = _fit_residual_correction(
        memory_features=torch.as_tensor(feature["fit"]),
        memory_values=torch.tensor([[2.0, 0.0], [0.0, 3.0], [7.0, 7.0]], dtype=torch.float32),
        memory_coefficients=torch.as_tensor(arrays.coefficient["fit"]),
        memory_embedding=torch.eye(3, dtype=torch.float32), arrays=arrays,
        config=config, device=torch.device("cpu"), decoder=None,
    )
    corrected = _apply_residual_correction(
        prediction=torch.zeros((1, 2), dtype=torch.float32),
        query_features=torch.as_tensor(feature["hold"]),
        residual_weights=residual_weights, config=config,
    )

    memory_values = torch.tensor(
        [[2.0, 0.0], [0.0, 3.0], [7.0, 7.0]], dtype=torch.float32
    )
    loo_weights = torch.tensor(
        [[0.0, 0.5, 0.5], [0.5, 0.0, 0.5], [0.5, 0.5, 0.0]],
        dtype=torch.float32,
    )
    residuals_fit = memory_values - loo_weights @ memory_values
    sliced_fit = torch.as_tensor(feature["fit"][:, 1:3])
    sliced_hold = torch.as_tensor(feature["hold"][:, 1:3])
    sliced_eye = torch.eye(2)
    expected = sliced_hold @ torch.linalg.solve(
        sliced_fit.T @ sliced_fit + 1.0e-6 * sliced_eye,
        sliced_fit.T @ residuals_fit,
    )
    full_fit = torch.as_tensor(feature["fit"])
    full_hold = torch.as_tensor(feature["hold"])
    full_eye = torch.eye(4)
    full_descriptor_result = full_hold @ torch.linalg.solve(
        full_fit.T @ full_fit + 1.0e-6 * full_eye,
        full_fit.T @ residuals_fit,
    )

    assert torch.allclose(corrected, expected, atol=1.0e-5, rtol=0.0)
    assert not torch.allclose(corrected, full_descriptor_result, atol=1.0e-3, rtol=0.0)
