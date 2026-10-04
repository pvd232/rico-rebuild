"""Verify response-bundle extraction stages used by coherent family64 training."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from rico.domain.response_targets import (
    SourceArtifactIdentity,
    _array_digests,
    _bundle_id,
)
from rico.stages.response_targets import (
    _extract_coefficient_targets_from_bundle,
    _extract_response_target_base_from_bundle,
)


def test_extract_coefficient_targets_omits_hold_response_arrays(tmp_path: Path) -> None:
    """Keep family64 inputs to fit/tune coefficient targets and perturbation labels."""
    bundle = tmp_path / "response_target_bundle.npz"
    with bundle.open("wb") as stream:
        np.savez_compressed(
            stream,
            coefficient_targets_fit=np.ones((2, 3), dtype=np.float32),
            coefficient_targets_tune=np.full((1, 3), 2.0, dtype=np.float32),
            perts_fit=np.asarray(["A", "B"]),
            perts_tune=np.asarray(["C"]),
            gene_shift_hold=np.full((4, 5), 7.0, dtype=np.float32),
            perts_hold=np.asarray(["D", "E", "F", "G"]),
        )

    extracted = _extract_coefficient_targets_from_bundle(bundle)

    assert set(extracted) == {
        "coefficient_targets_fit",
        "coefficient_targets_tune",
        "perts_fit",
        "perts_tune",
    }
    assert extracted["coefficient_targets_fit"].dtype == np.float32
    assert extracted["coefficient_targets_tune"].shape == (1, 3)


def test_extract_response_target_base_uses_embedded_base_metadata(
    tmp_path: Path,
) -> None:
    """Rebuild the no-hold base from an unrotated response target bundle."""
    bundle = tmp_path / "response_target_bundle.npz"
    metadata = tmp_path / "response_target_bundle.json"
    base_arrays = {
        "response_gene_ids": np.asarray(["G1", "G2"]),
        "perts_fit": np.asarray(["A"]),
        "perts_tune": np.asarray(["B"]),
        "perts_hold": np.asarray(["C"]),
        "matched_delta_fit": np.ones((1, 2), dtype=np.float32),
        "matched_delta_tune": np.ones((1, 2), dtype=np.float32),
        "gene_shift_fit": np.zeros((1, 2), dtype=np.float32),
        "gene_shift_tune": np.zeros((1, 2), dtype=np.float32),
        "coefficient_targets_fit": np.ones((1, 3), dtype=np.float32),
        "coefficient_targets_tune": np.ones((1, 3), dtype=np.float32),
        "control_coefficients_fit": np.ones((1, 3), dtype=np.float32),
        "control_coefficients_tune": np.ones((1, 3), dtype=np.float32),
        "response_decoder": np.ones((2, 3), dtype=np.float32),
    }
    with bundle.open("wb") as stream:
        np.savez_compressed(
            stream,
            **base_arrays,
            gene_shift_hold=np.full((1, 2), 9.0, dtype=np.float32),
        )
    source_artifacts = (
        {
            "name": "source",
            "sha256": "a" * 64,
            "bytes": 1,
        },
    )
    source_models = tuple(
        SourceArtifactIdentity.model_validate(source) for source in source_artifacts
    )
    scoring_array_sha256 = {"global_delta_hold": "b" * 64}
    stale_training_digests = {
        **_array_digests(base_arrays),
        "gene_shift_hold": "c" * 64,
    }
    base_metadata = {
        "schema_version": 1,
        "base_id": _bundle_id(
            stale_training_digests,
            scoring_array_sha256,
            source_models,
        ),
        "fit_perturbation_count": 1,
        "tune_perturbation_count": 1,
        "hold_perturbation_count": 1,
        "canonical_cell_count": 1,
        "control_gene_count": 2,
        "response_gene_count": 2,
        "coordinate_count": 3,
        "canonical_cell_ids_sha256": "d" * 64,
        "control_gene_ids_sha256": "e" * 64,
        "response_gene_ids_sha256": "f" * 64,
        "fit_perturbations_sha256": "1" * 64,
        "tune_perturbations_sha256": "2" * 64,
        "hold_perturbations_sha256": "3" * 64,
        "training_array_sha256": stale_training_digests,
        "scoring_array_sha256": scoring_array_sha256,
        "source_artifacts": source_artifacts,
        "execution_profiles": (
            {
                "stage_id": "stage",
                "metadata_sha256": "4" * 64,
                "method": "method",
                "device": "cpu",
                "precision": "float32",
            },
        ),
        "fit_target_identity_maximum_absolute_error": 0.0,
        "tune_target_identity_maximum_absolute_error": 0.0,
    }
    metadata.write_text(
        json.dumps({"schema_version": 1, "base_metadata": base_metadata}),
        encoding="utf-8",
    )

    arrays, raw_metadata = _extract_response_target_base_from_bundle(bundle, metadata)

    assert set(arrays) == set(base_arrays)
    assert "gene_shift_hold" not in arrays
    extracted_metadata = json.loads(raw_metadata)
    expected_training_digests = _array_digests(base_arrays)
    assert extracted_metadata["training_array_sha256"] == expected_training_digests
    assert "gene_shift_hold" not in extracted_metadata["training_array_sha256"]
    assert extracted_metadata["base_id"] == _bundle_id(
        expected_training_digests,
        scoring_array_sha256,
        source_models,
    )
