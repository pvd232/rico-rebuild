"""Verify response-bundle extraction stages used by coherent family64 training."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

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
    base_metadata = {"schema_version": 1, "base_id": "base"}
    metadata.write_text(
        json.dumps({"schema_version": 1, "base_metadata": base_metadata}),
        encoding="utf-8",
    )

    arrays, raw_metadata = _extract_response_target_base_from_bundle(bundle, metadata)

    assert set(arrays) == set(base_arrays)
    assert "gene_shift_hold" not in arrays
    assert json.loads(raw_metadata) == base_metadata
