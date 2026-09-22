"""Tests for response-target bundle unrotation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from rico.commands import unrotate_response_targets as command


class _FakeBaseMetadata:
    """Minimal metadata object used by the conversion unit test."""

    def __init__(self) -> None:
        self.source_artifacts: tuple[Any, ...] = ()
        self.scoring_array_sha256: dict[str, str] = {}

    def model_copy(self, *, update: dict[str, Any]) -> "_FakeBaseMetadata":
        copied = _FakeBaseMetadata()
        copied.__dict__.update(self.__dict__)
        copied.__dict__.update(update)
        return copied


class _FakeBundleMetadata:
    """Minimal bundle metadata object used by the conversion unit test."""

    def __init__(self) -> None:
        self.source_artifacts: tuple[Any, ...] = ()
        self.base_metadata = _FakeBaseMetadata()
        self.base_id = "0" * 64
        self.bundle_id = "1" * 64
        self.training_array_sha256: dict[str, str] = {}

    @classmethod
    def model_validate_json(cls, value: str) -> "_FakeBundleMetadata":
        json.loads(value)
        return cls()

    def model_copy(self, *, update: dict[str, Any]) -> "_FakeBundleMetadata":
        copied = _FakeBundleMetadata()
        copied.__dict__.update(self.__dict__)
        copied.__dict__.update(update)
        return copied

    def model_dump_json(self, *, indent: int | None = None) -> str:
        return json.dumps(
            {
                "base_id": self.base_id,
                "bundle_id": self.bundle_id,
                "training_array_sha256": self.training_array_sha256,
            },
            indent=indent,
        )


def test_unrotate_response_target_bundle_rotates_control_coefficients(
    tmp_path: Path, monkeypatch: Any
) -> None:
    """Control coefficients must share the same basis as response coefficients."""
    monkeypatch.setattr(command, "ResponseTargetBundleMetadata", _FakeBundleMetadata)

    input_path = tmp_path / "input.npz"
    metadata_path = tmp_path / "input.json"
    output_path = tmp_path / "output.npz"
    output_metadata_path = tmp_path / "output.json"

    rotation = np.asarray([[0.0, 1.0], [1.0, 0.0]], dtype=np.float32)
    coefficient_fit = np.asarray([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    coefficient_tune = np.asarray([[5.0, 6.0]], dtype=np.float32)
    control_fit = np.asarray([[7.0, 8.0], [9.0, 10.0]], dtype=np.float32)
    control_tune = np.asarray([[11.0, 12.0]], dtype=np.float32)
    decoder = np.asarray([[1.0, 0.0], [0.0, 2.0], [3.0, 4.0]], dtype=np.float32)

    np.savez(
        input_path,
        coefficient_targets_fit=coefficient_fit,
        coefficient_targets_tune=coefficient_tune,
        control_coefficients_fit=control_fit,
        control_coefficients_tune=control_tune,
        response_decoder=decoder,
        response_rotation=rotation,
        perts_fit=np.asarray(["fit_a", "fit_b"]),
        perts_tune=np.asarray(["tune_a"]),
        perts_hold=np.asarray(["hold_a"]),
        response_gene_ids=np.asarray(["g1", "g2", "g3"]),
        matched_delta_fit=np.zeros((2, 3), dtype=np.float32),
        matched_delta_tune=np.zeros((1, 3), dtype=np.float32),
        gene_shift_fit=np.zeros((2, 3), dtype=np.float32),
        gene_shift_tune=np.zeros((1, 3), dtype=np.float32),
        gene_shift_hold=np.zeros((1, 3), dtype=np.float32),
    )
    metadata_path.write_text("{}", encoding="utf-8")

    result = command.unrotate_response_target_bundle(
        input_path=input_path,
        metadata_path=metadata_path,
        output_path=output_path,
        output_metadata_path=output_metadata_path,
    )

    with np.load(output_path, allow_pickle=False) as output:
        assert "response_rotation" not in output.files
        np.testing.assert_allclose(
            output["coefficient_targets_fit"], coefficient_fit @ rotation
        )
        np.testing.assert_allclose(
            output["coefficient_targets_tune"], coefficient_tune @ rotation
        )
        np.testing.assert_allclose(
            output["control_coefficients_fit"], control_fit @ rotation
        )
        np.testing.assert_allclose(
            output["control_coefficients_tune"], control_tune @ rotation
        )
        np.testing.assert_allclose(output["response_decoder"], decoder @ rotation)

    assert result["fit_reconstruction_max_abs_delta"] == 0.0
    assert result["tune_reconstruction_max_abs_delta"] == 0.0
    assert result["control_fit_coefficients_rotated"] is True
    assert result["control_tune_coefficients_rotated"] is True
