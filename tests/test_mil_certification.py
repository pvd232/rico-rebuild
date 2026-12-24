"""Check frozen-input download declarations and exact prediction comparisons."""

import json
from pathlib import Path

import numpy as np
import pytest
from viper.authoring import DownloadSpecDraft
from viper.roles import DataRole

from rico.commands.certify_mil import (
    FrozenMILBundle,
    compare_predictions,
    declare_bundle,
)
from rico.plans.model_inputs import DATASET_FILES
from rico.priors.sources import PrimitiveSourceFile


def test_string112_download_catalogue_identifies_selected_checkpoint() -> None:
    """Use the verified checkpoint with unchanged prepared-input download identities."""
    root = Path(__file__).resolve().parents[1]
    model = json.loads(
        (root / "models/archive/direct_mil_string112_20261007.json").read_text()
    )
    inputs = json.loads((root / model["model_inputs"]).read_text())
    current = FrozenMILBundle.model_validate_json(
        (root / inputs["storage"]["frozen_download_catalogue"]).read_bytes()
    )
    original = FrozenMILBundle.model_validate_json(
        (
            root / "experiments/mil_string112_certification_20261006/bundle.json"
        ).read_bytes()
    )
    assert current.model_id == model["model_id"]
    assert current.checkpoint_sha256 == model["selected_checkpoint"]["sha256"]
    assert current.checkpoint_sha256 != original.checkpoint_sha256
    assert current.files == original.files
    assert current.original_source_records == original.original_source_records


def bundle() -> FrozenMILBundle:
    """Identify every prepared input without supplying response values to training."""
    names = {*DATASET_FILES["mil"], "benchmark_split", "benchmark_truth"}
    return FrozenMILBundle(
        schema_version=1,
        model_id="frozen_mil",
        checkpoint_sha256="a" * 64,
        original_source_records=("experiments/original/sources.json",),
        files={
            name: PrimitiveSourceFile.model_validate(
                {
                    "file_id": name,
                    "filename": name + ".bin",
                    "sha256": "b" * 64,
                    "bytes": 100,
                    "media_type": "application/octet-stream",
                    "request": {
                        "method": "GET",
                        "url": "https://storage.googleapis.com/bucket/" + name,
                        "credentials": {
                            "variable": "RICO_DATA_TOKEN",
                            "header": "authorization",
                            "prefix": "Bearer ",
                            "authorized_origins": [
                                {
                                    "scheme": "https",
                                    "host": "storage.googleapis.com",
                                    "port": 443,
                                }
                            ],
                        },
                    },
                }
            )
            for name in names
        },
    )


def test_bundle_declares_exact_bytes_and_separates_benchmark_files() -> None:
    """Keep native downloads byte-pinned and HOLD inputs outside validation roles."""
    declaration = declare_bundle(bundle(), "frozen_inputs")
    stages = declaration.variants["frozen"].stages
    assert set(stages) == {"download_mil_" + name for name in bundle().files}
    for stage_id, stage in stages.items():
        name = stage_id.removeprefix("download_mil_")
        assert isinstance(stage.spec, DownloadSpecDraft)
        request = stage.spec.inputs["source"]
        assert request.expected_body_sha256 == "b" * 64
        assert request.expected_body_bytes == 100
        assert request.credentials is not None
        assert stage.spec.outputs["source"].data_role == (
            DataRole.TUNE if name in DATASET_FILES["mil"] else DataRole.BENCHMARK
        )


def test_bundle_rejects_missing_input() -> None:
    """Reject an incomplete bundle before native execution can begin."""
    retained = bundle()
    retained.files.pop("dependency")
    with pytest.raises(ValueError, match="file names differ"):
        declare_bundle(retained, "incomplete")


@pytest.mark.parametrize("changed", [None, "prediction", "target", "perts", "genes"])
def test_comparison_detects_prediction_target_and_axis_changes(
    tmp_path: Path, changed: str | None
) -> None:
    """Reject changed values or identities even when file shapes and keys match."""
    arrays = {
        "prediction": np.asarray([[1.0, 2.0, 3.0], [-1.0, 1.0, 2.0]]),
        "target": np.asarray([[1.0, 2.0, 3.0], [-1.0, 1.0, 2.0]]),
        "perts": np.asarray(["A", "B"]),
        "genes": np.asarray(["X", "Y", "Z"]),
    }
    reference = tmp_path / "reference.npz"
    candidate = tmp_path / "candidate.npz"
    np.savez(reference, **arrays)
    if changed in {"prediction", "target"}:
        arrays[changed][0, 0] += 0.01
    elif changed is not None:
        arrays[changed] = arrays[changed][::-1]
    np.savez(candidate, **arrays)
    if changed is None:
        result = compare_predictions(reference, candidate)
        assert result["exact"] is True
        assert set(result["checked_arrays"]) == set(arrays)
    else:
        with pytest.raises(AssertionError):
            compare_predictions(reference, candidate)
