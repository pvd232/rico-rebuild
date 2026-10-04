"""Observe local model links and the Viper repository storage boundary."""

import hashlib
import json
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]


def test_retired_root_directories_have_no_aliases() -> None:
    """Require one local home for historical files and presentation exports."""
    for name in (
        "artifacts",
        "evidence",
        "provenance",
        "references",
        "reports",
        "output",
    ):
        assert not (ROOT / name).exists(), name
        assert not (ROOT / name).is_symlink(), name


@pytest.mark.parametrize(
    "filename,fields",
    [
        (
            "direct_mil.json",
            (
                "configuration",
                "input_manifest",
                "native_candidate",
                "native_confirmation",
                "release_verification",
                "artifact_index",
                "artifact_index_publication",
                "publication",
                "methods",
                "previous_historical_pointer",
            ),
        ),
        (
            "asymmetric_hopfield.json",
            (
                "configuration",
                "release_verification",
                "cloud_publication",
                "historical_pointer",
            ),
        ),
    ],
)
def test_current_model_pointers_resolve_local_records(
    filename: str, fields: tuple[str, ...]
) -> None:
    """Follow the paths a reader uses to inspect either adopted model."""
    model = json.loads((ROOT / "models" / filename).read_text())
    for field in fields:
        assert (ROOT / model[field]).is_file(), (filename, field, model[field])


def test_mil_checkpoint_keeps_its_producing_run_identity() -> None:
    """A local directory migration must preserve the published checkpoint."""
    model = json.loads((ROOT / "models/direct_mil.json").read_text())
    checkpoint = model["selected_checkpoint"]
    assert (
        checkpoint["sha256"]
        == "59471521d1aa1be24708c8acd6579cc6d18f3b5414693e2d9c2511d0e9d99859"
    )
    assert checkpoint["stored_at"]["path"].startswith("experiments/")
    assert model["native_candidate"].startswith("experiments/")


@pytest.mark.parametrize("filename", ["direct_mil.json", "asymmetric_hopfield.json"])
def test_native_benchmark_authenticates_relocated_run(filename: str) -> None:
    """Match each restored run's bytes to its independent benchmark record."""
    model = json.loads((ROOT / "models" / filename).read_text())
    benchmark_path = model.get("native_confirmation", model["release_verification"])
    benchmark = yaml.safe_load((ROOT / benchmark_path).read_text())
    run = benchmark["run"]
    data = (ROOT / run["stored_at"]["path"]).read_bytes()
    assert len(data) == run["bytes"]
    assert hashlib.sha256(data).hexdigest() == run["sha256"]
