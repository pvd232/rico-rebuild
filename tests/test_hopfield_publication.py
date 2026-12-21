"""Observe confirmation checks before publishing an original-source Hopfield run."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from rico.commands.publish_hopfield_benchmark import execute
from rico.plans.model_inputs import DATASET_FILES

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("confirm", (False, True))
def test_cloud_publication_rejects_unverified_candidate(
    tmp_path: Path, confirm: bool
) -> None:
    """Keep unconfirmed and failed confirmations out of cloud publication."""
    candidate = SimpleNamespace(status="succeeded", path=tmp_path / "resolved.yaml")
    confirmation = SimpleNamespace(status="failed", path=tmp_path / "benchmark.yaml")
    with (
        patch(
            "rico.commands.publish_hopfield_benchmark.load_model_inputs",
            return_value={
                name: Mock()
                for name in (
                    *DATASET_FILES["hopfield"],
                    "benchmark_split",
                    "benchmark_truth",
                )
            },
        ),
        patch(
            "rico.commands.publish_hopfield_benchmark.declare_hopfield",
            return_value=(Mock(), Mock()),
        ),
        patch("rico.commands.publish_hopfield_benchmark.plan"),
        patch("viper.execution.run", return_value=candidate),
        patch("viper.execution.benchmark", return_value=confirmation),
        patch("viper.cloud.publish") as promote,
    ):
        with pytest.raises(RuntimeError, match="requires independent verification"):
            execute(
                ROOT,
                "publication_test",
                confirm=confirm,
                publish_cloud=True,
                model_inputs=ROOT
                / "archive/configs/inputs/hopfield_filtered_ot_20261005.json",
            )
        promote.assert_not_called()


def test_cloud_publication_uses_confirmed_candidate_without_historical_hash(
    tmp_path: Path,
) -> None:
    """Publish the confirmed run without demanding an older model's checkpoint."""
    candidate = SimpleNamespace(status="succeeded", path=tmp_path / "resolved.yaml")
    confirmation = SimpleNamespace(status="verified", path=tmp_path / "benchmark.yaml")
    reference = Mock()
    reference.model_dump.return_value = {"kind": "resolved_run"}
    with (
        patch(
            "rico.commands.publish_hopfield_benchmark.load_model_inputs",
            return_value={
                name: Mock()
                for name in (
                    *DATASET_FILES["hopfield"],
                    "benchmark_split",
                    "benchmark_truth",
                )
            },
        ),
        patch(
            "rico.commands.publish_hopfield_benchmark.declare_hopfield",
            return_value=(Mock(), Mock()),
        ),
        patch("rico.commands.publish_hopfield_benchmark.plan"),
        patch("viper.execution.run", return_value=candidate),
        patch("viper.execution.benchmark", return_value=confirmation),
        patch("viper.cloud.publish", return_value=reference) as promote,
    ):
        result = execute(
            ROOT,
            "publication_test",
            publish_cloud=True,
            model_inputs=ROOT
            / "archive/configs/inputs/hopfield_filtered_ot_20261005.json",
        )
    assert promote.call_args.args[0] == candidate.path
    assert promote.call_args.kwargs["root"] == ROOT
    assert result["independently_verified"] is True
    assert result["cloud_run"] == reference.model_dump(mode="json")
