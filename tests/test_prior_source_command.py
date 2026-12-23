"""Check catalog, workspace and recorded reference for one prior download."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from viper.repository import read_source

from rico.commands.prior_source import execute_prior_source, summarize_result
from tests.test_model_input_sources import archived_pointers
from tests.test_model_repository_source import init_workspace


def test_prior_command(tmp_path: Path) -> None:
    """Use the selected workspace even when the shell is in another repository."""
    init_workspace(tmp_path)
    catalog = Path(__file__).parents[1] / "configs/priors/source_catalog.json"
    reference = archived_pointers("mil")["manifest"].run
    result = SimpleNamespace(
        status="succeeded", path=tmp_path / "experiments/run.yaml", reference=reference
    )
    with patch("viper.execution.run", return_value=result) as run:
        actual = execute_prior_source(tmp_path, "dorothea_omnipath", catalog=catalog)
    assert run.call_args.kwargs["root"] == tmp_path
    draft = run.call_args.args[0]
    assert draft.experiment.experiment_id == "prior_source_dorothea_omnipath"
    assert draft.source == read_source(tmp_path)
    assert summarize_result(tmp_path, actual) == {
        "status": "succeeded",
        "resolved_run": "experiments/run.yaml",
        "reference": reference.model_dump(mode="json"),
    }


def test_prior_failure(tmp_path: Path) -> None:
    init_workspace(tmp_path)
    catalog = Path(__file__).parents[1] / "configs/priors/source_catalog.json"
    with (
        patch(
            "viper.execution.run",
            return_value=SimpleNamespace(
                status="failed", path=tmp_path / "resolved.yaml"
            ),
        ),
        pytest.raises(RuntimeError, match="VIPER run failed"),
    ):
        execute_prior_source(tmp_path, "dorothea_omnipath", catalog=catalog)
