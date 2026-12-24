"""Regression checks: an unreachable worker cannot authorize deletion."""

from pathlib import Path
from unittest.mock import patch

import pytest

from experiments.p7_benchmark import controller


def run_args() -> list[str]:
    return ["controller", "test-worker", "zone", "123", "1000"]


def test_missing_gcloud_never_releases(tmp_path: Path) -> None:
    with (
        patch("sys.argv", run_args()),
        patch.object(controller.shutil, "which", return_value=None),
        patch.object(Path, "home", return_value=tmp_path),
        patch.object(controller, "release") as release,
        pytest.raises(RuntimeError, match="gcloud unavailable"),
    ):
        controller.main()
    release.assert_not_called()


@pytest.mark.parametrize("response", [OSError("missing executable"), b"UNKNOWN\n"])
def test_unknown_worker_status_never_releases(
    tmp_path: Path, response: OSError | bytes
) -> None:
    with (
        patch("sys.argv", run_args()),
        patch.object(controller.shutil, "which", return_value="/fake/gcloud"),
        patch.object(controller, "DATA", tmp_path),
        patch.object(controller.time, "time", side_effect=[0, 1000]),
        patch.object(controller.time, "sleep"),
        patch.object(controller.time, "strftime", return_value="now"),
        patch.object(controller.time, "gmtime", return_value=0),
        patch.object(controller.subprocess, "check_output") as check,
        patch.object(controller, "release") as release,
        pytest.raises(RuntimeError, match="No verified terminal result"),
    ):
        if isinstance(response, OSError):
            check.side_effect = response
        else:
            check.return_value = response
        controller.main()
    release.assert_not_called()
