"""Exercise controller paths without credentials, CUDA, or a resource allocation."""

import argparse
from pathlib import Path
from unittest.mock import patch

import pytest

from . import phase1 as p


def test_grid() -> None:
    recipes = p.grid()
    assert list(recipes)[0] == p.CONTROL
    assert {(c["init_steps"], c["projection_lr"]) for c in recipes.values()} == {
        (d, r) for d in (1, 2, 4, 8, 16) for r in (0.0001, 0.0003, 0.001, 0.003)
    }
    for key, recipe in recipes.items():
        assert p.trial(key, "revision")["stop"] == 32
        assert all(
            v == p.DEFAULT[k]
            for k, v in recipe.items()
            if k not in ("projection_lr", "init_steps")
        )
        assert sum("model-" in f for f in p.files(key == p.CONTROL)) == 7


def test_control_and_retry(tmp_path: Path) -> None:
    args = argparse.Namespace(action="grid", launch=True, cards=16, zone="asia-east1-a")
    with (
        patch.object(p.subprocess, "check_output", return_value=b""),
        patch.object(p, "payload"),
        patch.object(p, "lane") as launch,
        patch.object(p.shutil, "which", return_value="mock"),
        patch.object(p.shutil, "disk_usage") as space,
        patch.object(p, "validate") as check,
    ):
        space.return_value.free = 20 * 10**9
        with pytest.raises(ValueError, match="control first"):
            p.schedule(args, "revision", tmp_path)
        (tmp_path / p.CONTROL).mkdir()
        check.side_effect = ValueError("parity")
        with pytest.raises(ValueError, match="parity"):
            p.schedule(args, "revision", tmp_path)
        check.side_effect = None
        args.launch = False
        with pytest.raises(ValueError, match="--launch"):
            p.schedule(args, "revision", tmp_path)
        launch.assert_not_called()
        args.launch = True
        p.schedule(args, "revision", tmp_path)
        lanes = [call.args[-1] for call in launch.call_args_list]
        assert sorted(map(len, lanes)) == [1] * 13 + [2] * 3
        assert sorted(k for lane in lanes for k in lane) == sorted(
            set(p.grid()) - {p.CONTROL}
        )
        launch.reset_mock()
        for key in p.grid():
            (tmp_path / key).mkdir(exist_ok=True)
        p.schedule(args, "revision", tmp_path)
        launch.assert_not_called()
