"""Exercise VIPER source discovery in a workspace outside the current directory."""

import os
import subprocess
from pathlib import Path

import pytest
from viper.repository import read_source
from viper.storage import workflow


def git(root: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()


def init_workspace(
    root: Path, remote: str = "https://github.com/pvd232/rico-rebuild.git"
) -> None:
    """Give the fixture a committed lockfile and a real Git origin."""
    git(root, "init", "-q")
    (root / "viper.toml").write_text(
        "[workspace]\nschema_version = 2\n[storage]\ndestination = 'local'\n"
    )
    if not (root / "uv.lock").exists():
        (root / "uv.lock").touch()
    git(root, "add", "viper.toml", "uv.lock")
    git(
        root,
        "-c",
        "user.name=Fixture",
        "-c",
        "user.email=fixture@example.org",
        "commit",
        "-qm",
        "Initialize fixture",
    )
    git(root, "remote", "add", "origin", remote)


@pytest.mark.parametrize(
    "remote",
    (
        "git@github.com:pvd232/rico-rebuild.git",
        "ssh://git@github.com/pvd232/rico-rebuild.git",
        "https://github.com/pvd232/rico-rebuild.git",
    ),
)
def test_source_identity(
    tmp_path: Path, remote: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Recognize the same repository without overriding the user's Git transport."""
    init_workspace(tmp_path, remote)
    monkeypatch.setenv("GIT_CONFIG_COUNT", "1")
    monkeypatch.setenv("GIT_CONFIG_KEY_0", "core.quotepath")
    monkeypatch.setenv("GIT_CONFIG_VALUE_0", "false")
    with workflow(tmp_path):
        source = read_source()
        assert str(source.repository) == "https://github.com/pvd232/rico-rebuild"
        assert source.commit == git(tmp_path, "rev-parse", "HEAD")
        assert git(tmp_path, "remote", "get-url", "origin") == remote
        assert os.environ["GIT_CONFIG_COUNT"] == "1"
        assert git(tmp_path, "config", "core.quotepath") == "false"
    assert git(tmp_path, "remote", "get-url", "origin") == remote
