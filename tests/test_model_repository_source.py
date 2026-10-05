"""Check HTTP source identity for the checkout's current SSH Git transport."""

import subprocess
from pathlib import Path

import pytest

from rico.repository import git_source_environment, read_git_source


@pytest.mark.parametrize(
    "remote",
    (
        "git@github.com:pvd232/rico-rebuild.git",
        "https://github.com/pvd232/rico-rebuild.git",
    ),
)
def test_git_source_preserves_transport_and_records_actual_commit(
    tmp_path: Path, remote: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Normalize source identity while leaving the selected remote unchanged."""

    def git(*args: str) -> str:
        return subprocess.check_output(
            ["git", "-C", str(tmp_path), *args], text=True
        ).strip()

    git("init", "-q")
    (tmp_path / "viper.toml").write_text("[workspace]\nschema_version = 2\n")
    git("add", "viper.toml")
    git(
        "-c",
        "user.name=Fixture",
        "-c",
        "user.email=fixture@example.org",
        "commit",
        "-qm",
        "Initialize fixture",
    )
    git("remote", "add", "origin", remote)
    source = read_git_source(tmp_path)
    assert str(source.repository) == "https://github.com/pvd232/rico-rebuild.git"
    assert source.commit == git("rev-parse", "HEAD")
    assert git("remote", "get-url", "origin") == remote
    monkeypatch.setenv("GIT_CONFIG_COUNT", "1")
    monkeypatch.setenv("GIT_CONFIG_KEY_0", "core.quotepath")
    monkeypatch.setenv("GIT_CONFIG_VALUE_0", "false")
    with git_source_environment(source):
        assert git("remote", "get-url", "origin") == str(source.repository)
        assert git("config", "core.quotepath") == "false"
        with pytest.raises(RuntimeError, match="execution stopped"):
            with git_source_environment(source):
                assert git("remote", "get-url", "origin") == str(source.repository)
                raise RuntimeError("execution stopped")
        assert git("remote", "get-url", "origin") == str(source.repository)
    assert git("remote", "get-url", "origin") == remote
    assert git("config", "core.quotepath") == "false"
