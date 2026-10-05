"""Bind the current Git commit to its HTTP source identity for Viper."""

from __future__ import annotations

import os
import re
import subprocess
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from viper.references import GitSource
from viper.repository import resolve_root


def read_git_source(root: Path) -> GitSource:
    """Normalize an SSH transport URL for Viper while preserving Git configuration."""
    root = resolve_root(root)
    commit = subprocess.check_output(
        ["git", "-C", str(root), "rev-parse", "HEAD"], text=True
    ).strip()
    repository = subprocess.check_output(
        ["git", "-C", str(root), "remote", "get-url", "origin"], text=True
    ).strip()
    scp_url = re.fullmatch(r"git@([^/:]+):(.+)", repository)
    if scp_url is not None:
        repository = f"https://{scp_url[1]}/{scp_url[2]}"
    return GitSource.model_validate({"repository": repository, "commit": commit})


@contextmanager
def git_source_environment(source: GitSource) -> Iterator[None]:
    """Expose the HTTP source URL to Viper's Git checks for this execution only.

    Viper compares ``git remote get-url origin`` with the HTTP GitSource URL.
    A process-scoped Git URL rewrite reconciles SSH transport with that source
    identity; the repository configuration and existing process overrides survive.
    """
    count = int(os.environ.get("GIT_CONFIG_COUNT", "0"))
    updates = {
        "GIT_CONFIG_COUNT": str(count + 1),
        f"GIT_CONFIG_KEY_{count}": f"url.{source.repository}.insteadOf",
        f"GIT_CONFIG_VALUE_{count}": (
            f"git@{source.repository.host}:{(source.repository.path or '').lstrip('/')}"
        ),
    }
    previous = {name: os.environ.get(name) for name in updates}
    os.environ.update(updates)
    try:
        yield
    finally:
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
