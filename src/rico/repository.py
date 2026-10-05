"""Bind the current Git commit to its HTTP source identity for Viper."""

from __future__ import annotations

import re
import subprocess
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
