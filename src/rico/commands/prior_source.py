"""Run one reviewed primitive prior-source acquisition from the source catalog.

This command gives the source catalog in ``configs/priors/source_catalog.json``
a direct user-facing entrypoint. ``build_environment`` records the current Git
source and Python runtime for VIPER. ``execute_prior_source`` declares and runs
the catalog-backed acquisition experiment for one source ID. ``main`` parses
the source ID and prints the resulting run status, resolved run path, and run
reference as JSON.

Example:
    python -m rico.commands.prior_source \
      --root /Users/machina/Developer/ChatGPT/mantra-rebuild \
      --source-id dorothea_omnipath
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from viper import execution
from viper.authoring import plan
from viper.execution.results import RunResult
from viper.references import GitFileRef, GitSource
from viper.runtime import CPUComputeSpec, LocalEnvSpec, observe_python_env

from rico.plans.priors.sources import declare_catalog_source_experiment
from rico.repository import git_source_environment, read_git_source

DEFAULT_CATALOG = Path("configs/priors/source_catalog.json")


def build_environment(root: Path) -> tuple[GitSource, LocalEnvSpec]:
    """Return the current Git source and local Python environment for VIPER."""
    source = read_git_source(root)
    return source, LocalEnvSpec(
        compute=CPUComputeSpec(),
        lockfile=GitFileRef(
            repository=source.repository,
            commit=source.commit,
            path="pyproject.toml",
        ),
        python_env=observe_python_env(),
    )


def execute_prior_source(
    root: Path,
    source_id: str,
    *,
    catalog: Path = DEFAULT_CATALOG,
) -> RunResult:
    """Run the catalog-backed acquisition experiment for one primitive source."""
    catalog_path = catalog if catalog.is_absolute() else root / catalog
    source, environment = build_environment(root)
    experiment = declare_catalog_source_experiment(catalog_path, source_id)
    with git_source_environment(source):
        result = execution.run(
            plan(experiment=experiment, source=source, env=environment),
            repository_root=root,
        )
    if result.status != "succeeded":
        raise RuntimeError(f"prior source acquisition failed: {result.status}")
    return result


def summarize_result(root: Path, result: RunResult) -> dict[str, Any]:
    """Return the command JSON payload for one completed acquisition run."""
    result_path = result.path if result.path.is_absolute() else root / result.path
    return {
        "status": result.status,
        "resolved_run": str(result_path.relative_to(root)),
        "reference": result.reference.model_dump(mode="json"),
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run one reviewed primitive prior-source acquisition."
    )
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG)
    parser.add_argument("--source-id", required=True)
    return parser


def main() -> None:
    """Parse CLI arguments, run the acquisition, and print JSON output."""
    arguments = _parser().parse_args()
    root = arguments.root.resolve()
    result = execute_prior_source(
        root,
        arguments.source_id,
        catalog=arguments.catalog,
    )
    print(json.dumps(summarize_result(root, result), sort_keys=True))


if __name__ == "__main__":
    main()
