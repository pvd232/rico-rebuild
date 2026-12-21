"""Download the pinned files for one source in the RICO prior catalog."""

import argparse
import json
from pathlib import Path
from typing import Any

from viper import execution
from viper.authoring import plan
from viper.execution.results import RunExecutionResult
from viper.storage import workflow

from rico.plans.priors.sources import declare_catalog_source_experiment

DEFAULT_CATALOG = Path("configs/priors/source_catalog.json")


def execute_prior_source(
    root: Path,
    source_id: str,
    *,
    catalog: Path = DEFAULT_CATALOG,
) -> RunExecutionResult:
    """Retrieve each file under the size and digest constraints in the catalog."""
    study = declare_catalog_source_experiment(root / catalog, source_id)
    with workflow(root):
        result = execution.run(plan(experiment=study, framework="numpy"), root=root)
    if result.status != "succeeded":
        raise RuntimeError(f"prior source acquisition failed: {result.status}")
    return result


def summarize_result(root: Path, result: RunExecutionResult) -> dict[str, Any]:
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
