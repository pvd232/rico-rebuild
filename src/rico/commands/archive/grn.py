"""Build the curated K562 GRN from reviewed DoRothEA and CollecTRI source runs.

This command turns two primitive source acquisition runs into the retained
``k562_fusion_donor_faithful_mixed_grn`` VIPER experiment. ``source_artifact``
binds one source run to the stage artifact declared by the source catalog.
``build_environment`` records the current Git source and Python runtime.
``execute_grn_build`` declares and runs the curated GRN build. ``main`` parses
run references and prints the resulting run status, resolved run path, and run
reference as JSON.

Example:
    python -m rico.commands.grn \
      --root /Users/machina/Developer/ChatGPT/mantra-rebuild \
      --dorothea-run viper://pvd232/rico_rebuild@REV/experiments/prior_source_dorothea_omnipath/runs/canonical/RUN/resolved.yaml \
      --collectri-run viper://machina/rico@REV/experiments/prior_source_collectri/runs/canonical/RUN/resolved.yaml
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from viper import execution
from viper.artifacts import StageArtifactRef
from viper.authoring import plan, run_artifact
from viper.benchmark import RunArtifactDraft
from viper.execution import resolve_run_reference
from viper.execution.results import RunResult
from viper.references import GitFileRef, GitSource, ResolvedRunRef
from viper.repository import read_source
from viper.runtime import CPUComputeSpec, LocalEnvSpec, observe_python_env

from rico.plans.priors.grn import declare_grn_build_experiment

RunInput = str | Path | ResolvedRunRef


def build_environment(root: Path) -> tuple[GitSource, LocalEnvSpec]:
    """Return the current Git source and local Python environment for VIPER."""
    source = read_source(root)
    return source, LocalEnvSpec(
        compute=CPUComputeSpec(),
        lockfile=GitFileRef(
            repository=source.repository,
            commit=source.commit,
            path="pyproject.toml",
        ),
        python_env=observe_python_env(),
    )


def _run_reference(root: Path, value: RunInput) -> ResolvedRunRef:
    """Resolve one local or cloud run reference for an upstream source run."""
    if isinstance(value, ResolvedRunRef):
        return value
    value_text = str(value)
    source = value_text if value_text.startswith("viper://") else root / value_text
    return resolve_run_reference(root, source)


def source_artifact(
    root: Path,
    run: RunInput,
    *,
    stage_id: str,
    artifact_name: str = "source",
    path: str,
) -> RunArtifactDraft:
    """Bind one primitive source output from a resolved source run."""
    return run_artifact(
        _run_reference(root, run),
        StageArtifactRef(stage_id=stage_id, artifact_name=artifact_name),
        path=path,
        data_role="training",
    )


def execute_grn_build(
    root: Path,
    *,
    dorothea_run: RunInput,
    collectri_run: RunInput,
) -> RunResult:
    """Run the curated GRN build from reviewed source acquisition runs."""
    source, environment = build_environment(root)
    result = execution.run(
        plan(
            experiment=declare_grn_build_experiment(
                dorothea=source_artifact(
                    root,
                    dorothea_run,
                    stage_id="download_dorothea_omnipath_signed_interactions",
                    path="inputs/sources/dorothea_human_signed.tsv",
                ),
                collectri=source_artifact(
                    root,
                    collectri_run,
                    stage_id="download_collectri_interaction_evidence",
                    path="inputs/sources/collectri_human_interaction_evidence.json",
                ),
            ),
            source=source,
            env=environment,
        ),
        repository_root=root,
    )
    if result.status != "succeeded":
        raise RuntimeError(f"curated GRN build failed: {result.status}")
    return result


def summarize_result(root: Path, result: RunResult) -> dict[str, Any]:
    """Return the command JSON payload for one completed GRN build run."""
    result_path = result.path if result.path.is_absolute() else root / result.path
    return {
        "status": result.status,
        "resolved_run": str(result_path.relative_to(root)),
        "reference": result.reference.model_dump(mode="json"),
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build the curated K562 GRN from source acquisition runs."
    )
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--dorothea-run", required=True)
    parser.add_argument("--collectri-run", required=True)
    return parser


def main() -> None:
    """Parse CLI arguments, run the GRN build, and print JSON output."""
    arguments = _parser().parse_args()
    root = arguments.root.resolve()
    result = execute_grn_build(
        root,
        dorothea_run=arguments.dorothea_run,
        collectri_run=arguments.collectri_run,
    )
    print(json.dumps(summarize_result(root, result), sort_keys=True))


if __name__ == "__main__":
    main()
