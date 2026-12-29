"""Select the device and committed workspace for RICO experiments."""

from collections.abc import Iterator
from pathlib import Path

from viper import api, execution
from viper.authoring import ExperimentDraft, RunPlanDraft, expand, plan
from viper.benchmark import BenchmarkDraft
from viper.execution.results import RunExecutionResult
from viper.runtime import ComputeSpec, CUDAComputeSpec
from viper.storage import workflow

GPU = CUDAComputeSpec(model="NVIDIA L4", count=1)


def run_study(
    root: Path,
    study: ExperimentDraft,
    *,
    compute: ComputeSpec,
    benchmark: BenchmarkDraft | None = None,
) -> RunExecutionResult:
    """Read the lockfile from the same checkout that owns the result."""
    with workflow(root):
        draft = plan(experiment=study, compute=compute, benchmark=benchmark)
        return execute_plan(root, draft)


def execute_plan(root: Path, draft: RunPlanDraft) -> RunExecutionResult:
    """Return outputs only when VIPER reports a successful run in this workspace."""
    result = execution.run(draft, root=root)
    if result.status != "succeeded":
        raise RuntimeError(f"VIPER run failed at {result.path}")
    return result


def run_experiment(
    root: Path,
    study: ExperimentDraft,
    *,
    compute: ComputeSpec,
    variants: tuple[str, ...] | None = None,
    replicates: tuple[str, ...] | None = None,
    benchmark: BenchmarkDraft | None = None,
) -> Iterator[RunExecutionResult]:
    """Execute selected VIPER cells and yield each result only after verification."""
    with workflow(root):
        drafts = expand(
            study,
            compute=compute,
            variants=variants,
            replicates=replicates,
            benchmark=benchmark,
        )
        for draft in drafts:
            result = execute_plan(root, draft)
            receipt = api.verify_run(run=result.reference, root=root)
            if (
                receipt.status != "ok"
                or receipt.run_status != "succeeded"
                or receipt.run_id != draft.run_id
                or result.run_id != draft.run_id
            ):
                raise RuntimeError(f"VIPER run verification failed at {result.path}")
            if benchmark is not None:
                confirmation = execution.benchmark(result.path, root=root)
                if confirmation.status != "verified":
                    raise RuntimeError(f"VIPER benchmark failed at {confirmation.path}")
            yield result
