"""Select the device and committed workspace for RICO experiments."""

from pathlib import Path

from viper import execution
from viper.authoring import ExperimentDraft, RunPlanDraft, plan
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
