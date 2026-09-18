"""Execute authored RICO experiments through VIPER."""

from pathlib import Path

from viper import execution
from viper.authoring import RunPlanDraft, plan
from viper.benchmark import RunArtifactDraft
from viper.execution.results import RunResult
from viper.references import GitSource
from viper.runtime import EnvSpec

from rico.plans.k562.control_programs import (
    declare_control_program_bank_materialization_experiment,
)
from rico.plans.k562.control_state import declare_control_state_experiment


def execute(root: Path, draft: RunPlanDraft) -> RunResult:
    """Compile and execute one authored plan."""
    return execution.run(draft, repository_root=root)


def execute_control_program_bank(
    root: Path,
    *,
    control_residuals: RunArtifactDraft,
    control_residuals_metadata: RunArtifactDraft,
    control_program_panel: RunArtifactDraft,
    source: GitSource,
    env: EnvSpec,
) -> RunResult:
    """Execute the accepted cNMF bank from retained VIPER artifacts."""
    experiment = declare_control_program_bank_materialization_experiment(
        control_residuals=control_residuals,
        control_residuals_metadata=control_residuals_metadata,
        control_program_panel=control_program_panel,
    )
    draft = plan(
        experiment=experiment,
        variant="canonical",
        replicate="seed_0",
        source=source,
        env=env,
    )
    return execute(root, draft)


def execute_control_state(
    root: Path,
    *,
    slim_atlas: RunArtifactDraft,
    control_program_bank: RunArtifactDraft,
    control_program_bank_metadata: RunArtifactDraft,
    response_program_panel: RunArtifactDraft,
    perturbation_splits: RunArtifactDraft,
    source: GitSource,
    env: EnvSpec,
) -> RunResult:
    """Project ctrl19 and build matched-control response residuals."""
    experiment = declare_control_state_experiment(
        slim_atlas=slim_atlas,
        control_program_bank=control_program_bank,
        control_program_bank_metadata=control_program_bank_metadata,
        response_program_panel=response_program_panel,
        perturbation_splits=perturbation_splits,
    )
    draft = plan(
        experiment=experiment,
        variant="canonical",
        replicate="seed_0",
        source=source,
        env=env,
    )
    return execute(root, draft)
