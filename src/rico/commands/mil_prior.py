"""Download source files and record which VIPER outputs supply each MIL prior."""

from pathlib import Path

from viper import execution
from viper.authoring import StageDraft, download, experiment, plan, replicate, variant
from viper.http import HttpRequestSpec, HttpRetrievalPolicy
from viper.runtime import CUDAComputeSpec

from rico.plans.mil import artifact
from rico.plans.model_inputs import write_references
from rico.repository import git_source_environment, read_git_source


def download_source(
    stage_id: str,
    request: HttpRequestSpec,
    path: str,
    *,
    redirects: int = 0,
    redirect_hosts: tuple[str, ...] = (),
) -> StageDraft:
    """Limit each provider to its pinned file size and declared redirect hosts."""
    if not request.url.host:
        raise ValueError("Source URL has no host")
    if request.expected_body_bytes is None or request.expected_body_sha256 is None:
        raise ValueError("MIL provider files require a pinned size and SHA-256")
    return download(
        stage_id=stage_id,
        inputs={"source": request},
        outputs={"source": artifact(path)},
        policy=HttpRetrievalPolicy(
            allowed_schemes=frozenset({"https"}),
            allowed_ports=frozenset({443}),
            allowed_hosts=frozenset({request.url.host, *redirect_hosts}),
            max_redirects=redirects,
            max_body_bytes=request.expected_body_bytes,
            timeout_seconds=1800,
        ),
    )


def run_prior(
    root: Path,
    experiment_id: str,
    stages: tuple[StageDraft, ...],
    *,
    estimator: str,
    outputs: dict[str, str],
    seed: int = 0,
    gpu: bool = False,
) -> Path:
    """Record the files that MIL consumes from the final stage.

    Each key in outputs is a model input name. Its value names the file
    produced by VIPER. The two regulatory edge sets share one run.
    """
    study = experiment(
        experiment_id=experiment_id,
        variants=(
            variant(
                "canonical", stages=stages, estimator=stages[-1].outputs[estimator]
            ),
        ),
        replicates=(replicate(seed=seed),),
    )
    source = read_git_source(root)
    with git_source_environment(source):
        result = execution.run(
            plan(
                experiment=study,
                source=source,
                compute=CUDAComputeSpec(model="NVIDIA L4", count=1) if gpu else "cpu",
            ),
            root=root,
        )
    if result.status != "succeeded":
        raise RuntimeError(f"{experiment_id} failed at {result.path}")
    destination = result.path.parent / "source_inputs.json"
    write_references(
        destination,
        {name: result.outputs[key].pointer for name, key in outputs.items()},
    )
    return destination
