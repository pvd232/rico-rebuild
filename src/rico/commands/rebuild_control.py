"""Reconstruct the separate control predictor and FIT-fitted response shifts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from viper import execution
from viper.artifacts import StageArtifactRef
from viper.authoring import download, experiment, plan, replicate, run_artifact, variant
from viper.benchmark import RunArtifactDraft
from viper.http import HttpRequestSpec, HttpRetrievalPolicy
from viper.outputs import StageOutputs
from viper.runtime import CUDAComputeSpec

from rico.commands.prior_source import build_environment
from rico.plans.mil import artifact
from rico.plans.priors.control import declare_control_reconstruction
from rico.repository import git_source_environment


def execute(root: Path, source_inputs: Path) -> Path:
    """Keep the existing control regulatory prior pending its dedicated repair."""
    root = root.resolve()
    payload = json.loads((root / source_inputs).read_bytes())
    inputs = {
        name: RunArtifactDraft.model_validate(value) for name, value in payload.items()
    }
    request = HttpRequestSpec.model_validate_json(
        (root / "configs/inputs/control_regulatory_prior.json").read_bytes()
    )
    prior = download(
        stage_id="download_control_regulatory_prior",
        inputs={"source": request},
        outputs=StageOutputs(
            source=artifact("control/regulatory_prior.npz", "training")
        ),
        policy=HttpRetrievalPolicy(
            allowed_schemes=frozenset({"https"}),
            allowed_hosts=frozenset({"storage.googleapis.com"}),
            allowed_ports=frozenset({443}),
            max_redirects=0,
            max_body_bytes=request.expected_body_bytes,
            timeout_seconds=600,
        ),
    )
    stages = declare_control_reconstruction(
        {
            **{
                name: item
                for name, item in inputs.items()
                if not name.startswith("annotation/")
            },
            "grn_ppr_src": prior.outputs["source"],
        },
        {
            name.removeprefix("annotation/"): item
            for name, item in inputs.items()
            if name.startswith("annotation/")
        },
    )
    study = experiment(
        experiment_id="model_control_modern_annotation_source_rebuild",
        variants=(
            variant(
                "canonical",
                stages=(prior, *stages),
                estimator=stages[-1].outputs["control_components"],
            ),
        ),
        replicates=(replicate(seed=0),),
    )
    source, environment = build_environment(root)
    environment = environment.model_copy(
        update={"compute": CUDAComputeSpec(model="NVIDIA L4", count=1)}
    )
    with git_source_environment(source):
        result = execution.run(
            plan(experiment=study, source=source, env=environment), repository_root=root
        )
    if result.status != "succeeded":
        failure = result.latest_attempt.failure
        detail = failure.message if failure is not None else result.status
        raise RuntimeError(f"Control reconstruction failed: {detail}; {result.path}")
    reference = run_artifact(
        result.reference,
        StageArtifactRef(
            stage_id="fit_control_shifts", artifact_name="control_components"
        ),
        path="inputs/control/components.pt",
        data_role="validation",
    )
    destination = result.path.parent / "source_inputs.json"
    destination.write_text(
        json.dumps({"control_components": reference.model_dump(mode="json")}, indent=2)
        + "\n"
    )
    return destination


def main() -> None:
    """Read completed numerical and prior references and run the control fits."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--source-inputs", type=Path, required=True)
    args = parser.parse_args()
    print(execute(args.root, args.source_inputs))


if __name__ == "__main__":
    main()
