"""Publish one Family64 refit for the three paper runs, preserving benchmark refs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from viper import execution
from viper.artifacts import StageArtifactRef
from viper.authoring import (
    download,
    experiment,
    plan,
    replicate,
    run_artifact,
    stage,
    variant,
)
from viper.benchmark import RunArtifactDraft
from viper.http import HttpRequestSpec, HttpRetrievalPolicy
from viper.outputs import StageOutputs
from viper.references import GitFileRef
from viper.runtime import CUDAComputeSpec, LocalEnvSpec, observe_python_env

from rico.plans.asymmetric_hopfield import artifact
from rico.repository import git_source_environment, read_git_source
from rico.stages.hopfield.keywords import FamilyConfig, restore_keywords


def prepare(
    root: Path,
    hopfield: Path,
    mil: Path,
    url: str,
    *,
    penalty: int = 100000,
    width: int = 64,
) -> Path:
    """Verify the annotation source and refit only the family input.

    The archived MIL dependency provides the shared FIT response frame.
    Keep the benchmark split, outcomes, TUNE truth, teacher, donor keys
    and original scalar calibration bound to their original producers.
    """
    inputs = {
        k: RunArtifactDraft.model_validate(v)
        for k, v in json.loads(hopfield.read_bytes()).items()
    }
    dependency = RunArtifactDraft.model_validate(
        json.loads(mil.read_bytes())["dependency"]
    )
    bundle = json.loads(
        (root / "experiments/hopfield_certification_20261007/bundle.json").read_bytes()
    )
    request = HttpRequestSpec.model_validate(
        dict(
            url=url,
            version="rico-keywords-20261220",
            expected_body_sha256="30841c3ba0e30070a577a0f2ebc62a3d27bf880003891725a3726f2d014d6502",
            expected_body_bytes=690070,
            credentials=bundle["files"]["fit_data"]["request"]["credentials"],
        )
    )
    acquired = download(
        stage_id="download_annotations",
        inputs={"source": request},
        outputs=StageOutputs(source=artifact("keywords.zip")),
        policy=HttpRetrievalPolicy(
            allowed_schemes=frozenset({"https"}),
            allowed_hosts=frozenset({"storage.googleapis.com"}),
            allowed_ports=frozenset({443}),
            max_redirects=0,
            max_body_bytes=690070,
            timeout_seconds=120,
        ),
    )
    refit = stage(
        restore_keywords,
        stage_id="refit_family",
        config=FamilyConfig(penalty=penalty, width=width),
        inputs={
            "fit_data": inputs["fit_data"],
            "queries": inputs["queries"],
            "dependency": dependency,
            "annotations": acquired.outputs["source"],
        },
        outputs=StageOutputs(
            fit_data=artifact("fit_data.pt"),
            queries=artifact("queries.pt"),
            comparison=artifact("comparison.json"),
        ),
        file_access="declared",
        input_roots="download",
        reuse="never",
    )
    study = experiment(
        experiment_id=(
            "paper_keywords_inputs"
            if (penalty, width) == (100000, 64)
            else f"paper_sweep_inputs_p{penalty}_w{width}"
        ),
        variants=(
            variant(
                "expanded",
                stages=(acquired, refit),
                estimator=refit.outputs["fit_data"],
            ),
        ),
        replicates=(replicate(seed=123457),),
    )
    source = read_git_source(root)
    env = LocalEnvSpec(
        compute=CUDAComputeSpec(model="NVIDIA L4", count=1),
        lockfile=GitFileRef(
            repository=source.repository, commit=source.commit, path="pyproject.toml"
        ),
        python_env=observe_python_env(),
    )
    with git_source_environment(source):
        result = execution.run(
            plan(experiment=study, source=source, env=env), repository_root=root
        )
    if result.status != "succeeded":
        raise RuntimeError(f"Family64 preparation failed at {result.path}")
    for name in ("fit_data", "queries"):
        inputs[name] = run_artifact(
            result.reference,
            StageArtifactRef(stage_id="refit_family", artifact_name=name),
            path=f"inputs/hopfield/{name}.pt",
            data_role="validation",
        )
    dest = result.path.parent / "model_inputs.json"
    dest.write_text(
        json.dumps({k: v.model_dump(mode="json") for k, v in inputs.items()}, indent=2)
        + "\n"
    )
    return dest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hopfield", type=Path, required=True)
    parser.add_argument("--mil", type=Path, required=True)
    parser.add_argument("--url", required=True)
    parser.add_argument("--penalty", type=int, default=100000)
    parser.add_argument("--width", type=int, choices=(64, 128), default=64)
    args = parser.parse_args()
    print(
        prepare(
            Path.cwd(),
            args.hopfield,
            args.mil,
            args.url,
            penalty=args.penalty,
            width=args.width,
        )
    )
