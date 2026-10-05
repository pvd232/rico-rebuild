"""Reconstruct MIL chromatin tensors from original ENCODE and AlphaGenome downloads."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from urllib.parse import urlsplit

from viper import execution
from viper.artifacts import StageArtifactRef
from viper.authoring import (
    StageInputDraft,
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

from rico.commands.prior_source import build_environment
from rico.plans.mil import artifact
from rico.repository import git_source_environment
from rico.stages.priors.regulatory_evidence import regulatory_evidence

FILENAMES = {
    "abc": "abc.bed.gz",
    "ccre": "ccre.bed.gz",
    "gene_cache": "gene_coordinates.npz",
    "region_profiles": "region_profiles.npz",
    "region_metadata": "K562_metadata.json",
    "binding_mapping": "K562_binding_mapping.json",
}


def execute(root: Path, source_inputs: Path) -> Path:
    """Retain raw measurements and fit feature statistics only on FIT-linked regions."""
    root = root.resolve()
    payload = json.loads((root / source_inputs).read_bytes())
    if set(payload) != {"catalog", "partitions", "hgnc"}:
        raise ValueError("Regulatory evidence requires catalog, partitions and HGNC")
    inputs: dict[str, StageInputDraft] = {
        name: RunArtifactDraft.model_validate(value) for name, value in payload.items()
    }
    sources = json.loads(
        (root / "configs/inputs/regulatory_evidence_sources.json").read_bytes()
    )
    if set(sources) != set(FILENAMES):
        raise ValueError("Regulatory evidence source names differ")
    acquisitions = []
    for name, value in sources.items():
        request = HttpRequestSpec.model_validate(value)
        hostname = urlsplit(str(request.url)).hostname
        if hostname is None:
            raise ValueError("Regulatory source URL has no host")
        hosts = {hostname}
        if hostname == "www.encodeproject.org":
            hosts.add("encode-public.s3.amazonaws.com")
        acquisition = download(
            stage_id=f"download_regulatory_{name}",
            inputs={"source": request},
            outputs=StageOutputs(
                source=artifact(f"sources/{FILENAMES[name]}", "training")
            ),
            policy=HttpRetrievalPolicy(
                allowed_schemes=frozenset({"https"}),
                allowed_hosts=frozenset(hosts),
                allowed_ports=frozenset({443}),
                max_redirects=2,
                max_body_bytes=request.expected_body_bytes,
                timeout_seconds=1800,
            ),
        )
        acquisitions.append(acquisition)
        inputs[name] = acquisition.outputs["source"]
    compilation = stage(
        regulatory_evidence,
        stage_id="build_mil_regulatory_evidence",
        inputs=inputs,
        outputs=StageOutputs(
            features=artifact("priors/regulatory_features.npz", "training"),
            metadata=artifact("priors/regulatory_evidence.json", "training"),
        ),
        input_roots="download",
        reuse="verified",
    )
    study = experiment(
        experiment_id="model_mil_regulatory_evidence_source_rebuild",
        variants=(
            variant(
                "canonical",
                stages=(*acquisitions, compilation),
                estimator=compilation.outputs["features"],
            ),
        ),
        replicates=(replicate(seed=0),),
    )
    source, environment = build_environment(root)
    with git_source_environment(source):
        result = execution.run(
            plan(experiment=study, source=source, env=environment), repository_root=root
        )
    if result.status != "succeeded":
        raise RuntimeError(f"Regulatory evidence reconstruction failed: {result.path}")
    reference = run_artifact(
        result.reference,
        StageArtifactRef(
            stage_id="build_mil_regulatory_evidence", artifact_name="features"
        ),
        path="inputs/mil/regulatory_features.npz",
        data_role="training",
    )
    destination = result.path.parent / "source_inputs.json"
    destination.write_text(
        json.dumps({"regulatory_assets": reference.model_dump(mode="json")}, indent=2)
        + "\n"
    )
    return destination


def main() -> None:
    """Read native source references and print the completed regulatory tensor reference."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--source-inputs", type=Path, required=True)
    args = parser.parse_args()
    print(execute(args.root, args.source_inputs))


if __name__ == "__main__":
    main()
