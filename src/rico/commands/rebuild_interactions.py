"""Rebuild PPI and CORUM coordinates from verified original provider downloads."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from viper import execution
from viper.artifacts import StageArtifactRef
from viper.authoring import plan, run_artifact
from viper.benchmark import RunArtifactDraft

from rico.commands.prior_source import build_environment
from rico.plans.priors.interactions import (
    InteractionBuildConfigs,
    InteractionSourceArtifacts,
    declare_interaction_family_experiment,
)
from rico.priors.interactions import (
    INTERACTION_SOURCES,
    CompressionConfig,
    CorumConfig,
    PpiUnionConfig,
    SourceIdentity,
)
from rico.priors.sources import load_prior_source_catalog
from rico.repository import git_source_environment


def execute(root: Path, source_inputs: Path) -> Path:
    """Persist the union, spectral coordinates and CORUM compression separately."""
    root = root.resolve()
    payload = json.loads((root / source_inputs).read_bytes())
    inputs = {
        name: RunArtifactDraft.model_validate(value) for name, value in payload.items()
    }
    catalog = load_prior_source_catalog(root / "configs/priors/source_catalog.json")
    providers = {source.source_id: source for source in catalog.sources}
    identities = {}
    for name in (*INTERACTION_SOURCES, "comppi_localizations", "corum"):
        provider = providers[name]
        if len(provider.files) != 1:
            raise ValueError(f"{name} requires exactly one original provider file")
        source = provider.files[0]
        identities[name] = SourceIdentity(
            input_name=name,
            source_id=name,
            bytes=source.bytes,
            sha256=source.sha256,
        )
    study = declare_interaction_family_experiment(
        InteractionSourceArtifacts(
            gene_catalog=inputs["catalog"],
            request_manifest=inputs["request_manifest"],
            interaction_sources={
                name: inputs[name]
                for name in (*INTERACTION_SOURCES, "comppi_localizations")
            },
            corum_source=inputs["corum"],
        ),
        InteractionBuildConfigs(
            union=PpiUnionConfig(
                sources=tuple(
                    identities[name]
                    for name in (*INTERACTION_SOURCES, "comppi_localizations")
                )
            ),
            spectral=CompressionConfig(),
            corum=CorumConfig(source=identities["corum"]),
        ),
    )
    source, environment = build_environment(root)
    with git_source_environment(source):
        result = execution.run(
            plan(experiment=study, source=source, env=environment), repository_root=root
        )
    if result.status != "succeeded":
        failure = result.latest_attempt.failure
        detail = failure.message if failure is not None else result.status
        raise RuntimeError(
            f"Interaction reconstruction failed: {detail}; {result.path}"
        )
    outputs = {}
    for name, stage in (
        ("ppi_union", "build_ppi_union"),
        ("edges", "build_ppi_union"),
        ("ppi_spectral", "compress_ppi_spectral"),
        ("corum", "compress_corum"),
    ):
        outputs[name] = run_artifact(
            result.reference,
            StageArtifactRef(stage_id=stage, artifact_name=name),
            path=f"inputs/interactions/{name}.npz",
            data_role="training",
        ).model_dump(mode="json")
    destination = result.path.parent / "source_inputs.json"
    destination.write_text(json.dumps(outputs, indent=2) + "\n")
    return destination


def main() -> None:
    """Accept native source references and print the completed coordinate references."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--source-inputs", type=Path, required=True)
    args = parser.parse_args()
    print(execute(args.root, args.source_inputs))


if __name__ == "__main__":
    main()
