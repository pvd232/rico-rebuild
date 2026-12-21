"""Rebuild PPI and CORUM coordinates from verified original provider downloads."""

from __future__ import annotations

import argparse
from pathlib import Path

from viper import execution
from viper.artifact_values import ArtifactPointer, StageArtifactRef
from viper.authoring import plan

from rico.plans.model_inputs import resolve_inputs, write_references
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
from rico.repository import git_source_environment, read_git_source


def execute(root: Path, source_inputs: Path) -> Path:
    """Persist the union, spectral coordinates and CORUM compression separately."""
    root = root.resolve()
    inputs = resolve_inputs(
        root / source_inputs,
        root=root,
        expected={
            "catalog",
            "request_manifest",
            *INTERACTION_SOURCES,
            "comppi_localizations",
            "corum",
        },
    )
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
    source = read_git_source(root)
    with git_source_environment(source):
        result = execution.run(
            plan(experiment=study, source=source, compute="cpu"), root=root
        )
    if result.status != "succeeded":
        raise RuntimeError(f"Interactions reconstruction failed at {result.path}")
    outputs = {}
    for name, stage in (
        ("ppi_union", "build_ppi_union"),
        ("edges", "build_ppi_union"),
        ("ppi_spectral", "compress_ppi_spectral"),
        ("corum", "compress_corum"),
    ):
        outputs[name] = ArtifactPointer(
            run=result.reference,
            artifact=StageArtifactRef(stage_id=stage, artifact_name=name),
        )
    destination = result.path.parent / "source_inputs.json"
    write_references(destination, outputs)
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
