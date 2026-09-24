"""Execute graph-convolutional family64 from stored prior artifacts.

This command builds one VIPER run whose `build_multiplex_family64` stage emits
`family64/family64.npz`. That artifact can be passed directly to
`rico.commands.run_cluster64_hopfield --multiplex-run` for a frozen downstream
Hopfield ablation.

Example:
    python -m rico.commands.family64_gnn \\
      --root /path/to/rico \\
      --response-run experiments/k562_response_target_base_from_bundle/runs/canonical/RUN/resolved.yaml \\
      --coefficient-run experiments/k562_response_coefficient_targets/runs/canonical/RUN/resolved.yaml \\
      --device mps \\
      --grn-source joung
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import cast

from viper.references import ResolvedRunRef

from rico.commands.family64 import (
    RunInput,
    _artifact,
    _environment,
    _execute,
    execute_family64_foundation,
    slim_atlas_artifact,
)
from rico.plans.priors.family64_gnn import (
    GraphFamily64SourceArtifacts,
    declare_graph_family64_experiment,
)
from rico.priors.family64_gnn import Family64GNNConfig, GraphDevice, GrnSource


def execute_stored_graph_family64(
    root: Path,
    *,
    response_run: RunInput,
    response_stage: str,
    response_artifact: str,
    coefficient_run: RunInput,
    coefficient_stage: str,
    coefficient_artifact: str,
    device: str = "cpu",
    gene_catalog_run: RunInput | None = None,
    protein_domains_run: RunInput | None = None,
    interaction_family_run: RunInput | None = None,
    grn_source: GrnSource = "joung",
    curated_grn_run: RunInput | None = None,
    curated_grn_stage: str = "build_fusion_donor_faithful_mixed_grn",
    curated_grn_artifact: str = "unsigned_edges",
    max_epochs: int = 80,
    patience: int = 12,
    experiment_id: str = "k562_graph_family64_joung",
) -> dict[str, ResolvedRunRef]:
    """Build the stored graph-convolutional family64 run."""
    if grn_source in {"curated", "union"} and curated_grn_run is None:
        raise ValueError("curated_grn_run is required for curated GRN modes")
    source, environment = _environment(root, device)
    foundation = execute_family64_foundation(
        root,
        slim_atlas_artifact(root),
        response_run=response_run,
        response_stage=response_stage,
        response_artifact=response_artifact,
        coefficient_run=coefficient_run,
        coefficient_stage=coefficient_stage,
        coefficient_artifact=coefficient_artifact,
        device=device,
        gene_catalog_run=gene_catalog_run,
        protein_domains_run=protein_domains_run,
        interaction_family_run=interaction_family_run,
    )
    family = foundation["family64"]
    interaction = foundation["interaction_family"]
    protein = foundation["protein_domains"]
    curated_grn_edges = (
        None
        if curated_grn_run is None
        else _artifact(
            root,
            curated_grn_run,
            curated_grn_stage,
            curated_grn_artifact,
            "inputs/priors/curated_grn_edges.json",
        )
    )
    graph_family64 = _execute(
        root,
        declare_graph_family64_experiment(
            GraphFamily64SourceArtifacts(
                gene_catalog=_artifact(
                    root,
                    foundation["gene_catalog"],
                    "build_k562_gene_catalog",
                    "gene_catalog",
                    "inputs/identifiers/gene_catalog.json",
                ),
                gene_family=_artifact(
                    root,
                    family,
                    "build_gene_family",
                    "prior",
                    "inputs/priors/gene_family.npz",
                ),
                protein_domains=_artifact(
                    root,
                    protein,
                    "build_protein_domains",
                    "protein_domains",
                    "inputs/priors/protein_domains.npz",
                ),
                subcellular=_artifact(
                    root,
                    family,
                    "build_subcellular",
                    "prior",
                    "inputs/priors/subcellular.npz",
                ),
                corum=_artifact(
                    root,
                    interaction,
                    "compress_corum",
                    "corum",
                    "inputs/priors/corum.npz",
                ),
                pathway_hallmark=_artifact(
                    root,
                    family,
                    "build_pathway_hallmark",
                    "prior",
                    "inputs/priors/pathway_hallmark.npz",
                ),
                ppi_spectral=_artifact(
                    root,
                    interaction,
                    "compress_ppi_spectral",
                    "ppi_spectral",
                    "inputs/priors/ppi_spectral.npz",
                ),
                joung_tfatlas=_artifact(
                    root,
                    family,
                    "build_joung_tfatlas",
                    "prior",
                    "inputs/priors/joung_tfatlas.npz",
                ),
                split_identity=_artifact(
                    root,
                    response_run,
                    response_stage,
                    response_artifact,
                    "inputs/responses/response_target_base_for_split_identity.npz",
                ),
                coefficient_targets=_artifact(
                    root,
                    coefficient_run,
                    coefficient_stage,
                    coefficient_artifact,
                    "inputs/responses/coefficient_targets.npz",
                ),
                curated_grn_edges=curated_grn_edges,
            ),
            config=Family64GNNConfig(
                grn_source=grn_source,
                device=cast(GraphDevice, device),
                max_epochs=max_epochs,
                patience=patience,
            ),
            experiment_id=experiment_id,
        ),
        source,
        environment,
    )
    return {**foundation, "graph_family64": graph_family64.reference}


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--response-run", required=True)
    parser.add_argument("--response-stage", default="build_response_target_base")
    parser.add_argument("--response-artifact", default="response_target_base")
    parser.add_argument("--coefficient-run", required=True)
    parser.add_argument("--coefficient-stage", default="extract_coefficient_targets")
    parser.add_argument("--coefficient-artifact", default="coefficient_targets")
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cpu")
    parser.add_argument("--gene-catalog-run")
    parser.add_argument("--protein-domains-run")
    parser.add_argument("--interaction-family-run")
    parser.add_argument(
        "--grn-source", choices=("joung", "curated", "union"), default="joung"
    )
    parser.add_argument("--curated-grn-run")
    parser.add_argument(
        "--curated-grn-stage", default="build_fusion_donor_faithful_mixed_grn"
    )
    parser.add_argument("--curated-grn-artifact", default="unsigned_edges")
    parser.add_argument("--max-epochs", type=int, default=80)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--experiment-id", default="k562_graph_family64_joung")
    return parser


def main() -> None:
    """Run the command-line graph-family64 producer."""
    arguments = _parser().parse_args()
    results = execute_stored_graph_family64(
        arguments.root.resolve(),
        response_run=arguments.response_run,
        response_stage=arguments.response_stage,
        response_artifact=arguments.response_artifact,
        coefficient_run=arguments.coefficient_run,
        coefficient_stage=arguments.coefficient_stage,
        coefficient_artifact=arguments.coefficient_artifact,
        device=arguments.device,
        gene_catalog_run=arguments.gene_catalog_run,
        protein_domains_run=arguments.protein_domains_run,
        interaction_family_run=arguments.interaction_family_run,
        grn_source=cast(GrnSource, arguments.grn_source),
        curated_grn_run=arguments.curated_grn_run,
        curated_grn_stage=arguments.curated_grn_stage,
        curated_grn_artifact=arguments.curated_grn_artifact,
        max_epochs=arguments.max_epochs,
        patience=arguments.patience,
        experiment_id=arguments.experiment_id,
    )
    print(
        json.dumps(
            {
                name: reference.model_dump(mode="json")
                for name, reference in results.items()
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
