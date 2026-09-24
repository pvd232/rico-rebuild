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
from typing import Any, cast

import yaml
from viper.authoring import input as viper_input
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

_FAMILY64_REUSED_INPUTS = (
    "gene_catalog",
    "gene_family",
    "protein_domains",
    "subcellular",
    "corum",
    "pathway_hallmark",
    "ppi_spectral",
    "split_identity",
    "coefficient_targets",
)
_GRAPH_REUSED_INPUTS = ("joung_tfatlas", "curated_grn_edges")
_GRAPH_REUSED_OUTPUTS = {
    "grn_ppr_src": "ppr_src",
    "grn_ppr_snk": "ppr_snk",
    "grn_ripple": "ripple",
}
_DEFAULT_SOURCE_NAMES = Family64GNNConfig().source_names


def _load_yaml_mapping(path: Path) -> dict[str, Any]:
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected YAML mapping at {path}")
    return value


def _source_run_dir(root: Path, source_multiplex_run: str | Path) -> Path:
    value = str(source_multiplex_run)
    if value.startswith("viper://"):
        raise ValueError("--source-multiplex-run must point at a local resolved.yaml")
    path = Path(source_multiplex_run)
    resolved = path if path.is_absolute() else root / path
    run_dir = resolved if resolved.is_dir() else resolved.parent
    if not (run_dir / "resolved.yaml").is_file():
        raise FileNotFoundError(
            f"source multiplex run is missing resolved.yaml: {run_dir}"
        )
    return run_dir


def _external_local_input_path(root: Path, spec: dict[str, Any], name: str) -> Path:
    inputs = spec.get("inputs")
    if not isinstance(inputs, dict):
        raise ValueError("stage spec is missing inputs")
    raw_input = inputs.get(name)
    if not isinstance(raw_input, dict):
        raise ValueError(f"stage spec is missing input {name!r}")
    if raw_input.get("kind") != "external":
        raise ValueError(f"input {name!r} is not an external local input")
    source = raw_input.get("source")
    if not isinstance(source, dict) or source.get("kind") != "local":
        raise ValueError(f"input {name!r} is not backed by a local path")
    raw_path = source.get("path")
    if not isinstance(raw_path, str):
        raise ValueError(f"input {name!r} has no local path")
    path = Path(raw_path)
    target = path if path.is_absolute() else root / path
    if not target.exists():
        raise FileNotFoundError(f"input {name!r} path does not exist: {target}")
    return path


def _stage_output_path(root: Path, spec: dict[str, Any], name: str) -> Path:
    outputs = spec.get("outputs")
    if not isinstance(outputs, dict):
        raise ValueError("stage spec is missing outputs")
    raw_output = outputs.get(name)
    if not isinstance(raw_output, dict):
        raise ValueError(f"stage spec is missing output {name!r}")
    raw_path = raw_output.get("path")
    if not isinstance(raw_path, str):
        raise ValueError(f"output {name!r} has no path")
    path = Path(raw_path)
    target = path if path.is_absolute() else root / path
    if not target.exists():
        raise FileNotFoundError(f"output {name!r} path does not exist: {target}")
    return path


def _graph_family64_sources_from_multiplex_run(
    root: Path,
    source_multiplex_run: str | Path,
    *,
    grn_source: GrnSource,
) -> GraphFamily64SourceArtifacts:
    run_dir = _source_run_dir(root, source_multiplex_run)
    family_spec = _load_yaml_mapping(
        run_dir / "stages" / "build_multiplex_family64" / "spec.yaml"
    )
    graph_spec = _load_yaml_mapping(
        run_dir / "stages" / "build_multiplex_graph_diffusion" / "spec.yaml"
    )
    paths = {
        name: _external_local_input_path(root, family_spec, name)
        for name in _FAMILY64_REUSED_INPUTS
    }
    paths.update(
        {
            name: _external_local_input_path(root, graph_spec, name)
            for name in _GRAPH_REUSED_INPUTS
            if name != "curated_grn_edges" or grn_source in {"curated", "union"}
        }
    )
    paths.update(
        {
            input_name: _stage_output_path(root, graph_spec, output_name)
            for input_name, output_name in _GRAPH_REUSED_OUTPUTS.items()
        }
    )
    curated_grn_edges = None
    if grn_source in {"curated", "union"}:
        curated_path = paths.get("curated_grn_edges")
        if curated_path is None:
            raise ValueError(
                "source multiplex run must include curated_grn_edges for curated GRN modes"
            )
        curated_grn_edges = viper_input(
            "curated_grn_edges",
            path=str(curated_path),
            data_role="training",
        )
    return GraphFamily64SourceArtifacts(
        gene_catalog=viper_input(
            "gene_catalog", path=str(paths["gene_catalog"]), data_role="training"
        ),
        gene_family=viper_input(
            "gene_family", path=str(paths["gene_family"]), data_role="training"
        ),
        protein_domains=viper_input(
            "protein_domains",
            path=str(paths["protein_domains"]),
            data_role="training",
        ),
        subcellular=viper_input(
            "subcellular", path=str(paths["subcellular"]), data_role="training"
        ),
        corum=viper_input("corum", path=str(paths["corum"]), data_role="training"),
        pathway_hallmark=viper_input(
            "pathway_hallmark",
            path=str(paths["pathway_hallmark"]),
            data_role="training",
        ),
        ppi_spectral=viper_input(
            "ppi_spectral", path=str(paths["ppi_spectral"]), data_role="training"
        ),
        joung_tfatlas=viper_input(
            "joung_tfatlas", path=str(paths["joung_tfatlas"]), data_role="training"
        ),
        split_identity=viper_input(
            "split_identity", path=str(paths["split_identity"]), data_role="training"
        ),
        coefficient_targets=viper_input(
            "coefficient_targets",
            path=str(paths["coefficient_targets"]),
            data_role="training",
        ),
        grn_ppr_src=viper_input(
            "grn_ppr_src", path=str(paths["grn_ppr_src"]), data_role="training"
        ),
        grn_ppr_snk=viper_input(
            "grn_ppr_snk", path=str(paths["grn_ppr_snk"]), data_role="training"
        ),
        grn_ripple=viper_input(
            "grn_ripple", path=str(paths["grn_ripple"]), data_role="training"
        ),
        curated_grn_edges=curated_grn_edges,
    )


def _parse_source_names(value: str) -> tuple[str, ...]:
    source_names = tuple(name.strip() for name in value.split(",") if name.strip())
    if not source_names:
        raise ValueError("--source-names must contain at least one source name")
    return source_names


def _parse_hidden_dims(value: str) -> tuple[int, ...]:
    hidden_dims = tuple(
        int(width.strip()) for width in value.split(",") if width.strip()
    )
    if not hidden_dims:
        raise ValueError("--hidden-dims must contain at least one hidden width")
    if any(width <= 0 for width in hidden_dims):
        raise ValueError("--hidden-dims widths must be positive")
    return hidden_dims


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
    source_multiplex_run: str | Path | None = None,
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
    source_names: tuple[str, ...] = _DEFAULT_SOURCE_NAMES,
    input_projection_dim: int = 256,
    hidden_dims: tuple[int, ...] = (256,),
    dropout: float = 0.05,
    learning_rate: float = 1.0e-3,
    weight_decay: float = 1.0e-4,
    cosine_loss_weight: float = 0.25,
    multiplex_beta: float = 0.5,
    graph_top_k: int = 64,
    seed: int = 123461,
) -> dict[str, ResolvedRunRef]:
    """Build the stored graph-convolutional family64 run."""
    if (
        source_multiplex_run is None
        and grn_source in {"curated", "union"}
        and curated_grn_run is None
    ):
        raise ValueError("curated_grn_run is required for curated GRN modes")
    source, environment = _environment(root, device)
    if source_multiplex_run is not None:
        graph_family64 = _execute(
            root,
            declare_graph_family64_experiment(
                _graph_family64_sources_from_multiplex_run(
                    root,
                    source_multiplex_run,
                    grn_source=grn_source,
                ),
                config=Family64GNNConfig(
                    source_names=source_names,
                    input_projection_dim=input_projection_dim,
                    hidden_dims=hidden_dims,
                    dropout=dropout,
                    learning_rate=learning_rate,
                    weight_decay=weight_decay,
                    cosine_loss_weight=cosine_loss_weight,
                    multiplex_beta=multiplex_beta,
                    graph_top_k=graph_top_k,
                    grn_source=grn_source,
                    seed=seed,
                    device=cast(GraphDevice, device),
                    max_epochs=max_epochs,
                    patience=patience,
                ),
                experiment_id=experiment_id,
            ),
            source,
            environment,
        )
        return {"graph_family64": graph_family64.reference}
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
                source_names=source_names,
                input_projection_dim=input_projection_dim,
                hidden_dims=hidden_dims,
                dropout=dropout,
                learning_rate=learning_rate,
                weight_decay=weight_decay,
                cosine_loss_weight=cosine_loss_weight,
                multiplex_beta=multiplex_beta,
                graph_top_k=graph_top_k,
                grn_source=grn_source,
                seed=seed,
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
    parser.add_argument("--source-multiplex-run")
    parser.add_argument("--response-run")
    parser.add_argument("--response-stage", default="build_response_target_base")
    parser.add_argument("--response-artifact", default="response_target_base")
    parser.add_argument("--coefficient-run")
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
    parser.add_argument("--input-projection-dim", type=int, default=256)
    parser.add_argument("--hidden-dims", default="256")
    parser.add_argument("--dropout", type=float, default=0.05)
    parser.add_argument("--learning-rate", type=float, default=1.0e-3)
    parser.add_argument("--weight-decay", type=float, default=1.0e-4)
    parser.add_argument("--cosine-loss-weight", type=float, default=0.25)
    parser.add_argument("--multiplex-beta", type=float, default=0.5)
    parser.add_argument("--graph-top-k", type=int, default=64)
    parser.add_argument("--seed", type=int, default=123461)
    parser.add_argument("--experiment-id", default="k562_graph_family64_joung")
    parser.add_argument(
        "--source-names",
        default=",".join(_DEFAULT_SOURCE_NAMES),
        help="Comma-separated prior block names used as graph readout node features.",
    )
    return parser


def main() -> None:
    """Run the command-line graph-family64 producer."""
    arguments = _parser().parse_args()
    if arguments.source_multiplex_run is None and arguments.response_run is None:
        raise SystemExit("--response-run is required without --source-multiplex-run")
    if arguments.source_multiplex_run is None and arguments.coefficient_run is None:
        raise SystemExit("--coefficient-run is required without --source-multiplex-run")
    results = execute_stored_graph_family64(
        arguments.root.resolve(),
        response_run=arguments.response_run or "",
        response_stage=arguments.response_stage,
        response_artifact=arguments.response_artifact,
        coefficient_run=arguments.coefficient_run or "",
        coefficient_stage=arguments.coefficient_stage,
        coefficient_artifact=arguments.coefficient_artifact,
        device=arguments.device,
        source_multiplex_run=arguments.source_multiplex_run,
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
        source_names=_parse_source_names(arguments.source_names),
        input_projection_dim=arguments.input_projection_dim,
        hidden_dims=_parse_hidden_dims(arguments.hidden_dims),
        dropout=arguments.dropout,
        learning_rate=arguments.learning_rate,
        weight_decay=arguments.weight_decay,
        cosine_loss_weight=arguments.cosine_loss_weight,
        multiplex_beta=arguments.multiplex_beta,
        graph_top_k=arguments.graph_top_k,
        seed=arguments.seed,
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
