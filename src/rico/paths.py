"""Declare and resolve canonical workspace input paths and VIPER inputs."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from viper.authoring import StageInputDraft
from viper.authoring import input as viper_input

DataRole = Literal["training", "benchmark"]


class CanonicalWorkspacePaths:
    """Single source of truth for canonical input paths within the RICO workspace."""

    # Raw / Foundation inputs
    ATLAS_SLIM_LOG1P = Path("inputs/atlas/K562_essential_slim_log1p.h5ad")
    CONTROL_GENE_PANEL = Path("inputs/panels/control_program_gene_panel.json")
    RESPONSE_GENE_PANEL = Path("inputs/panels/response_program_gene_panel.json")
    PERTURBATION_SPLITS = Path("inputs/splits/perturbation_splits.json")
    CONTROL_PROGRAM_BANK_NPZ = Path("inputs/programs/control_program_bank.npz")
    CONTROL_PROGRAM_BANK_JSON = Path("inputs/programs/control_program_bank.json")

    # Control State Holdout (Predictive 64D Cluster Posterior & 19D holdout)
    CONTROL_STATE = Path("inputs/control_state/control_state.npz")
    CONTROL_STATE_JSON = Path("inputs/control_state/control_state.json")
    CONTROL_PREDICTION = Path("inputs/control_state/ctrl19_holdout.npz")

    # Regenerated Core & Response Targets
    GENE_CATALOG = Path("inputs/regenerated/gene_catalog.json")
    CORE83 = Path("inputs/regenerated/core83.npz")
    RESPONSE40 = Path("inputs/regenerated/response40.npz")
    SPLIT_IDENTITY = Path("inputs/regenerated/split_identity.npz")
    COEFFICIENT_TARGETS = Path("inputs/regenerated/coefficient_targets.npz")
    RESPONSE_TARGET_BASE = Path(
        "inputs/response_target_dependencies/response_target_base.npz"
    )
    RESPONSE_TARGET_BASE_JSON = Path(
        "inputs/response_target_dependencies/response_target_base.json"
    )
    RESPONSE_TARGET_BUNDLE = Path("inputs/regenerated/response_target_bundle.npz")
    RESPONSE_TARGET_BUNDLE_JSON = Path("inputs/regenerated/response_target_bundle.json")
    RESPONSE_BLOCK_DEFINITIONS = Path(
        "inputs/regenerated/response_block_definitions.npz"
    )
    GLOBAL_CONTROL_SCORING_TRUTH = Path(
        "inputs/regenerated/global_control_scoring_truth.npz"
    )

    # Prior Graph Networks
    PRIOR_GENE_FAMILY = Path("inputs/regenerated/priors/gene_family.npz")
    PRIOR_PROTEIN_DOMAINS = Path("inputs/regenerated/priors/protein_domains.npz")
    PRIOR_SUBCELLULAR = Path("inputs/regenerated/priors/subcellular.npz")
    PRIOR_CORUM = Path("inputs/regenerated/priors/corum.npz")
    PRIOR_PATHWAY_HALLMARK = Path("inputs/regenerated/priors/pathway_hallmark.npz")
    PRIOR_PPI_SPECTRAL = Path("inputs/regenerated/priors/ppi_spectral.npz")
    PRIOR_JOUNG_TFATLAS = Path("inputs/regenerated/priors/joung_tfatlas.npz")


def canonical_viper_input(
    name: str,
    relative_path: Path | str,
    data_role: DataRole = "training",
) -> StageInputDraft:
    """Create a VIPER input draft bound to a canonical workspace path."""
    return viper_input(name, path=str(relative_path), data_role=data_role)


def require_canonical_input(
    root: Path,
    name: str,
    relative_path: Path | str,
    data_role: DataRole = "training",
) -> StageInputDraft:
    """Validate that the canonical file exists in root, then return the VIPER input draft."""
    target = root / relative_path
    if not target.exists():
        raise FileNotFoundError(
            f"Required canonical workspace input '{name}' is missing at {target}. "
            "Ensure upstream pipeline stages or canonical assets have been populated."
        )
    return viper_input(name, path=str(relative_path), data_role=data_role)
