"""Build non-interaction biological priors and their deterministic 64D fusion."""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from pydantic import BaseModel, ConfigDict, Field
from viper.config import BuildConfig as ViperBuildConfig

from rico.data.fast_h5ad import FastH5ADLoader
from rico.domain.identifiers import UniProtFeatureRequestManifest
from rico.hashing import array_bytes_sha256, sha256_bytes
from rico.identifiers import GeneCatalog
from rico.priors.uniprot import UniProtFeatureRow
from rico.types import RefitScope, refit_splits


class PriorBuildConfig(ViperBuildConfig):
    """Share VIPER's build-stage settings across biological-prior configs."""


class GeneFamilyConfig(PriorBuildConfig):
    """Configure the retained HGNC and UniProt feature-selection policy."""

    maximum_document_fraction: float = Field(
        default=0.30,
        gt=0.0,
        le=1.0,
        description="Largest catalog fraction allowed to share a retained GO or keyword feature.",
    )
    maximum_go_dimensions: int = Field(
        default=8192,
        gt=0,
        description="Maximum number of GO and keyword features retained by inverse frequency.",
    )
    disambiguation_buckets: int = Field(
        default=2048,
        gt=0,
        description="Stable hash buckets that distinguish otherwise identical covered rows.",
    )
    maximum_active_per_gene: int = Field(
        default=128,
        gt=0,
        description="Maximum non-superclass features active for one catalog gene.",
    )


class SubcellularConfig(PriorBuildConfig):
    """Configure the Jensen COMPARTMENTS evidence threshold."""

    evidence_threshold: float = Field(
        default=2.5,
        description="Minimum integrated Jensen score accepted as localization evidence.",
    )


class JoungAtlasConfig(PriorBuildConfig):
    """Configure signed TF-response extraction from the published Joung atlas."""

    perturbation_field: str = Field(
        default="TF",
        min_length=1,
        description="Observation field containing the expressed TF or control label.",
    )
    gene_symbol_field: str | None = Field(
        default=None,
        description="Optional variable field containing symbols when the H5AD index is not symbolic.",
    )
    control_labels: tuple[str, ...] = Field(
        default=("GFP", "MCHERRY"),
        min_length=1,
        description="Normalized atlas labels whose cells define the control mean.",
    )
    minimum_cells: int = Field(
        default=20,
        gt=0,
        description="Minimum cells required to retain one TF response row.",
    )
    response_threshold: float = Field(
        default=0.25,
        ge=0.0,
        description="Minimum absolute mean expression change assigned a signed edge.",
    )
    row_chunk_size: int = Field(
        default=8192,
        gt=0,
        description="Observation rows read from the H5AD in one bounded block.",
    )


class PathwayHallmarkConfig(PriorBuildConfig):
    """Configure the exact Hallmark collection expected from the pinned GMT."""

    expected_pathway_count: int = Field(
        default=50,
        gt=0,
        description="Number of Hallmark gene sets required in the pinned collection.",
    )


class Family64Config(PriorBuildConfig):
    """Configure the retained grouped-ridge family64 transform."""

    refit_scope: RefitScope = Field(
        default="fit_and_tune",
        description="Response-bearing splits allowed to fit direct response SVD target geometry.",
    )
    target_mode: Literal[
        "coefficient_then_svd", "direct_svd64", "direct_whiten_svd64"
    ] = Field(
        default="coefficient_then_svd",
        description=(
            "Response target fitted by grouped ridge: full coefficients followed by "
            "prediction SVD, direct fit to raw coefficient SVD coordinates, or "
            "direct fit to whitened coefficient SVD coordinates."
        ),
    )
    dimensions: int = Field(
        default=64,
        gt=0,
        description="Number of deterministic singular-vector coordinates retained.",
    )
    source_names: tuple[str, ...] = Field(
        default=(
            "gene_family",
            "protein_domains",
            "subcellular",
            "corum",
            "pathway_hallmark",
            "ppi_spectral",
        ),
        min_length=1,
        description="Ordered accepted prior blocks concatenated before reduction.",
    )
    penalties: dict[str, float] = Field(
        default_factory=lambda: {
            "gene_family": 1.0,
            "protein_domains": 1.0,
            "subcellular": 1.0,
            "corum": 1.0,
            "pathway_hallmark": 1.0,
            "ppi_spectral": 0.25,
        },
        description="Per-source diagonal ridge penalty multipliers.",
    )
    ridge_scale: float = Field(
        default=10_000.0,
        gt=0.0,
        description="Global multiplier applied to each source ridge penalty.",
    )
    compute_device: Literal["cpu", "cuda"] = Field(
        default="cpu",
        description=(
            "Linear-algebra device for grouped ridge. CUDA uses the dual FIT-row "
            "solve so wide biological-prior matrices remain GPU resident."
        ),
    )


class PriorBuildMetadata(BaseModel):
    """Describe one source-derived matrix and its canonical row coverage."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal[1] = Field(
        default=1,
        description="Serialization version of the source-derived prior metadata.",
    )
    prior_id: str = Field(
        min_length=1, description="Stable identity of the built prior."
    )
    hgnc_ids: tuple[str, ...] = Field(
        min_length=1,
        description="Canonical matrix row axis in GeneCatalog order.",
    )
    columns: tuple[str, ...] = Field(
        min_length=1,
        description="Feature identities in matrix-column order.",
    )
    covered_gene_count: int = Field(
        ge=0,
        description="Rows with at least one observed feature.",
    )
    unresolved_labels: tuple[str, ...] = Field(
        description="Source labels that could not be joined to one catalog gene.",
    )
    transformation: dict[str, object] = Field(
        description="Parameters that fully determine the source-to-matrix transform.",
    )
    matrix_sha256: str = Field(
        pattern=r"^[0-9a-f]{64}$",
        description="SHA-256 of the row-major float32 matrix bytes.",
    )
    mask_sha256: str = Field(
        pattern=r"^[0-9a-f]{64}$",
        description="SHA-256 of the row coverage mask bytes.",
    )


class BaselineComparison(BaseModel):
    """Classify a build against historical and repeated-modern matrices."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    classification: Literal[
        "exact_historical",
        "repeated_modern_baseline",
        "historical_mismatch_requires_repeat",
        "repeat_mismatch",
        "uncompared",
    ] = Field(description="Acceptance state reached by the ordered comparison ladder.")
    historical_exact: bool | None = Field(
        description="Whether values equal the retained historical matrix when supplied.",
    )
    repeated_modern_exact: bool | None = Field(
        description="Whether values equal the independent modern repeat when supplied.",
    )


class Family64Metadata(BaseModel):
    """Describe the fitted grouped-ridge and fit-only 64D response projection."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal[1] = Field(
        default=1,
        description="Serialization version of the family64 build metadata.",
    )
    source_names: tuple[str, ...] = Field(
        min_length=1,
        description="Prior blocks concatenated in the declared training order.",
    )
    source_widths: dict[str, int] = Field(
        description="Number of input columns contributed by each prior block.",
    )
    penalties: dict[str, float] = Field(
        description="Per-source ridge multipliers used for the fitted mapping.",
    )
    ridge_scale: float = Field(
        gt=0.0,
        description="Global scale applied to the source-specific ridge penalties.",
    )
    target_mode: Literal[
        "coefficient_then_svd", "direct_svd64", "direct_whiten_svd64"
    ] = Field(
        default="coefficient_then_svd",
        description="Grouped-ridge target construction used for family64 rows.",
    )
    refit_scope: RefitScope = "fit_and_tune"
    split_hgnc_ids: dict[str, tuple[str, ...]] = Field(
        description="Canonical HGNC identities retained for fit, tune, and hold_proxy.",
    )
    coefficient_width: int = Field(
        gt=0,
        description="Response-coefficient dimensions predicted by grouped ridge.",
    )
    dimensions: int = Field(
        gt=0,
        description="Final response-informed family coordinate width.",
    )
    tune_coefficient_row_correlation: float = Field(
        ge=-1.0,
        le=1.0,
        description="Mean rowwise correlation of predicted and observed tune coefficients.",
    )
    fit_target_only: Literal[True] = Field(
        default=True,
        description="Confirms that only fit response coefficients trained grouped ridge.",
    )
    matrix_sha256_by_split: dict[str, str] = Field(
        description="Row-major float32 digest for each emitted split matrix.",
    )


@dataclass(frozen=True)
class Family64Build:
    """Hold split family64 rows and the canonical identities that own them."""

    features: dict[str, np.ndarray]
    hgnc_ids: dict[str, tuple[str, ...]]
    labels: dict[str, tuple[str, ...]]
    metadata: Family64Metadata


@dataclass(frozen=True)
class PriorBuild:
    """Hold one canonical-row prior matrix and its retained metadata."""

    matrix: np.ndarray
    mask: np.ndarray
    hgnc_ids: tuple[str, ...]
    metadata: PriorBuildMetadata


@dataclass(frozen=True)
class _JoungSummary:
    """Carry streamed per-label expression sums on resolved catalog columns."""

    group_by_label: dict[str, int]
    selected_ids: tuple[str, ...]
    sums: np.ndarray
    counts: np.ndarray
    control_sum: np.ndarray
    control_count: int
    unresolved_variables: frozenset[str]


SUPERCLASSES = (
    "Kinase",
    "TF",
    "Phosphatase",
    "Receptor",
    "Chromatin_Regulator",
    "Splicing_Factor",
    "Ribosomal",
    "Mitochondrial",
    "Other",
)
LOCALIZATIONS = (
    "Nucleus",
    "Cytosol",
    "Cytoplasm",
    "Mitochondrion",
    "Membrane",
    "Secretory",
    "Extracellular",
    "Ribosome",
    "Endosome_Lysosome",
    "Peroxisome",
    "Unknown",
)


def build_gene_family(
    catalog: GeneCatalog,
    hgnc_complete_set: bytes,
    requests: UniProtFeatureRequestManifest,
    rows: tuple[UniProtFeatureRow, ...],
    config: GeneFamilyConfig,
) -> PriorBuild:
    """Reproduce HGNC-group, GO, keyword, superclass, and hash features."""
    docs = _hgnc_docs_by_id(hgnc_complete_set)
    row_by_accession = {row.accession: row for row in rows}
    accessions_by_gene = {
        assignment.hgnc_id: assignment.accessions
        for assignment in requests.gene_accessions
    }
    memberships: list[set[str]] = []
    superclasses: list[str] = []
    mask = np.zeros(len(catalog.genes), dtype=bool)
    for index, gene in enumerate(catalog.genes):
        doc = docs.get(gene.hgnc_id, {})
        groups = _string_values(doc.get("gene_group"))
        annotation_terms: set[str] = set()
        annotations: dict[str, set[str]] = {
            "GOF": set(),
            "GOP": set(),
            "GOC": set(),
            "KW": set(),
        }
        for accession in accessions_by_gene.get(gene.hgnc_id, ()):
            row = row_by_accession.get(accession)
            if row is None:
                continue
            annotation_terms.update(row.molecular_functions)
            annotation_terms.update(row.biological_processes)
            annotation_terms.update(row.cellular_components)
            annotation_terms.update(row.keywords)
            annotations["GOF"].update(_go_ids(row.molecular_functions))
            annotations["GOP"].update(_go_ids(row.biological_processes))
            annotations["GOC"].update(_go_ids(row.cellular_components))
            annotations["KW"].update(row.keywords)
        mask[index] = bool(doc)
        superclasses.append(_superclass(groups, annotation_terms))
        features = {f"HGNC_GROUP:{value}" for value in groups}
        for prefix, values in annotations.items():
            features.update(f"{prefix}:{value}" for value in values)
        if mask[index]:
            bucket = int(sha256_bytes(gene.symbol.encode())[:16], 16)
            features.add(f"DISAMBIG:{bucket % config.disambiguation_buckets}")
        memberships.append(features)

    frequency = Counter(
        feature
        for index, features in enumerate(memberships)
        if mask[index]
        for feature in features
    )
    groups = sorted(
        feature for feature in frequency if feature.startswith("HGNC_GROUP:")
    )
    maximum_count = math.floor(config.maximum_document_fraction * len(catalog.genes))
    annotation_candidates = [
        feature
        for feature, count in frequency.items()
        if not feature.startswith(("HGNC_GROUP:", "DISAMBIG:"))
        and 1 <= count <= maximum_count
    ]
    annotation_candidates.sort(key=lambda feature: (frequency[feature], feature))
    retained_annotations = annotation_candidates[: config.maximum_go_dimensions]
    disambiguation = [
        f"DISAMBIG:{index}" for index in range(config.disambiguation_buckets)
    ]
    feature_vocabulary = tuple(groups + disambiguation + retained_annotations)
    columns = tuple(f"superclass:{value}" for value in SUPERCLASSES) + tuple(
        f"feature:{value}" for value in feature_vocabulary
    )
    matrix = np.zeros((len(catalog.genes), len(columns)), dtype=np.float32)
    superclass_index = {value: index for index, value in enumerate(SUPERCLASSES)}
    feature_index = {
        value: len(SUPERCLASSES) + index
        for index, value in enumerate(feature_vocabulary)
    }
    for row_index, (superclass, features) in enumerate(
        zip(superclasses, memberships, strict=True)
    ):
        if not mask[row_index]:
            continue
        matrix[row_index, superclass_index[superclass]] = 1.0
        retained_disambiguation = sorted(
            feature
            for feature in features
            if feature.startswith("DISAMBIG:") and feature in feature_index
        )
        retained_other = sorted(
            (
                feature
                for feature in features
                if not feature.startswith("DISAMBIG:") and feature in feature_index
            ),
            key=lambda feature: (frequency.get(feature, 0), feature),
        )[: config.maximum_active_per_gene - len(retained_disambiguation)]
        retained = retained_disambiguation + retained_other
        for feature in retained:
            matrix[row_index, feature_index[feature]] = 1.0
    return _prior_build(
        "gene_family",
        catalog,
        matrix,
        mask,
        columns,
        (),
        {
            "maximum_document_fraction": config.maximum_document_fraction,
            "maximum_go_dimensions": config.maximum_go_dimensions,
            "disambiguation_buckets": config.disambiguation_buckets,
            "maximum_active_per_gene": config.maximum_active_per_gene,
        },
    )


def build_subcellular(
    catalog: GeneCatalog,
    source_text: str,
    config: SubcellularConfig,
) -> PriorBuild:
    """Build the retained one-hot and multihot Jensen localization rows."""
    label_map = _catalog_label_map(catalog)
    scores, seen, unresolved = _parse_localization_scores(source_text, label_map)
    matrix, mask, columns = _localization_matrix(catalog, scores, seen, config)
    return _prior_build(
        "subcellular",
        catalog,
        matrix,
        mask,
        columns,
        tuple(sorted(unresolved)),
        {"evidence_threshold": config.evidence_threshold},
    )


def _parse_localization_scores(
    source_text: str,
    label_map: dict[str, str],
) -> tuple[dict[str, dict[str, float]], set[str], set[str]]:
    """Resolve Jensen rows to maximum per-gene localization scores."""
    scores: dict[str, dict[str, float]] = {}
    unresolved: set[str] = set()
    seen: set[str] = set()
    for line in source_text.splitlines():
        parts = line.split("\t")
        if len(parts) < 5:
            continue
        label = parts[1].strip()
        hgnc_id = label_map.get(label.casefold())
        if hgnc_id is None:
            if label:
                unresolved.add(label)
            continue
        category = _localization_category(parts[3])
        if category is None:
            continue
        try:
            score = float(parts[4])
        except ValueError:
            continue
        seen.add(hgnc_id)
        by_category = scores.setdefault(hgnc_id, {})
        by_category[category] = max(by_category.get(category, -math.inf), score)
    return scores, seen, unresolved


def _localization_matrix(
    catalog: GeneCatalog,
    scores: dict[str, dict[str, float]],
    seen: set[str],
    config: SubcellularConfig,
) -> tuple[np.ndarray, np.ndarray, tuple[str, ...]]:
    """Encode resolved localization scores as one-hot and multihot columns."""
    multihot_categories = LOCALIZATIONS[:-1]
    columns = tuple(f"onehot:{value}" for value in LOCALIZATIONS) + tuple(
        f"multihot:{value}" for value in multihot_categories
    )
    matrix = np.zeros((len(catalog.genes), len(columns)), dtype=np.float32)
    mask = np.zeros(len(catalog.genes), dtype=bool)
    onehot = {value: index for index, value in enumerate(LOCALIZATIONS)}
    multihot = {
        value: len(LOCALIZATIONS) + index
        for index, value in enumerate(multihot_categories)
    }
    for index, gene in enumerate(catalog.genes):
        if gene.hgnc_id not in seen:
            continue
        mask[index] = True
        accepted = {
            category: score
            for category, score in scores.get(gene.hgnc_id, {}).items()
            if score >= config.evidence_threshold
        }
        if not accepted:
            matrix[index, onehot["Unknown"]] = 1.0
            continue
        dominant = max(accepted, key=lambda value: (accepted[value], value))
        matrix[index, onehot[dominant]] = 1.0
        for category in accepted:
            matrix[index, multihot[category]] = 1.0
    return matrix, mask, columns


def build_pathway_hallmark(
    catalog: GeneCatalog,
    gmt_text: str,
    config: PathwayHallmarkConfig,
) -> PriorBuild:
    """Build canonical Hallmark membership rows from one pinned GMT body."""
    pathways: list[tuple[str, tuple[str, ...]]] = []
    for line in gmt_text.splitlines():
        parts = line.rstrip("\n").split("\t")
        if len(parts) < 3:
            continue
        pathways.append((parts[0], tuple(parts[2:])))
    if len(pathways) != config.expected_pathway_count:
        raise ValueError(
            f"Hallmark pathway count {len(pathways)} differs from "
            f"{config.expected_pathway_count}"
        )
    names = tuple(name for name, _ in pathways)
    if len(names) != len(set(names)):
        raise ValueError("Hallmark GMT repeats a pathway name")
    label_map = _catalog_label_map(catalog)
    matrix = np.zeros((len(catalog.genes), len(pathways)), dtype=np.float32)
    row_by_id = {gene.hgnc_id: index for index, gene in enumerate(catalog.genes)}
    unresolved: set[str] = set()
    for column, (_, labels) in enumerate(pathways):
        for label in labels:
            hgnc_id = label_map.get(label.casefold())
            if hgnc_id is None:
                unresolved.add(label)
                continue
            matrix[row_by_id[hgnc_id], column] = 1.0
    mask = np.any(matrix != 0, axis=1)
    return _prior_build(
        "pathway_hallmark",
        catalog,
        matrix,
        mask,
        names,
        tuple(sorted(unresolved)),
        {"expected_pathway_count": config.expected_pathway_count},
    )


def build_joung_tfatlas(
    catalog: GeneCatalog,
    h5ad_path: Path,
    config: JoungAtlasConfig,
) -> PriorBuild:
    """Stream the atlas once and build signed TF-to-catalog-gene response rows."""
    label_map = _catalog_label_map(catalog)
    summary = _summarize_joung_atlas(h5ad_path, catalog, label_map, config)
    matrix, mask, unresolved_labels = _joung_signed_matrix(
        catalog, label_map, summary, config
    )
    return _prior_build(
        "joung_tfatlas",
        catalog,
        matrix,
        mask,
        tuple(gene.hgnc_id for gene in catalog.genes),
        tuple(sorted(unresolved_labels.union(summary.unresolved_variables))),
        {
            "perturbation_field": config.perturbation_field,
            "gene_symbol_field": config.gene_symbol_field,
            "control_labels": config.control_labels,
            "minimum_cells": config.minimum_cells,
            "response_threshold": config.response_threshold,
            "row_chunk_size": config.row_chunk_size,
        },
    )


def _summarize_joung_atlas(
    h5ad_path: Path,
    catalog: GeneCatalog,
    label_map: dict[str, str],
    config: JoungAtlasConfig,
) -> _JoungSummary:
    """Stream Joung cells into control and perturbation expression sums."""
    controls = {_normalize_tf_label(value) for value in config.control_labels}
    with FastH5ADLoader(h5ad_path) as atlas:
        raw_labels = atlas.read_obs_column(config.perturbation_field)
        normalized_labels = np.asarray(
            [_normalize_tf_label(str(value)) for value in raw_labels], dtype=object
        )
        variable_labels = (
            atlas.read_var_column(config.gene_symbol_field)
            if config.gene_symbol_field is not None
            else atlas.var_names
        )
        column_by_id: dict[str, int] = {}
        unresolved_variables: set[str] = set()
        for column, label in enumerate(variable_labels.tolist()):
            value = str(label)
            hgnc_id = label_map.get(value.casefold())
            if hgnc_id is None:
                unresolved_variables.add(value)
                continue
            column_by_id.setdefault(hgnc_id, column)
        selected_ids = tuple(
            gene.hgnc_id for gene in catalog.genes if gene.hgnc_id in column_by_id
        )
        selected_columns = np.asarray(
            [column_by_id[hgnc_id] for hgnc_id in selected_ids], dtype=np.int64
        )
        group_by_label = {
            label: index
            for index, label in enumerate(
                sorted(
                    {
                        label
                        for label in normalized_labels.tolist()
                        if label not in controls and label_map.get(label.casefold())
                    }
                )
            )
        }
        sums = np.zeros((len(group_by_label), len(selected_ids)), dtype=np.float64)
        counts = np.zeros(len(group_by_label), dtype=np.int64)
        control_sum = np.zeros(len(selected_ids), dtype=np.float64)
        control_count = 0
        for indices, values in atlas.iter_X_chunks(
            col_idx=selected_columns,
            chunk_size=config.row_chunk_size,
        ):
            for local_index, source_index in enumerate(indices.tolist()):
                label = str(normalized_labels[source_index])
                if label in controls:
                    control_sum += values[local_index]
                    control_count += 1
                    continue
                group = group_by_label.get(label)
                if group is not None:
                    sums[group] += values[local_index]
                    counts[group] += 1
    if control_count == 0:
        raise ValueError("Joung atlas contains no declared control cells")
    return _JoungSummary(
        group_by_label=group_by_label,
        selected_ids=selected_ids,
        sums=sums,
        counts=counts,
        control_sum=control_sum,
        control_count=control_count,
        unresolved_variables=frozenset(unresolved_variables),
    )


def _joung_signed_matrix(
    catalog: GeneCatalog,
    label_map: dict[str, str],
    summary: _JoungSummary,
    config: JoungAtlasConfig,
) -> tuple[np.ndarray, np.ndarray, set[str]]:
    """Convert per-label means into signed thresholded catalog edges."""
    matrix = np.zeros((len(catalog.genes), len(catalog.genes)), dtype=np.float32)
    mask = np.zeros(len(catalog.genes), dtype=bool)
    row_by_id = {gene.hgnc_id: index for index, gene in enumerate(catalog.genes)}
    selected_column_by_id = {
        hgnc_id: index for index, hgnc_id in enumerate(summary.selected_ids)
    }
    control_mean = summary.control_sum / summary.control_count
    unresolved_labels: set[str] = set()
    for label, group in summary.group_by_label.items():
        hgnc_id = label_map.get(label.casefold())
        if hgnc_id is None:
            unresolved_labels.add(label)
            continue
        if summary.counts[group] < config.minimum_cells:
            continue
        delta = summary.sums[group] / summary.counts[group] - control_mean
        output_row = row_by_id[hgnc_id]
        mask[output_row] = True
        for target_id, selected_column in selected_column_by_id.items():
            value = delta[selected_column]
            if abs(value) >= config.response_threshold and target_id != hgnc_id:
                matrix[output_row, row_by_id[target_id]] = 1.0 if value > 0 else -1.0
    return matrix, mask, unresolved_labels


def assemble_family64(
    catalog: GeneCatalog,
    blocks: dict[str, PriorBuild],
    split_identity_path: Path,
    coefficient_targets_path: Path,
    config: Family64Config,
) -> Family64Build:
    """Fit grouped ridge on fit coefficients and project all frozen splits."""
    if tuple(blocks) != config.source_names:
        raise ValueError("family64 blocks differ from the declared source order")
    if set(config.penalties) != set(config.source_names):
        raise ValueError("family64 penalties differ from the declared source names")
    expected_ids = tuple(gene.hgnc_id for gene in catalog.genes)
    labels, split_ids = _load_split_identities(catalog, split_identity_path)
    coefficients, coefficient_labels = _load_coefficient_targets(
        catalog, coefficient_targets_path
    )
    if coefficient_labels["fit"] != split_ids["fit"]:
        raise ValueError("fit coefficient rows differ from the frozen split identity")
    if coefficient_labels["tune"] != split_ids["tune"]:
        raise ValueError("tune coefficient rows differ from the frozen split identity")
    raw, widths = _family64_source_matrices(expected_ids, blocks, split_ids)
    augmented = _standardize_family64_sources(raw)
    if config.target_mode in {"direct_svd64", "direct_whiten_svd64"}:
        ridge_targets = _direct_svd64_coefficient_targets(
            coefficients,
            config.dimensions,
            whiten=config.target_mode == "direct_whiten_svd64",
            refit_scope=config.refit_scope,
        )
        predicted = _grouped_ridge_predictions(augmented, ridge_targets, widths, config)
        features = predicted
        tune_correlation = _mean_row_correlation(
            predicted["tune"], ridge_targets["tune"]
        )
    else:
        predicted = _grouped_ridge_predictions(augmented, coefficients, widths, config)
        features = _project_family64_features(predicted, config.dimensions)
        tune_correlation = _mean_row_correlation(
            predicted["tune"], coefficients["tune"]
        )
    metadata = Family64Metadata(
        source_names=config.source_names,
        source_widths=widths,
        penalties={name: config.penalties[name] for name in config.source_names},
        ridge_scale=config.ridge_scale,
        target_mode=config.target_mode,
        refit_scope=config.refit_scope,
        split_hgnc_ids=split_ids,
        coefficient_width=coefficients["fit"].shape[1],
        dimensions=config.dimensions,
        tune_coefficient_row_correlation=tune_correlation,
        matrix_sha256_by_split={
            split: array_bytes_sha256(values) for split, values in features.items()
        },
    )
    return Family64Build(
        features=features,
        hgnc_ids=split_ids,
        labels=labels,
        metadata=metadata,
    )


def _family64_source_matrices(
    expected_ids: tuple[str, ...],
    blocks: dict[str, PriorBuild],
    split_ids: dict[str, tuple[str, ...]],
) -> tuple[dict[str, np.ndarray], dict[str, int]]:
    """Validate block axes and concatenate each frozen split in source order."""
    row_by_id = {hgnc_id: index for index, hgnc_id in enumerate(expected_ids)}
    split_indices = {
        split: np.asarray([row_by_id[hgnc_id] for hgnc_id in ids], dtype=np.int64)
        for split, ids in split_ids.items()
    }
    source_parts: dict[str, list[np.ndarray]] = {
        split: [] for split in ("fit", "tune", "hold_proxy")
    }
    widths: dict[str, int] = {}
    for name, block in blocks.items():
        if block.hgnc_ids != expected_ids:
            raise ValueError(f"{name} row axis differs from the GeneCatalog")
        values = np.asarray(block.matrix, dtype=np.float32)
        if values.ndim != 2 or values.shape[0] != len(expected_ids):
            raise ValueError(f"{name} matrix has an invalid row dimension")
        widths[name] = values.shape[1]
        for split, indices in split_indices.items():
            source_parts[split].append(values[indices])
    return (
        {
            split: np.concatenate(parts, axis=1).astype(np.float32)
            for split, parts in source_parts.items()
        },
        widths,
    )


def _standardize_family64_sources(
    raw: dict[str, np.ndarray],
) -> dict[str, np.ndarray]:
    """Fit source scaling on fit rows and append one intercept column."""
    fit_mean = raw["fit"].mean(axis=0, keepdims=True)
    fit_scale = raw["fit"].std(axis=0, keepdims=True)
    fit_scale = np.where(fit_scale > 1.0e-6, fit_scale, 1.0)
    return {
        split: np.concatenate(
            [
                np.nan_to_num((values - fit_mean) / fit_scale).astype(np.float32),
                np.ones((values.shape[0], 1), dtype=np.float32),
            ],
            axis=1,
        )
        for split, values in raw.items()
    }


def _grouped_ridge_predictions(
    augmented: dict[str, np.ndarray],
    coefficients: dict[str, np.ndarray],
    widths: dict[str, int],
    config: Family64Config,
) -> dict[str, np.ndarray]:
    """Fit source-penalized ridge and predict every split."""
    if config.compute_device == "cuda":
        return _grouped_ridge_predictions_cuda_dual(
            augmented, coefficients, widths, config
        )
    return _grouped_ridge_predictions_cpu_primal(
        augmented, coefficients, widths, config
    )


def _ridge_penalty_vector(
    widths: dict[str, int],
    config: Family64Config,
) -> np.ndarray:
    """Return positive per-feature penalties, excluding the intercept column."""
    penalties = np.empty(sum(widths.values()), dtype=np.float32)
    cursor = 0
    for name in config.source_names:
        end = cursor + widths[name]
        penalties[cursor:end] = config.penalties[name] * config.ridge_scale
        cursor = end
    if np.any(penalties <= 0.0):
        raise ValueError("family64 feature ridge penalties must be positive")
    return penalties


def _grouped_ridge_predictions_cpu_primal(
    augmented: dict[str, np.ndarray],
    coefficients: dict[str, np.ndarray],
    widths: dict[str, int],
    config: Family64Config,
) -> dict[str, np.ndarray]:
    """Retain the historical CPU primal solve for canonical reproducibility."""
    diagonal = np.ones(augmented["fit"].shape[1], dtype=np.float32)
    cursor = 0
    for name in config.source_names:
        end = cursor + widths[name]
        diagonal[cursor:end] = config.penalties[name]
        cursor = end
    diagonal[-1] = 0.0
    fit_x = augmented["fit"]
    gram = fit_x.T @ fit_x + np.diag(diagonal * config.ridge_scale)
    beta = np.linalg.solve(gram, fit_x.T @ coefficients["fit"])
    return {
        split: (values @ beta).astype(np.float32) for split, values in augmented.items()
    }


def _grouped_ridge_predictions_cuda_dual(
    augmented: dict[str, np.ndarray],
    coefficients: dict[str, np.ndarray],
    widths: dict[str, int],
    config: Family64Config,
) -> dict[str, np.ndarray]:
    """Solve wide grouped ridge in FIT-row space while keeping tensors on CUDA.

    The standardized source columns are separated from the unpenalized intercept.
    Centering X and Y analytically eliminates that intercept, after which the
    generalized ridge identity reduces the solve from p x p to n_fit x n_fit:

        beta = Lambda^-1 X.T (I + X Lambda^-1 X.T)^-1 Y.
    """
    if not torch.cuda.is_available():
        raise RuntimeError("family64 CUDA ridge requested but CUDA is unavailable")

    device = torch.device("cuda")
    fit_x = torch.as_tensor(
        augmented["fit"][:, :-1], device=device, dtype=torch.float32
    )
    fit_y = torch.as_tensor(coefficients["fit"], device=device, dtype=torch.float32)
    x_mean = fit_x.mean(dim=0, keepdim=True)
    y_mean = fit_y.mean(dim=0, keepdim=True)
    centered_x = fit_x - x_mean
    centered_y = fit_y - y_mean

    penalty = torch.as_tensor(
        _ridge_penalty_vector(widths, config),
        device=device,
        dtype=torch.float32,
    )
    inverse_penalty = penalty.reciprocal()
    weighted_x = centered_x * inverse_penalty.unsqueeze(0)
    kernel = weighted_x @ centered_x.T
    kernel = 0.5 * (kernel + kernel.T)
    kernel.diagonal().add_(1.0)

    # The row-space system is symmetric positive definite because Lambda > 0.
    factor = torch.linalg.cholesky(kernel)
    dual = torch.cholesky_solve(centered_y, factor)
    beta = inverse_penalty.unsqueeze(1) * (centered_x.T @ dual)

    predictions: dict[str, np.ndarray] = {}
    for split, values in augmented.items():
        split_x = torch.as_tensor(values[:, :-1], device=device, dtype=torch.float32)
        prediction = (split_x - x_mean) @ beta + y_mean
        predictions[split] = prediction.detach().cpu().numpy().astype(np.float32)
    return predictions


def _direct_svd64_coefficient_targets(
    coefficients: dict[str, np.ndarray],
    dimensions: int,
    *,
    whiten: bool = False,
    refit_scope: RefitScope = "fit_and_tune",
) -> dict[str, np.ndarray]:
    """Project response coefficients onto one split-scoped centered SVD basis."""
    combined = np.concatenate(
        tuple(
            np.asarray(
                coefficients[split],
                dtype=np.float32 if refit_scope == "fit_and_tune" else np.float64,
            )
            for split in refit_splits(refit_scope)
        ),
        axis=0,
    )
    mean = combined.mean(axis=0, keepdims=True)
    centered = combined - mean
    _, singular_values, vt = np.linalg.svd(
        centered.astype(np.float64), full_matrices=False
    )
    rank = min(dimensions, vt.shape[0])
    if rank != dimensions:
        raise ValueError(
            "family64 direct SVD target requires "
            f"{dimensions} response dimensions; got {rank}"
        )
    basis = vt[:rank].T.astype(np.float32)
    scale = np.ones((1, rank), dtype=np.float32)
    if whiten:
        scale = np.maximum(
            singular_values[:rank].astype(np.float32, copy=False).reshape(1, rank),
            1.0e-6,
        )
    return {
        split: np.asarray(
            ((np.asarray(values, dtype=np.float32) - mean) @ basis) / scale,
            dtype=np.float32,
        )
        for split, values in coefficients.items()
    }


def _project_family64_features(
    predicted: dict[str, np.ndarray],
    dimensions: int,
) -> dict[str, np.ndarray]:
    """Fit response scaling and SVD on fit predictions, then project all splits."""
    fit_mean = predicted["fit"].mean(axis=0, keepdims=True)
    fit_scale = predicted["fit"].std(axis=0, keepdims=True)
    fit_scale = np.where(fit_scale > 1.0e-6, fit_scale, 1.0)
    standardized = {
        split: np.nan_to_num((values - fit_mean) / fit_scale).astype(np.float32)
        for split, values in predicted.items()
    }
    centered_fit = standardized["fit"] - standardized["fit"].mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(centered_fit.astype(np.float64), full_matrices=False)
    rank = min(dimensions, vt.shape[0])
    if rank != dimensions:
        raise ValueError(
            f"family64 requires {dimensions} response dimensions; got {rank}"
        )
    basis = vt[:rank].T.astype(np.float32)
    return {
        split: np.asarray(values @ basis, dtype=np.float32)
        for split, values in standardized.items()
    }


def compare_baselines(
    current: PriorBuild,
    *,
    historical: PriorBuild | None = None,
    repeated_modern: PriorBuild | None = None,
) -> BaselineComparison:
    """Apply historical parity first, then require one identical modern repeat."""
    historical_exact = (
        None if historical is None else _builds_equal(current, historical)
    )
    repeated_exact = (
        None if repeated_modern is None else _builds_equal(current, repeated_modern)
    )
    if historical_exact:
        classification = "exact_historical"
    elif repeated_exact:
        classification = "repeated_modern_baseline"
    elif historical is not None:
        classification = "historical_mismatch_requires_repeat"
    elif repeated_modern is not None:
        classification = "repeat_mismatch"
    else:
        classification = "uncompared"
    return BaselineComparison(
        classification=classification,
        historical_exact=historical_exact,
        repeated_modern_exact=repeated_exact,
    )


def compare_family64_baselines(
    current: Family64Build,
    *,
    historical_path: Path | None = None,
    repeated_modern_path: Path | None = None,
) -> BaselineComparison:
    """Compare all split identities and values through the same mismatch ladder."""
    historical_exact = (
        None
        if historical_path is None
        else _family64_matches_path(current, historical_path)
    )
    repeated_exact = (
        None
        if repeated_modern_path is None
        else _family64_matches_path(current, repeated_modern_path)
    )
    if historical_exact:
        classification = "exact_historical"
    elif repeated_exact:
        classification = "repeated_modern_baseline"
    elif historical_path is not None:
        classification = "historical_mismatch_requires_repeat"
    elif repeated_modern_path is not None:
        classification = "repeat_mismatch"
    else:
        classification = "uncompared"
    return BaselineComparison(
        classification=classification,
        historical_exact=historical_exact,
        repeated_modern_exact=repeated_exact,
    )


def _load_split_identities(
    catalog: GeneCatalog, path: Path
) -> tuple[dict[str, tuple[str, ...]], dict[str, tuple[str, ...]]]:
    """Resolve the retained split labels to canonical HGNC identities."""
    with np.load(path, allow_pickle=True) as archive:
        labels = {
            "fit": tuple(str(value) for value in archive["perts_fit"].tolist()),
            "tune": tuple(str(value) for value in archive["perts_tune"].tolist()),
            "hold_proxy": tuple(
                str(value)
                for value in archive[
                    "perts_hold" if "perts_hold" in archive else "perts_hold_proxy"
                ].tolist()
            ),
        }
    label_map = _catalog_label_map(catalog)
    resolved: dict[str, tuple[str, ...]] = {}
    for split, split_labels in labels.items():
        ids = tuple(label_map.get(label.casefold()) for label in split_labels)
        missing = tuple(
            label
            for label, hgnc_id in zip(split_labels, ids, strict=True)
            if hgnc_id is None
        )
        if missing:
            raise ValueError(f"{split} contains unresolved perturbations: {missing}")
        resolved_ids = tuple(str(hgnc_id) for hgnc_id in ids)
        if len(resolved_ids) != len(set(resolved_ids)):
            raise ValueError(f"{split} repeats a canonical perturbation")
        resolved[split] = resolved_ids
    flattened = tuple(hgnc_id for split in resolved.values() for hgnc_id in split)
    expected = {gene.hgnc_id for gene in catalog.genes}
    if len(flattened) != len(set(flattened)) or set(flattened) != expected:
        raise ValueError("fit, tune, and hold_proxy do not partition the GeneCatalog")
    return labels, resolved


def _load_coefficient_targets(
    catalog: GeneCatalog, path: Path
) -> tuple[dict[str, np.ndarray], dict[str, tuple[str, ...]]]:
    """Load fit and tune coefficients while rejecting any hold response target."""
    with np.load(path, allow_pickle=True) as archive:
        forbidden = tuple(
            key
            for key in archive.files
            if "hold" in key.casefold()
            and key not in {"perts_hold", "perts_hold_proxy"}
        )
        if forbidden:
            raise ValueError(
                f"coefficient targets expose forbidden hold data: {forbidden}"
            )
        fit_key = "C_fit" if "C_fit" in archive else "coefficient_targets_fit"
        tune_key = "C_tune" if "C_tune" in archive else "coefficient_targets_tune"
        coefficients = {
            "fit": np.asarray(archive[fit_key], dtype=np.float32),
            "tune": np.asarray(archive[tune_key], dtype=np.float32),
        }
        labels = {
            "fit": tuple(str(value) for value in archive["perts_fit"].tolist()),
            "tune": tuple(str(value) for value in archive["perts_tune"].tolist()),
        }
    label_map = _catalog_label_map(catalog)
    resolved: dict[str, tuple[str, ...]] = {}
    for split, split_labels in labels.items():
        ids = tuple(label_map.get(label.casefold()) for label in split_labels)
        if any(hgnc_id is None for hgnc_id in ids):
            raise ValueError(f"{split} coefficient targets contain unresolved rows")
        if coefficients[split].shape[0] != len(ids):
            raise ValueError(f"{split} coefficient rows differ from their identities")
        resolved[split] = tuple(str(hgnc_id) for hgnc_id in ids)
    if coefficients["fit"].shape[1] != coefficients["tune"].shape[1]:
        raise ValueError("fit and tune coefficient widths differ")
    return coefficients, resolved


def _family64_matches_path(current: Family64Build, path: Path) -> bool:
    """Compare every emitted split and perturbation sequence with one archive."""
    with np.load(path, allow_pickle=True) as archive:
        for split, matrix_key, label_key in (
            ("fit", "family64_fit", "perts_fit"),
            ("tune", "family64_tune", "perts_tune"),
            ("hold_proxy", "family64_hold_proxy", "perts_hold_proxy"),
        ):
            if matrix_key not in archive or label_key not in archive:
                return False
            if not np.array_equal(
                current.features[split],
                np.asarray(archive[matrix_key], dtype=np.float32),
            ):
                return False
            if current.labels[split] != tuple(
                str(value) for value in archive[label_key].tolist()
            ):
                return False
    return True


def load_prior_build(
    path: Path,
    metadata_path: Path | None = None,
    *,
    catalog: GeneCatalog | None = None,
) -> PriorBuild:
    """Load one canonical prior archive and its optional retained metadata."""
    with np.load(path, allow_pickle=True) as archive:
        matrix = np.asarray(archive["E"], dtype=np.float32)
        mask = np.asarray(archive["mask"], dtype=bool)
        if "hgnc_ids" in archive:
            hgnc_ids = tuple(str(value) for value in archive["hgnc_ids"].tolist())
        elif "pert_names" in archive and catalog is not None:
            labels = tuple(str(value) for value in archive["pert_names"].tolist())
            label_map = _catalog_label_map(catalog)
            resolved = tuple(label_map.get(label.casefold()) for label in labels)
            if any(value is None for value in resolved):
                missing = tuple(
                    label
                    for label, value in zip(labels, resolved, strict=True)
                    if value is None
                )
                raise ValueError(
                    f"legacy prior contains unresolved row labels: {missing}"
                )
            source_ids = tuple(str(value) for value in resolved)
            if len(source_ids) != len(set(source_ids)):
                raise ValueError(
                    "legacy prior resolves multiple rows to one HGNC identity"
                )
            row_by_id = {hgnc_id: index for index, hgnc_id in enumerate(source_ids)}
            expected_ids = tuple(gene.hgnc_id for gene in catalog.genes)
            if set(row_by_id) != set(expected_ids):
                raise ValueError(
                    "legacy prior rows do not exactly cover the GeneCatalog"
                )
            order = np.asarray(
                [row_by_id[hgnc_id] for hgnc_id in expected_ids], dtype=np.int64
            )
            matrix = matrix[order]
            mask = mask[order]
            hgnc_ids = expected_ids
        else:
            raise ValueError("prior archive lacks canonical hgnc_ids")
    if metadata_path is None:
        columns = tuple(f"column:{index}" for index in range(matrix.shape[1]))
        metadata = PriorBuildMetadata(
            prior_id=path.stem,
            hgnc_ids=hgnc_ids,
            columns=columns,
            covered_gene_count=int(mask.sum()),
            unresolved_labels=(),
            transformation={"loaded_from": path.name},
            matrix_sha256=array_bytes_sha256(matrix),
            mask_sha256=array_bytes_sha256(mask),
        )
    else:
        metadata = PriorBuildMetadata.model_validate_json(metadata_path.read_bytes())
    return PriorBuild(matrix=matrix, mask=mask, hgnc_ids=hgnc_ids, metadata=metadata)


def _prior_build(
    prior_id: str,
    catalog: GeneCatalog,
    matrix: np.ndarray,
    mask: np.ndarray,
    columns: tuple[str, ...],
    unresolved_labels: tuple[str, ...],
    transformation: dict[str, object],
) -> PriorBuild:
    matrix = np.asarray(matrix, dtype=np.float32)
    mask = np.asarray(mask, dtype=bool)
    hgnc_ids = tuple(gene.hgnc_id for gene in catalog.genes)
    if matrix.shape != (len(hgnc_ids), len(columns)):
        raise ValueError(f"{prior_id} matrix dimensions disagree with its named axes")
    if mask.shape != (len(hgnc_ids),):
        raise ValueError(f"{prior_id} mask differs from its row axis")
    metadata = PriorBuildMetadata(
        prior_id=prior_id,
        hgnc_ids=hgnc_ids,
        columns=columns,
        covered_gene_count=int(mask.sum()),
        unresolved_labels=unresolved_labels,
        transformation=transformation,
        matrix_sha256=array_bytes_sha256(matrix),
        mask_sha256=array_bytes_sha256(mask),
    )
    return PriorBuild(matrix=matrix, mask=mask, hgnc_ids=hgnc_ids, metadata=metadata)


def _hgnc_docs_by_id(payload: bytes) -> dict[str, dict[str, object]]:
    decoded = json.loads(payload)
    docs = decoded.get("response", {}).get("docs", [])
    return {
        str(doc["hgnc_id"]): doc
        for doc in docs
        if isinstance(doc, dict) and doc.get("hgnc_id")
    }


def _string_values(value: object) -> tuple[str, ...]:
    values = (
        (value,) if isinstance(value, str) else value if isinstance(value, list) else ()
    )
    return tuple(sorted({str(item).strip() for item in values if str(item).strip()}))


def _go_ids(values: tuple[str, ...]) -> set[str]:
    return {
        match.group(1)
        for value in values
        if (match := re.search(r"(GO:\d+)", value)) is not None
    }


def _superclass(groups: tuple[str, ...], annotation_terms: set[str]) -> str:
    text = " | ".join((*groups, *sorted(annotation_terms))).lower()
    rules = (
        ("Kinase", ("kinase",)),
        ("TF", ("transcription factor",)),
        ("Phosphatase", ("phosphatase",)),
        ("Receptor", ("receptor",)),
        ("Chromatin_Regulator", ("chromatin", "histone", "chromosome")),
        ("Splicing_Factor", ("splicing", "spliceosome", "splice")),
        ("Ribosomal", ("ribosomal", "ribosome")),
        ("Mitochondrial", ("mitochond",)),
    )
    return next(
        (name for name, tokens in rules if any(token in text for token in tokens)),
        "Other",
    )


def _catalog_label_map(catalog: GeneCatalog) -> dict[str, str]:
    labels: dict[str, str] = {}
    for gene in catalog.genes:
        for label in (gene.symbol, *gene.aliases):
            labels[label.casefold()] = gene.hgnc_id
    return labels


def _localization_category(term: str) -> str | None:
    value = term.casefold()
    rules = (
        ("Ribosome", ("ribosom",)),
        ("Nucleus", ("nucleus", "nuclear")),
        ("Cytosol", ("cytosol",)),
        ("Cytoplasm", ("cytoplasm",)),
        ("Mitochondrion", ("mitochond",)),
        ("Peroxisome", ("peroxisom",)),
        ("Endosome_Lysosome", ("endosome", "lysosome")),
        ("Membrane", ("membrane",)),
        ("Secretory", ("secretory", "golgi", "endoplasmic reticulum")),
        ("Extracellular", ("extracellular",)),
    )
    return next(
        (name for name, tokens in rules if any(token in value for token in tokens)),
        None,
    )


def _normalize_tf_label(value: str) -> str:
    """Normalize historical ``prefix-TF`` observation labels to one symbol."""
    return (
        (value.split("-", 1)[1] if "-" in value else value)
        .strip()
        .upper()
        .replace(" ", "")
    )


def _mean_row_correlation(left: np.ndarray, right: np.ndarray) -> float:
    """Return mean Pearson correlation across paired finite matrix rows."""
    if left.shape != right.shape:
        raise ValueError("predicted and observed tune coefficients differ in shape")
    left_centered = left - left.mean(axis=1, keepdims=True)
    right_centered = right - right.mean(axis=1, keepdims=True)
    denominator = np.linalg.norm(left_centered, axis=1) * np.linalg.norm(
        right_centered, axis=1
    )
    correlations = np.divide(
        np.sum(left_centered * right_centered, axis=1),
        denominator,
        out=np.zeros(left.shape[0], dtype=np.float32),
        where=denominator > 0.0,
    )
    return float(np.mean(correlations))


def _builds_equal(left: PriorBuild, right: PriorBuild) -> bool:
    return (
        left.hgnc_ids == right.hgnc_ids
        and np.array_equal(left.mask, right.mask)
        and np.array_equal(left.matrix, right.matrix)
    )
