"""Build non-interaction biological priors and their deterministic 64D fusion."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field
from viper.config import BuildConfig as ViperBuildConfig

from rico.cell_types.k562.identifiers import UniProtFeatureRequestManifest
from rico.data.fast_h5ad import FastH5ADLoader
from rico.identifiers import GeneCatalog
from rico.priors.uniprot import UniProtFeatureRow


class PriorBuildConfig(ViperBuildConfig):
    """Configure shared output comparison for one biological-prior build."""

    require_repeat_after_historical_mismatch: bool = Field(
        default=True,
        description="Whether a historical mismatch requires an identical modern repeat.",
    )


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
    """Configure deterministic fusion of the accepted non-interaction blocks."""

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
            "joung_tfatlas",
        ),
        min_length=1,
        description="Ordered accepted prior blocks concatenated before reduction.",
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


@dataclass(frozen=True)
class PriorBuild:
    """Hold one canonical-row prior matrix and its retained metadata."""

    matrix: np.ndarray
    mask: np.ndarray
    hgnc_ids: tuple[str, ...]
    metadata: PriorBuildMetadata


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
            bucket = int(hashlib.sha256(gene.symbol.encode()).hexdigest()[:16], 16)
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
    return _prior_build(
        "subcellular",
        catalog,
        matrix,
        mask,
        columns,
        tuple(sorted(unresolved)),
        {"evidence_threshold": config.evidence_threshold},
    )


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
    matrix = np.zeros((len(catalog.genes), len(catalog.genes)), dtype=np.float32)
    mask = np.zeros(len(catalog.genes), dtype=bool)
    row_by_id = {gene.hgnc_id: index for index, gene in enumerate(catalog.genes)}
    selected_column_by_id = {
        hgnc_id: index for index, hgnc_id in enumerate(selected_ids)
    }
    control_mean = control_sum / control_count
    unresolved_labels: set[str] = set()
    for label, group in group_by_label.items():
        hgnc_id = label_map.get(label.casefold())
        if hgnc_id is None:
            unresolved_labels.add(label)
            continue
        if counts[group] < config.minimum_cells:
            continue
        delta = sums[group] / counts[group] - control_mean
        output_row = row_by_id[hgnc_id]
        mask[output_row] = True
        for target_id, selected_column in selected_column_by_id.items():
            value = delta[selected_column]
            if abs(value) >= config.response_threshold and target_id != hgnc_id:
                matrix[output_row, row_by_id[target_id]] = 1.0 if value > 0 else -1.0
    return _prior_build(
        "joung_tfatlas",
        catalog,
        matrix,
        mask,
        tuple(gene.hgnc_id for gene in catalog.genes),
        tuple(sorted(unresolved_labels.union(unresolved_variables))),
        {
            "perturbation_field": config.perturbation_field,
            "gene_symbol_field": config.gene_symbol_field,
            "control_labels": config.control_labels,
            "minimum_cells": config.minimum_cells,
            "response_threshold": config.response_threshold,
            "row_chunk_size": config.row_chunk_size,
        },
    )


def assemble_family64(
    catalog: GeneCatalog,
    blocks: dict[str, PriorBuild],
    config: Family64Config,
) -> PriorBuild:
    """Fuse accepted canonical-row blocks with deterministic full SVD."""
    if tuple(blocks) != config.source_names:
        raise ValueError("family64 blocks differ from the declared source order")
    expected_ids = tuple(gene.hgnc_id for gene in catalog.genes)
    normalized: list[np.ndarray] = []
    masks: list[np.ndarray] = []
    widths: dict[str, int] = {}
    for name, block in blocks.items():
        if block.hgnc_ids != expected_ids:
            raise ValueError(f"{name} row axis differs from the GeneCatalog")
        values = np.asarray(block.matrix, dtype=np.float64)
        if values.ndim != 2 or values.shape[0] != len(expected_ids):
            raise ValueError(f"{name} matrix has an invalid row dimension")
        means = values.mean(axis=0, keepdims=True)
        scales = values.std(axis=0, keepdims=True)
        scales[scales == 0.0] = 1.0
        normalized.append((values - means) / scales)
        masks.append(np.asarray(block.mask, dtype=bool))
        widths[name] = values.shape[1]
    joined = np.concatenate(normalized, axis=1)
    rank = min(config.dimensions, joined.shape[0], joined.shape[1])
    if rank != config.dimensions:
        raise ValueError(
            f"family64 requires {config.dimensions} available dimensions; got {rank}"
        )
    u, singular_values, _ = np.linalg.svd(joined, full_matrices=False)
    coordinates = u[:, :rank] * singular_values[:rank]
    for column in range(rank):
        pivot = int(np.argmax(np.abs(coordinates[:, column])))
        if coordinates[pivot, column] < 0.0:
            coordinates[:, column] *= -1.0
    matrix = np.asarray(coordinates, dtype=np.float32)
    mask = np.any(np.stack(masks), axis=0)
    return _prior_build(
        "family64_noninteraction",
        catalog,
        matrix,
        mask,
        tuple(f"svd:{index:02d}" for index in range(rank)),
        (),
        {
            "source_names": config.source_names,
            "source_widths": widths,
            "dimensions": config.dimensions,
            "normalization": "column_zscore_all_canonical_rows",
            "reduction": "numpy_full_svd_float64_max_abs_positive",
        },
    )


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
            matrix_sha256=_array_sha256(matrix),
            mask_sha256=_array_sha256(mask),
        )
    else:
        metadata = PriorBuildMetadata.model_validate_json(metadata_path.read_bytes())
    return PriorBuild(matrix=matrix, mask=mask, hgnc_ids=hgnc_ids, metadata=metadata)


def canonical_json_bytes(model: BaseModel) -> bytes:
    """Serialize one retained record with stable key order and a final newline."""
    payload = json.dumps(model.model_dump(mode="json"), indent=2, sort_keys=True)
    return (payload + "\n").encode()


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
        matrix_sha256=_array_sha256(matrix),
        mask_sha256=_array_sha256(mask),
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


def _array_sha256(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def _builds_equal(left: PriorBuild, right: PriorBuild) -> bool:
    return (
        left.hgnc_ids == right.hgnc_ids
        and np.array_equal(left.mask, right.mask)
        and np.array_equal(left.matrix, right.matrix)
    )
