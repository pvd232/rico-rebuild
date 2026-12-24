"""Build distinct K562 control-program and response-program gene panels."""

from __future__ import annotations

import ast
import shutil
import tempfile
import zipfile
from collections import Counter
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from typing import Self, cast

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
from pydantic import BaseModel, ConfigDict, Field, model_validator

from rico.config import (
    ControlProgramPanelConfig,
    GenePanelConfig,
    ImmediateEarlyGeneConfig,
)
from rico.data.fast_h5ad import FastH5ADLoader
from rico.domain.atlas import CellQcRecord
from rico.files import FileSource, open_binary
from rico.hashing import ordered_strings_sha256, sha256_bytes

CORE_IMMEDIATE_EARLY_GENES = (
    "FOS",
    "FOSB",
    "JUN",
    "JUNB",
    "JUND",
    "ATF3",
    "EGR1",
    "EGR2",
    "IER2",
    "IER3",
    "IER5",
    "DDIT3",
)

GLOBIN_GENES = (
    "HBA1",
    "HBA2",
    "HBB",
    "HBD",
    "HBE1",
    "HBG1",
    "HBG2",
    "HBM",
    "HBQ1",
    "HBZ",
)


class GenePanelRecord(BaseModel):
    """Make persisted gene-panel records immutable and reject unknown fields."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class ImmediateEarlyGeneSet(GenePanelRecord):
    """Persist the exact core immediate-early genes excluded from discovery."""

    symbols: tuple[str, ...] = Field(
        min_length=1,
        description="Ordered core immediate-early-gene symbols.",
    )
    source_repository: str = Field(
        description="Repository that supplied the immediate-early gene list."
    )
    source_commit: str = Field(
        pattern=r"^[0-9a-f]{40}$",
        description="Commit containing the immediate-early gene list.",
    )
    source_path: str = Field(
        description="Repository-relative source file containing the blacklist."
    )
    source_sha256: str = Field(
        pattern=r"^[0-9a-f]{64}$",
        description="Digest of the downloaded source file that declared the blacklist.",
    )
    source_bytes: int = Field(
        gt=0,
        description="Byte count of the downloaded source file that declared the blacklist.",
    )
    symbols_sha256: str = Field(
        pattern=r"^[0-9a-f]{64}$",
        description="Digest of the ordered symbol sequence.",
    )

    @model_validator(mode="after")
    def validate_symbols(self) -> Self:
        """Require unique unpadded symbols and their matching digest."""
        if len(set(self.symbols)) != len(self.symbols):
            raise ValueError("immediate-early-gene symbols must be unique")
        if any(not symbol or symbol != symbol.strip() for symbol in self.symbols):
            raise ValueError(
                "immediate-early-gene symbols must be non-empty and unpadded"
            )
        if self.symbols_sha256 != ordered_strings_sha256(self.symbols):
            raise ValueError("immediate-early-gene digest does not match its symbols")
        return self


class ExcludedGene(GenePanelRecord):
    """Record why one source-axis gene was ineligible for HVG ranking."""

    gene_id: str = Field(description="Stable source-axis Ensembl gene identifier.")
    symbol: str = Field(description="Source gene symbol used by exclusion rules.")
    source_index: int = Field(ge=0, description="Zero-based source gene-axis index.")
    reasons: tuple[str, ...] = Field(
        min_length=1,
        description="Declared exclusion rules matched by this gene.",
    )


class GeneVariability(GenePanelRecord):
    """Record the Seurat v3 statistics for one eligible source-axis gene."""

    gene_id: str = Field(description="Stable source-axis Ensembl gene identifier.")
    symbol: str = Field(description="Source gene symbol retained for interpretation.")
    source_index: int = Field(ge=0, description="Zero-based source gene-axis index.")
    mean: float = Field(ge=0.0, description="Mean raw count across fitted cells.")
    variance: float = Field(ge=0.0, description="Raw-count sample variance.")
    normalized_variance: float = Field(
        ge=0.0,
        description="Seurat v3 variance after the fitted mean-variance correction.",
    )
    rank: int | None = Field(
        default=None,
        ge=0,
        description="Zero-based Seurat v3 rank when the gene enters the top panel.",
    )


class ControlProgramPanel(GenePanelRecord):
    """Persist the fitted population, exclusions, statistics, and ordered panel."""

    method: str = Field(description="Named highly-variable-gene procedure.")
    flavor: str = Field(description="Scanpy highly-variable-gene flavor.")
    scanpy_version: str = Field(description="Scanpy version used for ranking.")
    span: float = Field(gt=0.0, le=1.0, description="LOESS span used by Seurat v3.")
    control_label: str = Field(description="Perturbation label defining control cells.")
    fitted_cell_count: int = Field(gt=0, description="Selected control cells fitted.")
    fitted_cell_ids_sha256: str = Field(
        pattern=r"^[0-9a-f]{64}$",
        description="Digest of fitted cell identifiers in source order.",
    )
    source_gene_count: int = Field(gt=0, description="Genes on the raw source axis.")
    eligible_gene_count: int = Field(gt=0, description="Genes offered to Seurat v3.")
    selected_gene_count: int = Field(gt=0, description="Genes retained in the panel.")
    source_gene_ids_sha256: str = Field(
        pattern=r"^[0-9a-f]{64}$",
        description="Digest of the complete ordered source gene axis.",
    )
    immediate_early_genes: tuple[str, ...] = Field(
        description="Core immediate-early-gene blacklist consumed by this fit."
    )
    excluded_genes: tuple[ExcludedGene, ...] = Field(
        description="Source genes removed before variability fitting."
    )
    variability: tuple[GeneVariability, ...] = Field(
        description="Seurat v3 statistics for every eligible source-axis gene."
    )
    selected_gene_ids: tuple[str, ...] = Field(
        description="Selected Ensembl gene identifiers in variability-rank order."
    )
    selected_gene_symbols: tuple[str, ...] = Field(
        description="Symbols aligned one-to-one with selected gene identifiers."
    )
    selected_gene_ids_sha256: str = Field(
        pattern=r"^[0-9a-f]{64}$",
        description="Digest of the ordered selected Ensembl gene identifiers.",
    )

    @model_validator(mode="after")
    def validate_panel(self) -> Self:
        """Bind panel counts, ordering, ranks, and digest to one result."""
        if self.eligible_gene_count != len(self.variability):
            raise ValueError("eligible gene count differs from variability records")
        if self.source_gene_count != self.eligible_gene_count + len(
            self.excluded_genes
        ):
            raise ValueError("eligible and excluded genes do not cover the source axis")
        if self.selected_gene_count != len(self.selected_gene_ids):
            raise ValueError("selected gene count differs from selected identifiers")
        if self.selected_gene_count != len(self.selected_gene_symbols):
            raise ValueError("selected gene symbols are not aligned")
        if len(set(self.selected_gene_ids)) != self.selected_gene_count:
            raise ValueError("selected gene identifiers must be unique")
        if self.selected_gene_ids_sha256 != ordered_strings_sha256(
            self.selected_gene_ids
        ):
            raise ValueError("selected gene digest does not match its identifiers")
        selected = sorted(
            (item for item in self.variability if item.rank is not None),
            key=lambda item: cast(int, item.rank),
        )
        if tuple(item.gene_id for item in selected) != self.selected_gene_ids:
            raise ValueError("selected identifiers do not follow variability rank")
        return self


class RecoveredAxisSource(GenePanelRecord):
    """Identify the exact metadata member extracted from a retained K562 artifact."""

    artifact_path: str
    artifact_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    member: str
    member_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    gene_ids_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class RecoveredResponseAxis(GenePanelRecord):
    """Ordered reference IDs without expression values or unverified GEARS symbols."""

    source: RecoveredAxisSource
    gene_ids: tuple[str, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_axis(self) -> Self:
        if len(set(self.gene_ids)) != len(self.gene_ids):
            raise ValueError("recovered response axis contains duplicate identifiers")
        if ordered_strings_sha256(self.gene_ids) != self.source.gene_ids_sha256:
            raise ValueError(
                "recovered response axis digest differs from its identifiers"
            )
        return self


class ResponseGene(GenePanelRecord):
    """Map one ordered GEARS response slot to the raw Figshare atlas."""

    response_index: int = Field(
        ge=0,
        description="Zero-based position on the ordered GEARS response axis.",
    )
    ensembl_gene_id: str = Field(
        pattern=r"^ENSG\d{11}$",
        description="Ensembl gene identifier used for the cross-source join.",
    )
    gears_symbol: str | None = Field(
        min_length=1,
        description="Official GEARS symbol, or None when only its ordered IDs were recovered.",
    )
    atlas_index: int = Field(
        ge=0,
        description="Zero-based column position in the raw Figshare atlas.",
    )
    atlas_symbol: str = Field(
        min_length=1,
        description="Gene symbol stored by the raw Figshare atlas.",
    )
    symbol_occurrences: int | None = Field(
        gt=0,
        description="Occurrences of the verified GEARS symbol; None if unavailable.",
    )


class ResponseProgramPanel(GenePanelRecord):
    """Persist the source, ordered identities, IEGs, and control-panel overlap."""

    selection_rule: str = Field(
        description="Rule that owns membership and order of the response panel."
    )
    source_url: str = Field(description="Official URL of the GEARS source archive.")
    source_datafile_id: int = Field(
        gt=0,
        description="Harvard Dataverse file identifier for the source archive.",
    )
    source_archive_sha256: str = Field(
        pattern=r"^[0-9a-f]{64}$",
        description="Pinned original GEARS archive digest; recovered_axis_source identifies a metadata-only recovery.",
    )
    source_member: str = Field(
        min_length=1,
        description="H5AD member read from the GEARS ZIP archive.",
    )
    source_gene_count: int = Field(
        gt=0,
        description="Number of selected genes from the official GEARS benchmark axis.",
    )
    raw_atlas_gene_count: int = Field(
        gt=0,
        description="Number of genes available on the raw Figshare atlas axis.",
    )
    raw_atlas_gene_ids_sha256: str = Field(
        pattern=r"^[0-9a-f]{64}$",
        description="Digest of the complete ordered raw-atlas Ensembl axis.",
    )
    genes: tuple[ResponseGene, ...] = Field(
        min_length=1,
        description="GEARS response genes in exact benchmark order.",
    )
    gene_ids_sha256: str = Field(
        pattern=r"^[0-9a-f]{64}$",
        description="Digest of the ordered response Ensembl identifiers.",
    )
    core_immediate_early_genes_present: tuple[str, ...] = Field(
        description="Core IEG symbols retained on the response axis."
    )
    control_program_overlap_gene_ids: tuple[str, ...] = Field(
        description="Control-panel Ensembl identifiers also on the response axis."
    )
    control_program_overlap_gene_ids_sha256: str = Field(
        pattern=r"^[0-9a-f]{64}$",
        description="Digest of the ordered control-to-response overlap.",
    )

    recovered_axis_source: RecoveredAxisSource | None = Field(
        default=None,
        description="Provenance of a recovered ID-only reference axis, if used.",
    )

    @model_validator(mode="after")
    def validate_panel(self) -> Self:
        """Bind counts, ordering, joins, retained IEGs, overlap, and digests."""
        if self.source_gene_count != len(self.genes):
            raise ValueError("response gene count differs from gene records")
        if tuple(gene.response_index for gene in self.genes) != tuple(
            range(self.source_gene_count)
        ):
            raise ValueError("response indices must be contiguous and ordered")
        gene_ids = tuple(gene.ensembl_gene_id for gene in self.genes)
        if len(set(gene_ids)) != len(gene_ids):
            raise ValueError("response Ensembl identifiers must be unique")
        if self.gene_ids_sha256 != ordered_strings_sha256(gene_ids):
            raise ValueError("response gene digest does not match its identifiers")
        response_ids = set(gene_ids)
        if any(
            gene_id not in response_ids
            for gene_id in self.control_program_overlap_gene_ids
        ):
            raise ValueError("control-panel overlap contains a non-response gene")
        if self.control_program_overlap_gene_ids_sha256 != ordered_strings_sha256(
            self.control_program_overlap_gene_ids
        ):
            raise ValueError(
                "control-panel overlap digest does not match its identifiers"
            )
        return self


def build_immediate_early_gene_set(
    source_path: FileSource,
    config: ImmediateEarlyGeneConfig,
) -> ImmediateEarlyGeneSet:
    """Parse and freeze ``IEG_CORE`` from byte-pinned MANTRA source code."""
    with open_binary(source_path) as stream:
        source = stream.read()
    if len(source) != config.expected_source_bytes:
        raise ValueError(
            "downloaded IEG source byte count changed: "
            f"{len(source)} != {config.expected_source_bytes}"
        )
    observed_sha256 = sha256_bytes(source)
    if observed_sha256 != config.expected_source_sha256:
        raise ValueError("downloaded IEG source SHA-256 changed")

    syntax = ast.parse(source, filename=config.source_path)
    declarations: list[object] = []
    for node in syntax.body:
        value: ast.expr | None = None
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "IEG_CORE"
            for target in node.targets
        ):
            value = node.value
        elif (
            isinstance(node, ast.AnnAssign)
            and isinstance(node.target, ast.Name)
            and node.target.id == "IEG_CORE"
        ):
            value = node.value
        if value is not None:
            declarations.append(ast.literal_eval(value))
    if len(declarations) != 1:
        raise ValueError("downloaded MANTRA source must declare IEG_CORE exactly once")
    declared = declarations[0]
    symbols = CORE_IMMEDIATE_EARLY_GENES
    if declared != symbols and declared != list(symbols):
        raise ValueError("downloaded IEG_CORE differs from the accepted 12-gene tuple")
    return ImmediateEarlyGeneSet(
        symbols=symbols,
        source_repository=config.source_repository,
        source_commit=config.source_commit,
        source_path=config.source_path,
        source_sha256=observed_sha256,
        source_bytes=len(source),
        symbols_sha256=ordered_strings_sha256(symbols),
    )


def _exclusion_reasons(
    var: pd.DataFrame,
    immediate_early_genes: frozenset[str],
) -> tuple[tuple[str, ...], ...]:
    """Classify every gene against the declared control-panel exclusions."""
    symbols = var["gene_name"].astype(str).str.upper()
    chromosomes = (
        var["chr"].astype(str).str.casefold()
        if "chr" in var
        else pd.Series("", index=var.index)
    )
    results: list[tuple[str, ...]] = []
    globins = frozenset(GLOBIN_GENES)
    for symbol, chromosome in zip(symbols, chromosomes, strict=True):
        reasons: list[str] = []
        if chromosome in {"mt", "chrm", "m", "mitochondrial"} or symbol.startswith(
            "MT-"
        ):
            reasons.append("mitochondrial")
        if symbol.startswith(("RPL", "RPS")):
            reasons.append("ribosomal")
        if symbol in globins:
            reasons.append("globin")
        if symbol == "MALAT1":
            reasons.append("malat1")
        if symbol in immediate_early_genes:
            reasons.append("core_immediate_early")
        results.append(tuple(reasons))
    return tuple(results)


def build_control_program_panel(
    raw_h5ad: FileSource,
    qc_record: CellQcRecord,
    immediate_early_gene_set: ImmediateEarlyGeneSet,
    config: ControlProgramPanelConfig,
) -> ControlProgramPanel:
    """Fit Seurat v3 on selected K562 control cells and freeze the ranked panel."""
    policy = _ControlPanelPolicy(
        control_label=config.control_label,
        n_top_genes=config.n_top_genes,
        span=config.span,
        immediate_early_genes=immediate_early_gene_set.symbols,
    )
    source = _load_control_panel_source(raw_h5ad, qc_record, policy)
    statistics = _fit_control_variability(source, policy)
    return _control_program_panel_record(source, statistics, policy)


@dataclass(frozen=True)
class _ControlPanelPolicy:
    """Carry the immutable selection policy through pure panel helpers."""

    control_label: str
    n_top_genes: int
    span: float
    immediate_early_genes: tuple[str, ...]


@dataclass(frozen=True)
class _ControlPanelSource:
    """Carry the immutable raw-atlas slice used by Seurat v3."""

    gene_ids: tuple[str, ...]
    symbols: tuple[str, ...]
    reasons: tuple[tuple[str, ...], ...]
    eligible_indices: np.ndarray
    eligible_var: pd.DataFrame
    control_counts: np.ndarray
    fitted_cell_ids: tuple[str, ...]


def _load_control_panel_source(
    raw_h5ad: FileSource,
    qc_record: CellQcRecord,
    policy: _ControlPanelPolicy,
) -> _ControlPanelSource:
    """Read and validate the exact control-cell counts offered to Seurat v3."""
    with open_binary(raw_h5ad) as stream, FastH5ADLoader(stream) as raw:
        selected_indices = np.asarray(qc_record.selected_indices, dtype=np.int64)
        observed_ids = tuple(str(raw.obs_names[index]) for index in selected_indices)
        if observed_ids != qc_record.selected_cell_ids:
            raise ValueError("quality-control record does not match the raw cell axis")
        if "gene" not in raw.obs_keys:
            raise ValueError("raw atlas lacks the perturbation label field 'gene'")
        if "gene_name" not in raw.var_keys:
            raise ValueError("raw atlas lacks the source gene symbol field 'gene_name'")

        selected_labels = raw.read_obs_column("gene")[selected_indices].astype(str)
        control_indices = selected_indices[selected_labels == policy.control_label]
        if control_indices.size < 2:
            raise ValueError("fewer than two selected control cells are available")

        var = pd.DataFrame(
            {"gene_name": raw.read_var_column("gene_name")},
            index=pd.Index(raw.var_names, name=raw.axis_index_field("var")),
        )
        if "chr" in raw.var_keys:
            var["chr"] = raw.read_var_column("chr")
        reasons = _exclusion_reasons(
            var,
            frozenset(policy.immediate_early_genes),
        )
        eligible_mask = np.asarray([not item for item in reasons], dtype=bool)
        eligible_indices = np.flatnonzero(eligible_mask)
        if eligible_indices.size < policy.n_top_genes:
            raise ValueError(
                "only "
                f"{eligible_indices.size} genes remain for a "
                f"{policy.n_top_genes}-gene panel"
            )

        control_counts = raw.read_X_rows_cols(
            row_idx=control_indices,
            col_idx=eligible_indices,
        )
        if not np.isfinite(control_counts).all() or (control_counts < 0).any():
            raise ValueError("control-cell counts must be finite and non-negative")
        if not np.equal(control_counts, np.floor(control_counts)).all():
            raise ValueError("Seurat v3 requires integer raw counts")
        gene_ids = tuple(str(value) for value in raw.var_names)
        symbols = tuple(str(value) for value in var["gene_name"])
        fitted_cell_ids = tuple(str(raw.obs_names[index]) for index in control_indices)
        return _ControlPanelSource(
            gene_ids=gene_ids,
            symbols=symbols,
            reasons=reasons,
            eligible_indices=eligible_indices,
            eligible_var=var.iloc[eligible_indices].copy(),
            control_counts=control_counts,
            fitted_cell_ids=fitted_cell_ids,
        )


def _fit_control_variability(
    source: _ControlPanelSource,
    policy: _ControlPanelPolicy,
) -> pd.DataFrame:
    """Run Seurat v3 and return its complete eligible-gene statistics."""
    fitted = ad.AnnData(X=source.control_counts, var=source.eligible_var)
    statistics = sc.pp.highly_variable_genes(
        fitted,
        n_top_genes=policy.n_top_genes,
        flavor="seurat_v3",
        span=policy.span,
        subset=False,
        inplace=False,
        check_values=False,  # Raw counts passed the integer check above.
    )
    if statistics is None:
        raise RuntimeError("Scanpy did not return highly-variable-gene statistics")
    if int(statistics["highly_variable"].sum()) != policy.n_top_genes:
        raise ValueError(
            "Seurat v3 selected "
            f"{int(statistics['highly_variable'].sum())} genes instead of "
            f"{policy.n_top_genes}"
        )
    return statistics


def _control_program_panel_record(
    source: _ControlPanelSource,
    statistics: pd.DataFrame,
    policy: _ControlPanelPolicy,
) -> ControlProgramPanel:
    """Convert fitted statistics and source axes into the persisted panel record."""
    ranked = statistics.loc[statistics["highly_variable"]].sort_values(
        ["highly_variable_rank"], ascending=[True], kind="stable"
    )
    selected_gene_ids = tuple(str(value) for value in ranked.index)
    symbol_by_gene_id = dict(zip(source.gene_ids, source.symbols, strict=True))
    selected_gene_symbols = tuple(
        symbol_by_gene_id[gene_id] for gene_id in selected_gene_ids
    )
    rank_by_gene_id = {
        str(gene_id): int(rank)
        for gene_id, rank in ranked["highly_variable_rank"].items()
    }
    variability = tuple(
        GeneVariability(
            gene_id=source.gene_ids[source_index],
            symbol=source.symbols[source_index],
            source_index=int(source_index),
            mean=float(statistics.loc[source.gene_ids[source_index], "means"]),
            variance=float(statistics.loc[source.gene_ids[source_index], "variances"]),
            normalized_variance=float(
                statistics.loc[source.gene_ids[source_index], "variances_norm"]
            ),
            rank=rank_by_gene_id.get(source.gene_ids[source_index]),
        )
        for source_index in source.eligible_indices
    )
    eligible = frozenset(source.eligible_indices.tolist())
    excluded = tuple(
        ExcludedGene(
            gene_id=gene_id,
            symbol=source.symbols[source_index],
            source_index=source_index,
            reasons=source.reasons[source_index],
        )
        for source_index, gene_id in enumerate(source.gene_ids)
        if source_index not in eligible
    )
    return ControlProgramPanel(
        method="scanpy.pp.highly_variable_genes",
        flavor="seurat_v3",
        scanpy_version=version("scanpy"),
        span=policy.span,
        control_label=policy.control_label,
        fitted_cell_count=len(source.fitted_cell_ids),
        fitted_cell_ids_sha256=ordered_strings_sha256(source.fitted_cell_ids),
        source_gene_count=len(source.gene_ids),
        eligible_gene_count=len(source.eligible_indices),
        selected_gene_count=policy.n_top_genes,
        source_gene_ids_sha256=ordered_strings_sha256(source.gene_ids),
        immediate_early_genes=policy.immediate_early_genes,
        excluded_genes=excluded,
        variability=variability,
        selected_gene_ids=selected_gene_ids,
        selected_gene_symbols=selected_gene_symbols,
        selected_gene_ids_sha256=ordered_strings_sha256(selected_gene_ids),
    )


def _read_gears_axis(
    archive: FileSource, member: str
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Extract the declared GEARS H5AD and return its Ensembl IDs and symbols."""
    with open_binary(archive) as stream, zipfile.ZipFile(stream) as bundle:
        try:
            member_info = bundle.getinfo(member)
        except KeyError as error:
            available = sorted(
                name for name in bundle.namelist() if name.endswith(".h5ad")
            )
            raise ValueError(
                f"GEARS archive lacks {member!r}; H5AD members: {available}"
            ) from error
        with tempfile.TemporaryDirectory(prefix="rico-gears-") as temporary:
            extracted = Path(temporary) / "perturb_processed.h5ad"
            with bundle.open(member_info) as source, extracted.open("wb") as target:
                shutil.copyfileobj(source, target, length=16 * 1024 * 1024)
            with FastH5ADLoader(extracted) as benchmark:
                if "gene_name" not in benchmark.var_keys:
                    raise ValueError("GEARS benchmark lacks var['gene_name']")
                if benchmark.axis_index_field("var") != "gene_id":
                    raise ValueError("GEARS benchmark var index is not named 'gene_id'")
                gene_ids = tuple(str(value) for value in benchmark.var_names)
                symbols = tuple(
                    str(value) for value in benchmark.read_var_column("gene_name")
                )
    return gene_ids, symbols


def build_response_program_panel(
    gears_archive: FileSource,
    raw_h5ad: FileSource,
    immediate_early_gene_set: ImmediateEarlyGeneSet,
    control_program_panel: ControlProgramPanel,
    config: GenePanelConfig,
) -> ResponseProgramPanel:
    """Rebuild the ordered GEARS axis and join it to Figshare by Ensembl ID."""
    gene_ids, gears_symbols = _read_gears_axis(gears_archive, config.archive_member)
    return _join_response_axis(
        gene_ids,
        gears_symbols,
        raw_h5ad,
        immediate_early_gene_set,
        control_program_panel,
        config,
    )


def build_response_program_panel_from_axis(
    reference: RecoveredResponseAxis,
    raw_h5ad: FileSource,
    immediate_early_gene_set: ImmediateEarlyGeneSet,
    control_program_panel: ControlProgramPanel,
    config: GenePanelConfig,
) -> ResponseProgramPanel:
    """Join a recovered reference whose complete ordered ID digest matches GEARS."""
    return _join_response_axis(
        reference.gene_ids,
        None,
        raw_h5ad,
        immediate_early_gene_set,
        control_program_panel,
        config,
        recovered_axis_source=reference.source,
    )


def _join_response_axis(
    gene_ids: tuple[str, ...],
    gears_symbols: tuple[str, ...] | None,
    raw_h5ad: FileSource,
    immediate_early_gene_set: ImmediateEarlyGeneSet,
    control_program_panel: ControlProgramPanel,
    config: GenePanelConfig,
    *,
    recovered_axis_source: RecoveredAxisSource | None = None,
) -> ResponseProgramPanel:
    if len(gene_ids) != config.expected_gene_count:
        raise ValueError(
            "GEARS benchmark has "
            f"{len(gene_ids)} genes; expected {config.expected_gene_count}"
        )
    observed_digest = ordered_strings_sha256(gene_ids)
    if observed_digest != config.expected_gene_ids_sha256:
        raise ValueError("ordered GEARS gene identifiers differ from the pinned axis")

    with open_binary(raw_h5ad) as stream, FastH5ADLoader(stream) as raw:
        if "gene_name" not in raw.var_keys:
            raise ValueError("raw atlas lacks var['gene_name']")
        atlas_ids = tuple(str(value) for value in raw.var_names)
        if len(set(atlas_ids)) != len(atlas_ids):
            raise ValueError("raw-atlas Ensembl identifiers must be unique")
        atlas_symbols = tuple(str(value) for value in raw.read_var_column("gene_name"))
        atlas_by_id = {
            gene_id: (index, atlas_symbols[index])
            for index, gene_id in enumerate(atlas_ids)
        }
        missing = tuple(gene_id for gene_id in gene_ids if gene_id not in atlas_by_id)
        selection_rule = "official GEARS replogle_k562_essential benchmark axis"
        if config.expected_intersection_sha256 is None:
            if missing:
                raise ValueError(
                    f"raw atlas lacks {len(missing)} GEARS Ensembl identifiers: {missing[:5]}"
                )
        else:
            retained = tuple(
                index
                for index, gene_id in enumerate(gene_ids)
                if gene_id in atlas_by_id
            )
            if not retained:
                raise ValueError("GEARS and atlas have no shared response genes")
            gene_ids = tuple(gene_ids[index] for index in retained)
            gears_symbols = (
                tuple(gears_symbols[index] for index in retained)
                if gears_symbols is not None
                else None
            )
            observed_digest = ordered_strings_sha256(gene_ids)
            if observed_digest != config.expected_intersection_sha256:
                raise ValueError(
                    "ordered GEARS-atlas intersection differs from the pinned axis"
                )
            selection_rule += " intersected with the target atlas by Ensembl identifier"

        if recovered_axis_source is not None:
            selection_rule += (
                " (recovered ordered IDs; target atlas symbols for IEG annotation)"
            )
        symbol_counts = Counter(gears_symbols or ())
        verified_symbols = (
            gears_symbols if gears_symbols is not None else (None,) * len(gene_ids)
        )
        genes = tuple(
            ResponseGene(
                response_index=index,
                ensembl_gene_id=gene_id,
                gears_symbol=symbol,
                atlas_index=atlas_by_id[gene_id][0],
                atlas_symbol=atlas_by_id[gene_id][1],
                symbol_occurrences=symbol_counts[symbol]
                if symbol is not None
                else None,
            )
            for index, (gene_id, symbol) in enumerate(
                zip(gene_ids, verified_symbols, strict=True)
            )
        )
        response_ids = frozenset(gene_ids)
        response_symbols = frozenset(
            gears_symbols
            if gears_symbols is not None
            else (gene.atlas_symbol for gene in genes)
        )
        retained_iegs = tuple(
            symbol
            for symbol in immediate_early_gene_set.symbols
            if symbol in response_symbols
        )
        overlap = tuple(
            gene_id
            for gene_id in control_program_panel.selected_gene_ids
            if gene_id in response_ids
        )
        return ResponseProgramPanel(
            selection_rule=selection_rule,
            source_url="https://dataverse.harvard.edu/api/access/datafile/7458695",
            source_datafile_id=7_458_695,
            source_archive_sha256=config.source_archive_sha256,
            source_member=config.archive_member,
            source_gene_count=len(gene_ids),
            raw_atlas_gene_count=len(atlas_ids),
            raw_atlas_gene_ids_sha256=ordered_strings_sha256(atlas_ids),
            genes=genes,
            gene_ids_sha256=observed_digest,
            core_immediate_early_genes_present=retained_iegs,
            control_program_overlap_gene_ids=overlap,
            control_program_overlap_gene_ids_sha256=ordered_strings_sha256(overlap),
            recovered_axis_source=recovered_axis_source,
        )
