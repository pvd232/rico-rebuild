"""Build the K562 control-program gene panel from raw counts."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Self, cast

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
from pydantic import BaseModel, ConfigDict, Field, model_validator

from rico.cell_types.k562.atlas import CellQcRecord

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
        description="Repository that supplied the retained MANTRA blacklist."
    )
    source_commit: str = Field(
        pattern=r"^[0-9a-f]{40}$",
        description="Commit containing the retained MANTRA blacklist.",
    )
    source_path: str = Field(
        description="Repository-relative source file containing the blacklist."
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
        if self.symbols_sha256 != ordered_values_sha256(self.symbols):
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
        if self.selected_gene_ids_sha256 != ordered_values_sha256(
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


def ordered_values_sha256(values: tuple[str, ...]) -> str:
    """Digest an ordered string sequence with an unambiguous JSON encoding."""
    payload = json.dumps(values, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def build_immediate_early_gene_set() -> ImmediateEarlyGeneSet:
    """Freeze the core blacklist retained across the legacy MANTRA builders."""
    return ImmediateEarlyGeneSet(
        symbols=CORE_IMMEDIATE_EARLY_GENES,
        source_repository="https://github.com/pvd232/mantra.git",
        source_commit="83af6df07a3958307b33bcd80b93592e80acbe51",
        source_path="src/mantra/sota/programs/discovery/run_programs_state.py",
        symbols_sha256=ordered_values_sha256(CORE_IMMEDIATE_EARLY_GENES),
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
    raw_h5ad: Path,
    qc_record: CellQcRecord,
    immediate_early_gene_set: ImmediateEarlyGeneSet,
    *,
    control_label: str = "non-targeting",
    n_top_genes: int = 2_000,
    span: float = 0.3,
) -> ControlProgramPanel:
    """Fit Seurat v3 on selected K562 control cells and freeze the ranked panel."""
    from importlib.metadata import version

    raw = ad.read_h5ad(raw_h5ad, backed="r")
    try:
        selected_indices = np.asarray(qc_record.selected_indices, dtype=np.int64)
        observed_ids = tuple(str(raw.obs_names[index]) for index in selected_indices)
        if observed_ids != qc_record.selected_cell_ids:
            raise ValueError("quality-control record does not match the raw cell axis")
        if "gene" not in raw.obs:
            raise ValueError("raw atlas lacks the perturbation label field 'gene'")
        if "gene_name" not in raw.var:
            raise ValueError("raw atlas lacks the source gene symbol field 'gene_name'")

        selected_labels = raw.obs.iloc[selected_indices]["gene"].astype(str).to_numpy()
        control_indices = selected_indices[selected_labels == control_label]
        if control_indices.size < 2:
            raise ValueError("fewer than two selected control cells are available")

        var = cast(pd.DataFrame, raw.var)
        reasons = _exclusion_reasons(
            var,
            frozenset(immediate_early_gene_set.symbols),
        )
        eligible_mask = np.asarray([not item for item in reasons], dtype=bool)
        eligible_indices = np.flatnonzero(eligible_mask)
        if eligible_indices.size < n_top_genes:
            raise ValueError(
                f"only {eligible_indices.size} genes remain for a {n_top_genes}-gene panel"
            )

        matrix = raw.X
        if matrix is None:
            raise ValueError("raw atlas has no expression matrix")
        control_counts = np.asarray(matrix[control_indices, :])[:, eligible_indices]
        if not np.isfinite(control_counts).all() or (control_counts < 0).any():
            raise ValueError("control-cell counts must be finite and non-negative")
        if not np.equal(control_counts, np.floor(control_counts)).all():
            raise ValueError("Seurat v3 requires integer raw counts")

        eligible_var = var.iloc[eligible_indices].copy()
        fitted = ad.AnnData(X=control_counts, var=eligible_var)
        statistics = sc.pp.highly_variable_genes(
            fitted,
            n_top_genes=n_top_genes,
            flavor="seurat_v3",
            span=span,
            subset=False,
            inplace=False,
            check_values=True,
        )
        if statistics is None:
            raise RuntimeError("Scanpy did not return highly-variable-gene statistics")

        ranked = statistics.loc[statistics["highly_variable"]].sort_values(
            ["highly_variable_rank"],
            ascending=[True],
            kind="stable",
        )
        if len(ranked) != n_top_genes:
            raise ValueError(
                f"Seurat v3 selected {len(ranked)} genes instead of {n_top_genes}"
            )

        gene_ids = tuple(str(value) for value in raw.var_names)
        symbols = tuple(str(value) for value in var["gene_name"])
        selected_gene_ids = tuple(str(value) for value in ranked.index)
        symbol_by_gene_id = dict(zip(gene_ids, symbols, strict=True))
        selected_gene_symbols = tuple(
            symbol_by_gene_id[gene_id] for gene_id in selected_gene_ids
        )
        rank_by_gene_id = {
            str(gene_id): int(rank)
            for gene_id, rank in ranked["highly_variable_rank"].items()
        }

        variability = tuple(
            GeneVariability(
                gene_id=gene_ids[source_index],
                symbol=symbols[source_index],
                source_index=int(source_index),
                mean=float(statistics.loc[gene_ids[source_index], "means"]),
                variance=float(statistics.loc[gene_ids[source_index], "variances"]),
                normalized_variance=float(
                    statistics.loc[gene_ids[source_index], "variances_norm"]
                ),
                rank=rank_by_gene_id.get(gene_ids[source_index]),
            )
            for source_index in eligible_indices
        )
        excluded = tuple(
            ExcludedGene(
                gene_id=gene_ids[source_index],
                symbol=symbols[source_index],
                source_index=int(source_index),
                reasons=reasons[source_index],
            )
            for source_index in np.flatnonzero(~eligible_mask)
        )
        fitted_cell_ids = tuple(str(raw.obs_names[index]) for index in control_indices)
        return ControlProgramPanel(
            method="scanpy.pp.highly_variable_genes",
            flavor="seurat_v3",
            scanpy_version=version("scanpy"),
            span=span,
            control_label=control_label,
            fitted_cell_count=len(fitted_cell_ids),
            fitted_cell_ids_sha256=ordered_values_sha256(fitted_cell_ids),
            source_gene_count=raw.n_vars,
            eligible_gene_count=len(eligible_indices),
            selected_gene_count=n_top_genes,
            source_gene_ids_sha256=ordered_values_sha256(gene_ids),
            immediate_early_genes=immediate_early_gene_set.symbols,
            excluded_genes=excluded,
            variability=variability,
            selected_gene_ids=selected_gene_ids,
            selected_gene_symbols=selected_gene_symbols,
            selected_gene_ids_sha256=ordered_values_sha256(selected_gene_ids),
        )
    finally:
        raw.file.close()
