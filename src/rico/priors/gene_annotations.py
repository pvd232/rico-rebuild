"""Map HGNC gene groups, GO terms and UniProt keywords to the genes in the K562 catalog."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import chain
from typing import TypedDict

import numpy as np
import torch

from rico.identifiers import GeneCatalog
from rico.priors.uniprot import UniProtFeatureRow


class AnnotationInputs(TypedDict):
    gene_hgnc_ids: list[str]
    annotation_terms: list[str]
    relations: dict[str, dict[str, torch.Tensor]]
    annotation_start: int
    source_hashes: dict[str, str]


TERM_PREFIXES = ("HGNC_GROUP:", "GO:", "KW:")
TYPES = ("hgnc", "go_mf", "go_bp", "go_cc", "keyword")


def validate_memberships(
    gene_count: int, columns: tuple[str, ...], matrix: np.ndarray
) -> dict[str, int]:
    """Check the gene and term axes and count the terms in each database.

    A database release can add or retire terms. The actual column labels
    identify the vocabulary, even if two releases have the same term count.
    """
    if not columns or len(set(columns)) != len(columns):
        raise ValueError("Annotation columns must be nonempty and unique")
    if any(
        not term.startswith(TERM_PREFIXES) or term in TERM_PREFIXES for term in columns
    ):
        raise ValueError("Expected only HGNC and UniProt annotations")
    if columns != tuple(sorted(columns)):
        raise ValueError("Annotation columns must follow sorted term order")
    if matrix.shape != (gene_count, len(columns)) or not np.isin(matrix, (0, 1)).all():
        raise ValueError("Expected one binary membership per gene and term")
    return {
        prefix: sum(term.startswith(prefix) for term in columns)
        for prefix in TERM_PREFIXES
    }


@dataclass(frozen=True)
class GeneAnnotations:
    """A binary matrix with one row per catalog gene and one column per term.

    A one means the pinned databases associate the term with the gene.
    A zero means the files contain no matching assignment. It cannot rule
    out a biological function that the databases have yet to record.
    """

    catalog: GeneCatalog
    columns: tuple[str, ...]
    matrix: np.ndarray
    source_hashes: dict[str, str]

    @classmethod
    def from_sources(
        cls,
        catalog: GeneCatalog,
        hgnc_complete_set: bytes,
        accessions: Mapping[str, Sequence[str]],
        rows: Sequence[UniProtFeatureRow],
        source_hashes: dict[str, str],
    ) -> GeneAnnotations:
        """Record each HGNC group, GO ID and UniProt keyword once per gene.

        A gene inherits the union of terms on its assigned protein accessions.
        Frequency across other genes never changes that membership.
        """
        documents = json.loads(hgnc_complete_set)["response"]["docs"]
        by_id = {document["hgnc_id"]: document for document in documents}
        if len(by_id) != len(documents):
            raise ValueError("HGNC source repeats a gene identity")
        by_accession = {row.accession: row for row in rows}
        if len(by_accession) != len(rows):
            raise ValueError("UniProt source repeats an accession")
        memberships: list[set[str]] = []
        for gene in catalog.genes:
            document = by_id[gene.hgnc_id]
            groups = document.get("gene_group_id", [])
            if len(groups) != len(document.get("gene_group", [])):
                raise ValueError("HGNC group identifiers and names differ")
            terms = {f"HGNC_GROUP:{group}" for group in groups}
            for accession in accessions.get(gene.hgnc_id, ()):
                row = by_accession.get(accession)
                if row is None:
                    continue
                for value in chain(
                    row.molecular_functions,
                    row.biological_processes,
                    row.cellular_components,
                ):
                    terms.update(re.findall(r"GO:\d+", value))
                terms.update(f"KW:{keyword}" for keyword in row.keywords)
            memberships.append(terms)
        columns = tuple(sorted(set().union(*memberships)))
        column_index = {term: index for index, term in enumerate(columns)}
        # Each cell answers whether a gene has a term. Keep one byte per
        # answer until the ridge fit converts the matrix to floating point.
        matrix = np.zeros((len(catalog.genes), len(columns)), dtype=np.bool_)
        for index, terms in enumerate(memberships):
            matrix[index, [column_index[term] for term in terms]] = True
        return cls(catalog, columns, matrix, dict(source_hashes))

    @classmethod
    def from_unified(
        cls, catalog: GeneCatalog, inputs: AnnotationInputs
    ) -> GeneAnnotations:
        """Read the historical annotation graph used by the original preparation tools."""
        by_id = {g.hgnc_id: g for g in catalog.genes}
        aligned = GeneCatalog(genes=tuple(by_id[h] for h in inputs["gene_hgnc_ids"]))
        terms = tuple(inputs["annotation_terms"])
        n = len(aligned.genes)
        if not terms or len(terms) != len(set(terms)):
            raise ValueError("Annotation vocabulary changed")
        if any(not t.startswith(TERM_PREFIXES) for t in terms):
            raise ValueError("Nonbiological annotation column")
        matrix = np.zeros((n, len(terms)), np.float32)
        for name in TYPES:
            rel = inputs["relations"][name + "_to_gene"]
            crow = rel["crow"].cpu().numpy()
            col = rel["col"].cpu().numpy()
            dst = rel["destinations"].cpu().numpy()
            src = rel["sources"].cpu().numpy() - inputs["annotation_start"]
            if np.any(src < 0) or np.any(src >= len(terms)) or np.any(dst >= n):
                raise ValueError("Invalid membership identity")
            for j, gene in enumerate(dst):
                matrix[gene, src[col[crow[j] : crow[j + 1]]]] = 1.0
        return cls(aligned, terms, matrix, dict(inputs["source_hashes"]))

    def rows_for(self, hgnc_ids: Sequence[str]) -> np.ndarray:
        """Reorder the matrix by HGNC ID, rejecting duplicate and unknown genes."""
        lookup = {g.hgnc_id: i for i, g in enumerate(self.catalog.genes)}
        if len(hgnc_ids) != len(set(hgnc_ids)):
            raise ValueError("Duplicate requested gene identities")
        return self.matrix[[lookup[h] for h in hgnc_ids]]
