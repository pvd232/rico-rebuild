"""Complete frozen biological memberships joined through canonical gene identities."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TypedDict

import numpy as np
import torch

from rico.identifiers import GeneCatalog


class AnnotationInputs(TypedDict):
    gene_hgnc_ids: list[str]
    annotation_terms: list[str]
    relations: dict[str, dict[str, torch.Tensor]]
    annotation_start: int
    source_hashes: dict[str, str]


TYPES = ("hgnc", "go_mf", "go_bp", "go_cc", "keyword")


@dataclass(frozen=True)
class ModernGeneAnnotations:
    catalog: GeneCatalog
    columns: tuple[str, ...]
    matrix: np.ndarray
    source_hashes: dict[str, str]

    @classmethod
    def from_unified(
        cls, catalog: GeneCatalog, inputs: AnnotationInputs
    ) -> ModernGeneAnnotations:
        by_id = {g.hgnc_id: g for g in catalog.genes}
        aligned = GeneCatalog(genes=tuple(by_id[h] for h in inputs["gene_hgnc_ids"]))
        terms = tuple(inputs["annotation_terms"])
        n = len(aligned.genes)
        if len(terms) != len(set(terms)) or len(terms) != 6757:
            raise ValueError("Annotation vocabulary changed")
        if any(not t.startswith(("HGNC_GROUP:", "GO:", "KW:")) for t in terms):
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
        lookup = {g.hgnc_id: i for i, g in enumerate(self.catalog.genes)}
        if len(hgnc_ids) != len(set(hgnc_ids)):
            raise ValueError("Duplicate requested gene identities")
        return self.matrix[[lookup[h] for h in hgnc_ids]]
