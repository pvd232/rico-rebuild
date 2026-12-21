"""Verify canonical gene identity and catalog-wide collision rules."""

import pytest
from pydantic import ValidationError

from rico.identifiers import GeneCatalog, GeneIdentity


def _gene(
    *,
    hgnc_id: str = "HGNC:11998",
    symbol: str = "TP53",
    ensembl_gene_id: str | None = "ENSG00000141510",
    entrez_gene_id: str | None = "7157",
    biotype: str = "protein_coding",
    aliases: tuple[str, ...] = ("P53", "BCC7"),
) -> GeneIdentity:
    """Build one canonical gene for focused model tests."""
    return GeneIdentity(
        hgnc_id=hgnc_id,
        symbol=symbol,
        ensembl_gene_id=ensembl_gene_id,
        entrez_gene_id=entrez_gene_id,
        biotype=biotype,
        aliases=aliases,
    )


def test_preserves_canonical_pseudogene_identity() -> None:
    """Preserve a pseudogene as a gene with its explicit biological type."""
    gene = _gene(
        hgnc_id="HGNC:33721",
        symbol="ALG1L1P",
        ensembl_gene_id="ENSG00000189366",
        entrez_gene_id=None,
        biotype="pseudogene",
        aliases=("ALG1L",),
    )

    assert gene.symbol == "ALG1L1P"
    assert gene.biotype == "pseudogene"
    assert gene.aliases == ("ALG1L",)


@pytest.mark.parametrize(
    ("field_name", "duplicate_value"),
    [
        ("hgnc_id", "HGNC:11998"),
        ("ensembl_gene_id", "ENSG00000141510"),
        ("entrez_gene_id", "7157"),
    ],
)
def test_catalog_rejects_duplicate_identifiers(
    field_name: str,
    duplicate_value: str,
) -> None:
    """Reject two canonical genes that claim the same authoritative identifier."""
    second_values: dict[str, str] = {
        "hgnc_id": "HGNC:5",
        "symbol": "A1BG",
        "ensembl_gene_id": "ENSG00000121410",
        "entrez_gene_id": "1",
    }
    second_values[field_name] = duplicate_value

    with pytest.raises(ValidationError, match=f"duplicate {field_name}"):
        GeneCatalog(
            genes=(
                _gene(),
                _gene(
                    hgnc_id=second_values["hgnc_id"],
                    symbol=second_values["symbol"],
                    ensembl_gene_id=second_values["ensembl_gene_id"],
                    entrez_gene_id=second_values["entrez_gene_id"],
                    aliases=(),
                ),
            )
        )


def test_catalog_rejects_alias_collision() -> None:
    """Reject an alias that names another canonical gene."""
    conflicting_gene = _gene(
        hgnc_id="HGNC:5",
        symbol="P53",
        ensembl_gene_id="ENSG00000121410",
        entrez_gene_id="1",
        aliases=(),
    )

    with pytest.raises(ValidationError, match="belongs to both"):
        GeneCatalog(genes=(_gene(), conflicting_gene))


def test_rejects_transcript_as_gene_identifier() -> None:
    """Reject an Ensembl transcript accession in the gene-identifier field."""
    with pytest.raises(ValidationError, match="ensembl_gene_id"):
        _gene(ensembl_gene_id="ENST00000269305")
