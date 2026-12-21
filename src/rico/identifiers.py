"""Define and validate the canonical gene identities used across MANTRA."""

from __future__ import annotations

from typing import Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

from rico.files import FileSource, open_binary


class IdentifierModel(BaseModel):
    """Make persisted identifier records immutable and reject unknown fields."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class GeneIdentity(IdentifierModel):
    """Represent one canonical human gene across biological data sources."""

    hgnc_id: str = Field(
        pattern=r"^HGNC:\d+$",
        description="Stable HGNC identifier that owns the canonical gene record.",
    )
    symbol: str = Field(
        min_length=1,
        description="Current HGNC-approved gene symbol.",
    )
    ensembl_gene_id: str | None = Field(
        default=None,
        pattern=r"^ENSG\d{11}$",
        description="Stable Ensembl gene identifier without a version suffix.",
    )
    entrez_gene_id: str | None = Field(
        default=None,
        pattern=r"^\d+$",
        description="NCBI Entrez Gene identifier associated with the gene.",
    )
    biotype: str = Field(
        min_length=1,
        description="Gene biotype, including explicit pseudogene classifications.",
    )
    aliases: tuple[str, ...] = Field(
        default=(),
        description="Previous or alternative symbols that may identify this gene.",
    )

    @field_validator("symbol", "biotype")
    @classmethod
    def reject_surrounding_whitespace(cls, value: str) -> str:
        """Reject values whose stored bytes differ from their visible content."""
        if value != value.strip():
            raise ValueError("value must not contain surrounding whitespace")
        return value

    @field_validator("aliases")
    @classmethod
    def validate_aliases(cls, aliases: tuple[str, ...]) -> tuple[str, ...]:
        """Reject blank, padded, or repeated aliases."""
        normalized: set[str] = set()
        for alias in aliases:
            if not alias or alias != alias.strip():
                raise ValueError("aliases must be non-empty and unpadded")
            key = alias.casefold()
            if key in normalized:
                raise ValueError(f"duplicate alias: {alias}")
            normalized.add(key)
        return aliases

    @model_validator(mode="after")
    def reject_symbol_alias(self) -> Self:
        """Prevent the approved symbol from also appearing as an alias."""
        symbol = self.symbol.casefold()
        if any(alias.casefold() == symbol for alias in self.aliases):
            raise ValueError("approved symbol cannot also appear as an alias")
        return self


class GeneCatalog(IdentifierModel):
    """Hold canonical genes and reject identities that cannot be joined safely."""

    genes: tuple[GeneIdentity, ...] = Field(
        min_length=1,
        description="Canonical gene records available to every MANTRA data axis.",
    )

    @model_validator(mode="after")
    def validate_unique_identities(self) -> Self:
        """Reject duplicate identifiers and symbols or aliases with multiple owners."""
        identifiers: dict[str, set[str]] = {
            "hgnc_id": set(),
            "ensembl_gene_id": set(),
            "entrez_gene_id": set(),
        }
        labels: dict[str, str] = {}

        for gene in self.genes:
            values = {
                "hgnc_id": gene.hgnc_id,
                "ensembl_gene_id": gene.ensembl_gene_id,
                "entrez_gene_id": gene.entrez_gene_id,
            }
            for field_name, value in values.items():
                if value is None:
                    continue
                if value in identifiers[field_name]:
                    raise ValueError(f"duplicate {field_name}: {value}")
                identifiers[field_name].add(value)

            for label in (gene.symbol, *gene.aliases):
                key = label.casefold()
                previous_owner = labels.get(key)
                if previous_owner is not None:
                    raise ValueError(
                        f"symbol or alias {label!r} belongs to both "
                        f"{previous_owner} and {gene.hgnc_id}"
                    )
                labels[key] = gene.hgnc_id

        return self


def load_gene_catalog(path: FileSource) -> GeneCatalog:
    """Load one canonical gene catalog from its persisted JSON bytes."""
    with open_binary(path) as stream:
        return GeneCatalog.model_validate_json(stream.read())
