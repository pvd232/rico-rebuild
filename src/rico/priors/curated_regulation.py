"""Parse and select the regulatory edges used by the K562 GRN prior."""

from __future__ import annotations

import csv
import io
import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Literal, TypeAlias, cast

EdgeSign: TypeAlias = Literal[-1, 1]
EvidenceProvider: TypeAlias = Literal["collectri", "dorothea_omnipath"]
DOROTHEA_SIGNED_LEVELS = frozenset({"A", "B"})

# The retained reconstruction requires two sources that agree with the
# consensus sign and at least one source with reviewed sign semantics.
CURATED_SIGN_RESOURCES = frozenset(
    {
        "CytReg",
        "DoRothEA-A",
        "GOA",
        "HTRI",
        "HTRIdb",
        "IntAct",
        "NTNU.Curated",
        "PAZAR",
        "ReMap",
        "RegNetwork",
        "SIGNOR",
        "TRED",
        "TFactS",
        "TRRUST",
    }
)


@dataclass(frozen=True, slots=True)
class RegulatoryEvidence:
    """Retain one TF-target claim, its optional consensus sign, and its evidence."""

    source_gene: str
    target_gene: str
    sign: EdgeSign | None
    provider: EvidenceProvider
    evidence_resources: tuple[str, ...] = ()
    dorothea_levels: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class UnsignedRegulatoryEdge:
    """Identify one directed TF-target edge whose sign is ignored."""

    source_gene: str
    target_gene: str
    providers: tuple[EvidenceProvider, ...]
    evidence_resources: tuple[str, ...] = ()
    dorothea_levels: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class SignedRegulatoryEdge:
    """Identify one directed TF-target edge with an activation or inhibition sign."""

    source_gene: str
    target_gene: str
    sign: EdgeSign
    providers: tuple[EvidenceProvider, ...]
    evidence_resources: tuple[str, ...] = ()
    dorothea_levels: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class CuratedRegulatoryEdges:
    """Contain the two edge sets consumed by the MIL regulatory graph."""

    unsigned_edges: tuple[UnsignedRegulatoryEdge, ...]
    signed_edges: tuple[SignedRegulatoryEdge, ...]


def parse_dorothea(source_text: str) -> tuple[RegulatoryEvidence, ...]:
    """Parse the original OmniPath DoRothEA TSV into signed provider evidence."""
    reader = csv.DictReader(io.StringIO(source_text), delimiter="\t")
    required = {
        "source_genesymbol",
        "target_genesymbol",
        "consensus_stimulation",
        "consensus_inhibition",
        "dorothea_level",
    }
    missing = required - set(reader.fieldnames or ())
    if missing:
        raise ValueError(f"DoRothEA TSV is missing columns: {sorted(missing)}")

    rows: list[RegulatoryEvidence] = []
    for row_number, row in enumerate(reader, start=2):
        source_gene = _gene_symbol(row["source_genesymbol"], row_number=row_number)
        target_gene = _gene_symbol(row["target_genesymbol"], row_number=row_number)
        sign = _consensus_sign(
            row["consensus_stimulation"],
            row["consensus_inhibition"],
            row_number=row_number,
        )
        level = row["dorothea_level"].strip().upper()
        if not level:
            raise ValueError(f"DoRothEA row {row_number} has no confidence level")
        rows.append(
            RegulatoryEvidence(
                source_gene=source_gene,
                target_gene=target_gene,
                sign=sign,
                provider="dorothea_omnipath",
                dorothea_levels=(level,),
            )
        )
    merged = _merge_provider_evidence(rows)
    if not merged:
        raise ValueError("DoRothEA TSV contains no regulatory evidence")
    return merged


def parse_collectri(source_json: str | bytes) -> tuple[RegulatoryEvidence, ...]:
    """Parse the original OmniPath CollecTRI JSON into signed provider evidence."""
    payload = json.loads(source_json)
    if not isinstance(payload, list):
        raise ValueError("CollecTRI JSON must contain one top-level array")

    rows: list[RegulatoryEvidence] = []
    for row_number, value in enumerate(payload, start=1):
        if not isinstance(value, dict):
            raise ValueError(f"CollecTRI record {row_number} must be an object")
        row = cast(dict[str, object], value)
        source_gene = _gene_symbol(
            _required_value(row, "source_genesymbol", row_number),
            row_number=row_number,
        )
        target_gene = _gene_symbol(
            _required_value(row, "target_genesymbol", row_number),
            row_number=row_number,
        )
        sign = _consensus_sign(
            _required_value(row, "consensus_stimulation", row_number),
            _required_value(row, "consensus_inhibition", row_number),
            row_number=row_number,
        )
        if sign is None:
            continue
        rows.append(
            RegulatoryEvidence(
                source_gene=source_gene,
                target_gene=target_gene,
                sign=sign,
                provider="collectri",
                evidence_resources=_sign_resources(row, sign, row_number=row_number),
            )
        )
    merged = _merge_provider_evidence(rows)
    if not merged:
        raise ValueError("CollecTRI JSON contains no signed regulatory evidence")
    return merged


def select_curated_regulatory_edges(
    dorothea: Iterable[RegulatoryEvidence],
    collectri: Iterable[RegulatoryEvidence],
) -> CuratedRegulatoryEdges:
    """Select and fuse the unsigned and signed MIL regulatory edge rules.

    The unsigned graph receives every DoRothEA edge and every signed CollecTRI
    edge. The signed graph receives exact DoRothEA A/B edges and CollecTRI edges
    supported by at least two sign-specific resources, including at least one
    resource with curated sign semantics.
    """
    dorothea_rows = tuple(dorothea)
    collectri_rows = tuple(collectri)
    _require_provider(dorothea_rows, "dorothea_omnipath")
    _require_provider(collectri_rows, "collectri")

    signed_evidence = (
        edge
        for edge in dorothea_rows
        if edge.sign is not None
        and DOROTHEA_SIGNED_LEVELS.intersection(edge.dorothea_levels)
    )
    strict_collectri = (
        edge
        for edge in collectri_rows
        if len(edge.evidence_resources) >= 2
        and CURATED_SIGN_RESOURCES.intersection(edge.evidence_resources)
    )
    selected = CuratedRegulatoryEdges(
        unsigned_edges=_merge_unsigned_edges((*dorothea_rows, *collectri_rows)),
        signed_edges=_merge_signed_edges((*signed_evidence, *strict_collectri)),
    )
    if not selected.unsigned_edges or not selected.signed_edges:
        raise ValueError("selected GRN must contain unsigned and signed edges")
    return selected


def _required_value(row: Mapping[str, object], field: str, row_number: int) -> object:
    """Read a required CollecTRI field with its original record number."""
    try:
        return row[field]
    except KeyError as error:
        raise ValueError(
            f"CollecTRI record {row_number} is missing {field!r}"
        ) from error


def _gene_symbol(value: object, *, row_number: int) -> str:
    """Canonicalize one provider symbol and reject an empty identity."""
    symbol = str(value).strip().upper().replace(" ", "")
    if not symbol:
        raise ValueError(f"regulatory record {row_number} has an empty gene symbol")
    return symbol


def _parse_bool(value: object, *, row_number: int) -> bool:
    """Decode the Boolean representations present in the two original exports."""
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value in {0, 1}:
        return bool(value)
    text = str(value).strip().lower()
    if text in {"1", "true", "t", "yes", "y"}:
        return True
    if text in {"0", "false", "f", "no", "n"}:
        return False
    raise ValueError(
        f"regulatory record {row_number} has invalid Boolean value {value!r}"
    )


def _consensus_sign(
    stimulation: object,
    inhibition: object,
    *,
    row_number: int,
) -> EdgeSign | None:
    """Return an unambiguous consensus sign; conflicting signs remain unsigned."""
    stimulates = _parse_bool(stimulation, row_number=row_number)
    inhibits = _parse_bool(inhibition, row_number=row_number)
    if stimulates == inhibits:
        return None
    return 1 if stimulates else -1


def _sign_resources(
    row: Mapping[str, object],
    sign: EdgeSign,
    *,
    row_number: int,
) -> tuple[str, ...]:
    """Read the evidence resources supporting this consensus sign."""
    evidences = row.get("evidences")
    if evidences is None:
        return ()
    if not isinstance(evidences, dict):
        raise ValueError(f"CollecTRI record {row_number} evidences must be an object")
    bucket = evidences.get("positive" if sign == 1 else "negative", [])
    if not isinstance(bucket, list):
        raise ValueError(
            f"CollecTRI record {row_number} sign evidence must be an array"
        )

    resources: set[str] = set()
    for evidence in bucket:
        if not isinstance(evidence, dict):
            raise ValueError(
                f"CollecTRI record {row_number} evidence must be an object"
            )
        resource = str(evidence.get("resource", "")).strip()
        if resource:
            resources.add(resource)
    return tuple(sorted(resources))


def _require_provider(
    evidence: Iterable[RegulatoryEvidence],
    provider: EvidenceProvider,
) -> None:
    """Reject empty or mislabeled evidence before applying provider-specific rules."""
    evidence = tuple(evidence)
    if not evidence:
        raise ValueError(f"{provider} evidence is empty")
    if mismatched := sorted(
        {edge.provider for edge in evidence if edge.provider != provider}
    ):
        raise ValueError(f"expected only {provider} evidence, received {mismatched}")


def _merge_provider_evidence(
    evidence: Iterable[RegulatoryEvidence],
) -> tuple[RegulatoryEvidence, ...]:
    """Combine duplicate claims within a provider while retaining distinct signs."""
    grouped: dict[
        tuple[str, str, EdgeSign | None, EvidenceProvider], dict[str, set[str]]
    ] = {}
    for edge in evidence:
        key = (edge.source_gene, edge.target_gene, edge.sign, edge.provider)
        values = grouped.setdefault(key, {"resources": set(), "levels": set()})
        values["resources"].update(edge.evidence_resources)
        values["levels"].update(edge.dorothea_levels)
    return tuple(
        RegulatoryEvidence(
            source_gene=source_gene,
            target_gene=target_gene,
            sign=sign,
            provider=provider,
            evidence_resources=tuple(sorted(values["resources"])),
            dorothea_levels=tuple(sorted(values["levels"])),
        )
        for (source_gene, target_gene, sign, provider), values in sorted(
            grouped.items(),
            key=lambda item: (
                item[0][0],
                item[0][1],
                item[0][2] or 0,
                item[0][3],
            ),
        )
    )


def _merge_unsigned_edges(
    evidence: Iterable[RegulatoryEvidence],
) -> tuple[UnsignedRegulatoryEdge, ...]:
    """Combine provider support for each directed TF-target pair."""
    grouped: dict[tuple[str, str], dict[str, set[str]]] = {}
    for edge in evidence:
        key = (edge.source_gene, edge.target_gene)
        values = grouped.setdefault(
            key,
            {"providers": set(), "resources": set(), "levels": set()},
        )
        values["providers"].add(edge.provider)
        values["resources"].update(edge.evidence_resources)
        values["levels"].update(edge.dorothea_levels)
    return tuple(
        UnsignedRegulatoryEdge(
            source_gene=source_gene,
            target_gene=target_gene,
            providers=tuple(
                cast(EvidenceProvider, provider)
                for provider in sorted(values["providers"])
            ),
            evidence_resources=tuple(sorted(values["resources"])),
            dorothea_levels=tuple(sorted(values["levels"])),
        )
        for (source_gene, target_gene), values in sorted(grouped.items())
    )


def _merge_signed_edges(
    evidence: Iterable[RegulatoryEvidence],
) -> tuple[SignedRegulatoryEdge, ...]:
    """Combine support separately for activation and inhibition of each pair."""
    grouped: dict[tuple[str, str, EdgeSign], dict[str, set[str]]] = {}
    for edge in evidence:
        if edge.sign is None:
            raise ValueError(
                "signed edge selection received evidence without a consensus sign"
            )
        key = (edge.source_gene, edge.target_gene, edge.sign)
        values = grouped.setdefault(
            key,
            {"providers": set(), "resources": set(), "levels": set()},
        )
        values["providers"].add(edge.provider)
        values["resources"].update(edge.evidence_resources)
        values["levels"].update(edge.dorothea_levels)
    return tuple(
        SignedRegulatoryEdge(
            source_gene=source_gene,
            target_gene=target_gene,
            sign=sign,
            providers=tuple(
                cast(EvidenceProvider, provider)
                for provider in sorted(values["providers"])
            ),
            evidence_resources=tuple(sorted(values["resources"])),
            dorothea_levels=tuple(sorted(values["levels"])),
        )
        for (source_gene, target_gene, sign), values in sorted(grouped.items())
    )
