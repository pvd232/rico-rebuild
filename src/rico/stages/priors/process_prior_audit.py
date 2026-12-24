"""Run the deterministic, benchmark-only process-prior source audit."""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any, Self, cast

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator
from viper.config import BuildConfig, DiagnosticConfig
from viper.stages import StageContext, build, diagnostic

from rico.files import FileSource, open_binary
from rico.identifiers import GeneCatalog, load_gene_catalog
from rico.priors.process_prior_audit import (
    AssertionOccurrence,
    AssertionParticipant,
    IdentifierResolver,
    MappingRecord,
    SourceFileExpectation,
    SourceVerification,
    build_assertion,
    canonical_json_bytes,
    complete_assertion_coverage_summary,
    contradiction_groups,
    current_comparison_graph_coverage,
    read_complex_portal_assertions,
    read_depmap_assertions,
    read_eclip_assertions,
    read_epifactors_assertions,
    read_goa_assertions,
    read_gocam_assertions,
    sha256_file,
    source_coverage_summary,
    verify_source_files,
)


class AuditPerturbationSplitOrder(BaseModel):
    """Validate only the frozen partition surface needed by this CPU audit."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    source_surface_npz: str | None = Field(default=None, min_length=1)
    fit: tuple[str, ...] = Field(min_length=1)
    tune: tuple[str, ...] = Field(min_length=1)
    hold: tuple[str, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_partition(self) -> Self:
        """Require nonempty, unique, disjoint and unpadded split labels."""
        split_values = {
            "fit": self.fit,
            "tune": self.tune,
            "hold": self.hold,
        }
        for name, values in split_values.items():
            if len(set(values)) != len(values):
                raise ValueError(f"{name} perturbations must be unique")
            if any(not value or value != value.strip() for value in values):
                raise ValueError(
                    f"{name} perturbations must be non-empty and unpadded"
                )
        for left, right in (
            ("fit", "tune"),
            ("fit", "hold"),
            ("tune", "hold"),
        ):
            overlap = set(split_values[left]).intersection(split_values[right])
            if overlap:
                raise ValueError(
                    f"{left} and {right} perturbations overlap: "
                    f"{sorted(overlap)[:8]}"
                )
        return self


def _load_json(source: FileSource) -> dict[str, Any]:
    with open_binary(source) as stream:
        return cast(dict[str, Any], json.loads(stream.read()))


def _write_json(destination: Path, value: object) -> None:
    destination.write_bytes(canonical_json_bytes(cast(Any, value)))


def _write_jsonl(destination: Path, records: Iterable[object]) -> None:
    destination.write_bytes(
        b"".join(canonical_json_bytes(cast(Any, record)) for record in records)
    )


def _expectations(source: FileSource) -> tuple[SourceFileExpectation, ...]:
    manifest = _load_json(source)
    if manifest.get("schema_version") != 1:
        raise ValueError("Source manifest schema differs from the reviewed audit")
    return tuple(
        SourceFileExpectation.model_validate(record)
        for record in manifest["expectations"]
    )


def _expected_by_input(
    source: FileSource,
) -> dict[str, SourceFileExpectation]:
    return {item.input_name: item for item in _expectations(source)}


def _verifications(source: FileSource) -> tuple[SourceVerification, ...]:
    inventory = _load_json(source)
    return tuple(
        SourceVerification.model_validate(item)
        for item in inventory["verifications"]
    )


def _require_verified(
    records: Sequence[SourceVerification], required: Iterable[str]
) -> None:
    status = {item.input_name: item.status for item in records}
    failures = {
        name: status.get(name, "missing")
        for name in required
        if status.get(name) != "verified"
    }
    if failures:
        raise ValueError(f"Required sources are not verified: {failures}")


def _npz(source: FileSource) -> dict[str, np.ndarray]:
    with open_binary(source) as stream:
        with np.load(stream, allow_pickle=False) as archive:
            return {name: np.asarray(archive[name]) for name in archive.files}


def _gocam_translation(source: FileSource) -> dict[str, str]:
    graph = _npz(source)
    names = graph["relation_names"].astype(str).tolist()
    relation = names.index("gocam_activity_translation_unknown")
    states = graph["state_ids"].astype(str)
    edges = np.asarray(graph[f"edge_{relation}_index"], dtype=np.int64)
    translated: dict[str, str] = {}
    for left, right in edges.T.tolist():
        raw, hgnc_id = str(states[left]), str(states[right])
        if not hgnc_id.startswith("HGNC:"):
            raise ValueError("GO-CAM translation target is not HGNC")
        previous = translated.setdefault(raw, hgnc_id)
        if previous != hgnc_id:
            raise ValueError(f"GO-CAM activity has multiple owners: {raw}")
    return translated


def _translate_gocam(
    assertions: Sequence[AssertionOccurrence],
    translation: Mapping[str, str],
) -> tuple[AssertionOccurrence, ...]:
    result = []
    for assertion in assertions:
        participants = tuple(
            AssertionParticipant(
                role=item.role,
                raw_identifier=item.raw_identifier,
                mapping_id=item.mapping_id,
                hgnc_id=translation.get(item.raw_identifier),
            )
            for item in assertion.participants
        )
        result.append(
            build_assertion(
                source_id=assertion.source_id,
                source_release=assertion.source_release,
                witness=assertion.witness,
                relation_class=assertion.relation_class,
                participants=participants,
                container_id=assertion.container_id,
                direction=assertion.direction,
                causal_sign=assertion.causal_sign,
                association_polarity=assertion.association_polarity,
                negated=assertion.negated,
                context=assertion.context,
                evidence_codes=assertion.evidence_codes,
                publications=assertion.publications,
                providers=assertion.providers,
            )
        )
    return tuple(result)


def _sources(context: StageContext[BuildConfig]) -> dict[str, FileSource]:
    return {name: context.input_file(name) for name in context.inputs}


def _collect_assertions(
    sources: Mapping[str, FileSource],
    catalog: GeneCatalog,
    eligible_hgnc_ids: set[str],
) -> tuple[tuple[AssertionOccurrence, ...], tuple[MappingRecord, ...]]:
    expected = _expected_by_input(sources["source_manifest"])
    resolver = IdentifierResolver(catalog)
    result: list[AssertionOccurrence] = []
    result.extend(
        _translate_gocam(
            read_gocam_assertions(
                sources["gocam_witnesses"],
                source_release=expected["gocam_witnesses"].source_release,
                source_sha256=expected["gocam_witnesses"].expected_sha256,
                raw_source_sha256=expected["gocam_archive"].expected_sha256,
            ),
            _gocam_translation(sources["historical_mechanism_graph"]),
        )
    )
    result.extend(
        read_eclip_assertions(
            sources["eclip_witnesses"],
            source_release=expected["eclip_witnesses"].source_release,
            source_sha256=expected["eclip_witnesses"].expected_sha256,
            raw_source_sha256=expected["eclip_archive"].expected_sha256,
        )
    )
    result.extend(
        read_goa_assertions(
            sources["goa_human"],
            resolver,
            source_release=expected["goa_human"].source_release,
            source_sha256=expected["goa_human"].expected_sha256,
            eligible_hgnc_ids=eligible_hgnc_ids,
        )
    )
    tables = ("main", "complexes", "histones", "lncrnas")
    result.extend(
        read_epifactors_assertions(
            {name: sources[f"epifactors_{name}_csv"] for name in tables},
            resolver,
            source_release=expected["epifactors_main_csv"].source_release,
            source_sha256={
                name: expected[f"epifactors_{name}_csv"].expected_sha256
                for name in tables
            },
        )
    )
    result.extend(
        read_complex_portal_assertions(
            sources["complex_portal"],
            resolver,
            source_release=expected["complex_portal"].source_release,
            source_sha256=expected["complex_portal"].expected_sha256,
        )
    )
    result.extend(
        read_depmap_assertions(
            sources["depmap_relation"],
            source_release=expected["depmap_relation"].source_release,
            source_sha256=expected["depmap_relation"].expected_sha256,
        )
    )
    direct_records = _mapping_records(result, catalog)
    records = {item.mapping_id: item for item in resolver.records}
    for record in direct_records:
        records.setdefault(record.mapping_id, record)
    scoped = _scope_mapping_records(tuple(records.values()), eligible_hgnc_ids)
    restricted = _restrict_to_catalog(result, catalog)
    assertions = tuple(sorted(restricted, key=lambda item: item.occurrence_id))
    return assertions, scoped


def _restrict_to_catalog(
    assertions: Sequence[AssertionOccurrence], catalog: GeneCatalog
) -> tuple[AssertionOccurrence, ...]:
    """Keep raw witnesses while marking out-of-catalog identities unresolved."""
    known = {gene.hgnc_id for gene in catalog.genes}
    restricted = []
    for assertion in assertions:
        participants = tuple(
            AssertionParticipant(
                role=item.role,
                raw_identifier=item.raw_identifier,
                mapping_id=item.mapping_id,
                hgnc_id=item.hgnc_id if item.hgnc_id in known else None,
            )
            for item in assertion.participants
        )
        restricted.append(
            build_assertion(
                source_id=assertion.source_id,
                source_release=assertion.source_release,
                witness=assertion.witness,
                relation_class=assertion.relation_class,
                participants=participants,
                container_id=assertion.container_id,
                direction=assertion.direction,
                causal_sign=assertion.causal_sign,
                association_polarity=assertion.association_polarity,
                negated=assertion.negated,
                context=assertion.context,
                evidence_codes=assertion.evidence_codes,
                publications=assertion.publications,
                providers=assertion.providers,
            )
        )
    return tuple(restricted)


def _mapping_records(
    assertions: Sequence[AssertionOccurrence], catalog: GeneCatalog
) -> tuple[MappingRecord, ...]:
    """Record direct compiled endpoints before catalog/partition restriction."""
    known = {gene.hgnc_id for gene in catalog.genes}
    records: dict[str, MappingRecord] = {}
    for assertion in assertions:
        for participant in assertion.participants:
            hgnc_id = participant.hgnc_id
            direct = participant.raw_identifier == hgnc_id
            if hgnc_id is None:
                status = "unmapped"
                route = "none"
                reason = "historical compiled witness has no resolved HGNC endpoint"
            elif hgnc_id not in known:
                status = "rejected"
                route = "none"
                reason = "compiled HGNC endpoint is outside the pinned gene catalog"
            else:
                status = "unique"
                route = "hgnc_id" if direct else "reviewed_override"
                reason = "historical compiled endpoint has one pinned catalog identity"
            record = MappingRecord(
                mapping_id=participant.mapping_id,
                source_id=assertion.source_id,
                source_release=assertion.source_release,
                witness_id=assertion.occurrence_id,
                endpoint_role=participant.role,
                raw_identifier=participant.raw_identifier,
                declared_namespace="hgnc" if direct else "source_declared",
                normalized_identifier=participant.raw_identifier.strip(),
                candidate_hgnc_ids=(hgnc_id,) if hgnc_id else (),
                status=status,
                resolution_route=route,
                reason=reason,
            )
            previous = records.setdefault(record.mapping_id, record)
            if previous != record:
                raise ValueError(f"Inconsistent mapping identifier: {record.mapping_id}")
    return tuple(records[key] for key in sorted(records))


def _scope_mapping_records(
    records: Sequence[MappingRecord],
    eligible_hgnc_ids: set[str],
) -> tuple[MappingRecord, ...]:
    scoped = []
    for record in records:
        if (
            record.status == "unique"
            and record.candidate_hgnc_ids[0] not in eligible_hgnc_ids
        ):
            record = record.model_copy(
                update={
                    "status": "outside_partition",
                    "reason": (
                        "unique pinned-catalog identity is outside the audited "
                        "perturbation partition"
                    ),
                }
            )
        scoped.append(record)
    return tuple(sorted(scoped, key=lambda item: item.mapping_id))


def _mapping_row_counters(
    records: Sequence[MappingRecord],
    assertions: Sequence[AssertionOccurrence],
) -> dict[str, dict[str, int]]:
    sources = sorted(
        {item.source_id for item in records}
        | {item.source_id for item in assertions}
    )
    return {
        source: {
            "inspected_row_count": len(
                {
                    item.witness_id
                    for item in records
                    if item.source_id == source
                }
            ),
            "inspected_endpoint_count": sum(
                item.source_id == source for item in records
            ),
            "asserted_occurrence_count": sum(
                item.source_id == source for item in assertions
            ),
        }
        for source in sources
    }


def _partition_hgnc_axis(
    partitions: AuditPerturbationSplitOrder, catalog: GeneCatalog
) -> tuple[str, ...]:
    by_label = {
        label.casefold(): gene.hgnc_id
        for gene in catalog.genes
        for label in (gene.symbol, *gene.aliases)
    }
    symbols = partitions.fit + partitions.tune + partitions.hold
    missing = sorted(symbol for symbol in symbols if symbol.casefold() not in by_label)
    if missing:
        raise ValueError(f"Partition labels are absent from catalog: {missing[:8]}")
    return tuple(by_label[symbol.casefold()] for symbol in symbols)


def _partition_hgnc_ids(
    source: FileSource, catalog: GeneCatalog
) -> set[str]:
    with open_binary(source) as stream:
        partitions = AuditPerturbationSplitOrder.model_validate_json(stream.read())
    return set(_partition_hgnc_axis(partitions, catalog))


@build(config=BuildConfig)
def recover_prior_sources(context: StageContext[BuildConfig]) -> None:
    """Verify exact payload bytes and publish their source inventory."""
    expectations = _expectations(context.input_file("source_manifest"))
    available = {
        name: context.input_file(name)
        for name in context.inputs
        if name != "source_manifest"
    }
    records = verify_source_files(expectations, available)
    counts = Counter(item.status for item in records)
    _write_json(
        context.outputs["inventory"],
        {
            "schema_version": 1,
            "expectation_count": len(expectations),
            "all_verified": all(item.status == "verified" for item in records),
            "status_counts": dict(sorted(counts.items())),
            "verifications": [item.model_dump(mode="json") for item in records],
        },
    )


@build(config=BuildConfig)
def audit_source_identifiers(context: StageContext[BuildConfig]) -> None:
    """Resolve every asserted endpoint and retain each mapping decision."""
    required = {
        "gocam_archive", "eclip_archive", "gencode_v29",
        "gocam_witnesses", "eclip_witnesses", "historical_mechanism_graph",
        "goa_human", "epifactors_main_csv", "epifactors_complexes_csv",
        "epifactors_histones_csv", "epifactors_lncrnas_csv",
        "complex_portal", "depmap_relation",
    }
    _require_verified(_verifications(context.input_file("inventory")), required)
    catalog = load_gene_catalog(context.input_file("catalog"))
    eligible_hgnc_ids = _partition_hgnc_ids(
        context.input_file("partitions"), catalog
    )
    assertions, records = _collect_assertions(
        _sources(context), catalog, eligible_hgnc_ids
    )
    _write_json(
        context.outputs["audit"],
        {
            "schema_version": 2,
            "mapping_count": len(records),
            "unique_hgnc_count": len({
                item.candidate_hgnc_ids[0]
                for item in records
                if item.status in {"unique", "outside_partition"}
            }),
            "by_source": dict(sorted(Counter(item.source_id for item in records).items())),
            "by_status": dict(sorted(Counter(item.status for item in records).items())),
            "by_resolution_route": dict(sorted(
                Counter(item.resolution_route for item in records).items()
            )),
            "row_counters_by_source": _mapping_row_counters(
                records, assertions
            ),
            "ledger_definition": (
                "Every inspected endpoint is retained before assertion filtering; "
                "outside-partition and rejected records are not reconstructed from "
                "surviving participants."
            ),
        },
    )
    _write_jsonl(context.outputs["records"], records)
    _write_jsonl(context.outputs["assertions"], assertions)


@build(config=BuildConfig)
def audit_assertion_semantics(context: StageContext[BuildConfig]) -> None:
    """Separate witnessed occurrences, biological claims, and contradictions."""
    assertions = _read_assertions(context.input_file("resolved_assertions"))
    claims = Counter(item.claim_fingerprint for item in assertions)
    source_sets: dict[str, set[str]] = {}
    for item in assertions:
        source_sets.setdefault(item.claim_fingerprint, set()).add(item.source_id)
    contradictions = contradiction_groups(assertions)
    summary = {
        "schema_version": 1,
        "occurrence_count": len(assertions),
        "unique_claim_count": len(claims),
        "duplicate_occurrence_count": sum(value - 1 for value in claims.values()),
        "cross_source_claim_count": sum(len(value) > 1 for value in source_sets.values()),
        "complete_occurrence_count": sum(
            item.mapping_status == "unique" for item in assertions
        ),
        "contradiction_group_count": len(contradictions),
        "contradiction_groups": [list(group) for group in contradictions],
        "by_source": dict(sorted(Counter(item.source_id for item in assertions).items())),
        "by_relation_class": dict(sorted(
            Counter(item.relation_class for item in assertions).items()
        )),
        "by_mapping_status": dict(sorted(
            Counter(item.mapping_status for item in assertions).items()
        )),
        "by_evidence_layer": dict(sorted(
            Counter(item.witness.evidence_layer for item in assertions).items()
        )),
        "historical_compiled_witness_policy": (
            "GO-CAM and eCLIP assertions are audited historical compiled "
            "witnesses linked to separately verified raw payloads; this run "
            "does not freshly re-derive either source."
        ),
    }
    _write_jsonl(context.outputs["assertions"], assertions)
    _write_json(context.outputs["summary"], summary)


def _read_assertions(source: FileSource) -> tuple[AssertionOccurrence, ...]:
    with open_binary(source) as stream:
        return tuple(
            AssertionOccurrence.model_validate_json(line)
            for line in stream if line.strip()
        )


def _partition_axis(
    graph: Mapping[str, np.ndarray],
    catalog: GeneCatalog,
    partitions: AuditPerturbationSplitOrder,
) -> tuple[dict[str, int], list[str]]:
    expected = list(_partition_hgnc_axis(partitions, catalog))
    observed = graph["hgnc_ids"].astype(str).tolist()
    if observed != expected:
        raise ValueError("Process graph HGNC axis differs from partition catalog order")
    return (
        {
            "fit": len(partitions.fit),
            "tune": len(partitions.tune),
            "hold": len(partitions.hold),
        },
        observed,
    )


def _source_genes(
    assertions: Sequence[AssertionOccurrence],
) -> tuple[dict[str, set[str]], Counter[str]]:
    genes: dict[str, set[str]] = {}
    complete: Counter[str] = Counter()
    for assertion in assertions:
        genes.setdefault(assertion.source_id, set()).update(
            participant.hgnc_id
            for participant in assertion.participants
            if participant.hgnc_id is not None
        )
        if assertion.mapping_status == "unique":
            complete[assertion.source_id] += 1
    return genes, complete


def _coverage_rows(
    current_graph: Mapping[str, Any],
    candidates: Mapping[str, Any],
) -> list[str]:
    rows = ["scope\tsplit\tsource\tmetric\tcount\tdenominator"]
    for split, record in current_graph["splits"].items():
        for metric in (
            "direct_any",
            "direct_fit_supported",
            "direct_fallback_only",
            "strict_self_excluded_fit_peer_support",
        ):
            rows.append(
                f"current_graph\t{split}\tcurrent_comparison_graph\t{metric}\t"
                f"{record[metric]['count']}\t{record['denominator']}"
            )
    for split, record in candidates["splits"].items():
        for source, values in record["sources"].items():
            for metric in (
                "identifier_appearance",
                "current_graph_increment",
                "exclusive_current_graph_increment",
            ):
                rows.append(
                    f"candidate\t{split}\t{source}\t{metric}\t"
                    f"{values[metric]['count']}\t{record['denominator']}"
                )
        for metric in (
            "identifier_appearance_union",
            "current_graph_increment_union",
        ):
            rows.append(
                f"candidate\t{split}\tall_candidates\t{metric}\t"
                f"{record[metric]['count']}\t{record['denominator']}"
            )
    return rows


@build(config=BuildConfig)
def audit_process_coverage(context: StageContext[BuildConfig]) -> None:
    """Compare candidate priors with the pinned current comparison graph."""
    manifest = _load_json(context.input_file("source_manifest"))
    assertions = _read_assertions(context.input_file("assertions"))
    partitions = AuditPerturbationSplitOrder.model_validate_json(
        context.input_file("partitions").read_bytes()
    )
    graph_input = context.input_file("current_comparison_graph")
    graph = _npz(graph_input)
    graph_provenance = _load_json(
        context.input_file("current_comparison_graph_provenance")
    )["process"]
    catalog = load_gene_catalog(context.input_file("catalog"))
    sizes, axis = _partition_axis(graph, catalog, partitions)
    current_graph = cast(
        dict[str, Any], current_comparison_graph_coverage(graph, sizes)
    )
    observed = {
        name: current_graph["splits"][name]["direct_any"]["count"]
        for name in sizes
    }
    if observed != manifest["expected_current_direct_any"]:
        raise ValueError(
            f"Current comparison graph direct-any counts drifted: {observed} != "
            f"{manifest['expected_current_direct_any']}"
        )
    source_genes, complete = _source_genes(assertions)
    current_graph_genes = {
        hgnc_id
        for record in current_graph["splits"].values()
        for hgnc_id in record["direct_any"]["hgnc_ids"]
    }
    boundaries = np.cumsum([0, *sizes.values()]).tolist()
    split_genes = {
        name: axis[boundaries[index] : boundaries[index + 1]]
        for index, name in enumerate(sizes)
    }
    candidates = cast(
        dict[str, Any],
        source_coverage_summary(source_genes, current_graph_genes, split_genes),
    )
    relation_coverage = complete_assertion_coverage_summary(
        assertions, split_genes
    )
    coverage = {
        "schema_version": 2,
        "current_comparison_graph": {
            "sha256": sha256_file(graph_input),
            "resolved_run": graph_provenance["run"],
            "storage_provenance": graph_provenance,
            "coverage": current_graph,
            "direct_any": observed,
        },
        "historical_documented_comparator": {
            "direct_any": manifest["historical_documented_comparator_direct_any"],
            "role": (
                "Historical 1,404/77/243 report only; not the graph audited "
                "for candidate increments."
            ),
        },
        "source_coverage": candidates,
        "complete_assertions_by_source": dict(sorted(complete.items())),
        "relation_class_complete_assertion_coverage": relation_coverage,
    }
    _write_json(context.outputs["coverage"], coverage)
    context.outputs["table"].write_text(
        "\n".join(_coverage_rows(current_graph, candidates)) + "\n"
    )


_HISTORICAL_DECISIONS: dict[str, dict[str, str]] = {
    "go_cam": {
        "historical_disposition": "terminal mechanism route removed; source retained",
        "experiment": "September mechanism experiment and fresh 224-update comparison",
        "observed_result": (
            "Real-minus-shuffled HOLD was -0.000050 in the original comparison; "
            "the paired interval included zero, and saved-checkpoint GO-CAM removal "
            "changed HOLD prediction RMS by 1.32e-7."
        ),
        "scope_limit": (
            "One activity-to-expression implementation on historical development "
            "splits; not an independently matched GO-CAM source ablation."
        ),
        "conclusion": "revisit only as a separate typed channel in an isolated ablation",
    },
    "encode_eclip_k562": {
        "historical_disposition": "direct terminal channel removed; raw source retained",
        "experiment": "saved-checkpoint channel audit after 28 updates",
        "observed_result": (
            "Removing direct eCLIP terminal activity raised HOLD by 0.000132; "
            "the isolated channel also trailed its shuffled control."
        ),
        "scope_limit": (
            "Saved-checkpoint diagnostic of one terminal mapping, not a retrained "
            "source-level ablation."
        ),
        "conclusion": "binding evidence was not rejected; revisit representation only",
    },
    "goa_human": {
        "historical_disposition": "current annotation compiler retains GO annotations",
        "experiment": "October direct GO removal and September modern GO addition",
        "observed_result": (
            "One-seed removal was +0.001054 TUNE and -0.000511 HOLD with intervals "
            "spanning zero; a separate three-seed addition improved mean HOLD by "
            "0.001251978."
        ),
        "scope_limit": (
            "HOLD-guided development across different architectures and estimands; "
            "not independent validation."
        ),
        "conclusion": "retain current annotation use; test new integration separately",
    },
    "complex_portal": {
        "historical_disposition": "retained after PPI deduplication",
        "experiment": "MANTRA v1604 import and later PPI112 deduplication",
        "observed_result": "174 perturbation rows and 59 within-2,057 pairs were covered.",
        "scope_limit": "Coverage and parser history, not a predictive source ablation.",
        "conclusion": "retain n-ary source truth; pair flattening is representational",
    },
    "epifactors": {
        "historical_disposition": "acquired and used only within a bundled consumer",
        "experiment": "MANTRA v870 acquisition and v871 bundled-source comparison",
        "observed_result": (
            "Bundled HOLD was 0.609574 versus 0.612757 for the graph comparison "
            "(-0.003183) despite full query/module coverage."
        ),
        "scope_limit": "Bundled conditioning result; not EpiFactors-specific ablation.",
        "conclusion": "no independent rejection; isolate before any integration",
    },
    "depmap": {
        "historical_disposition": "retained as a distinct functional prior",
        "experiment": "DepMap 24Q4 raw and derived source receipts",
        "observed_result": "Pinned derived coessentiality relation remains recoverable.",
        "scope_limit": "Association evidence is not a causal regulatory mechanism.",
        "conclusion": "retain separately; never coerce association polarity to causal sign",
    },
    "gencode": {
        "historical_disposition": "retained as supporting eCLIP derivation lineage",
        "experiment": "historical eCLIP overlap compiler",
        "observed_result": "GENCODE v29 was required by the historical overlap derivation.",
        "scope_limit": "Annotation support, not independent biological evidence.",
        "conclusion": "retain verified lineage; no fresh re-derivation in this audit",
    },
    "historical_mechanism_graph": {
        "historical_disposition": "retained as historical translation lineage",
        "experiment": "September compiled mechanism graph",
        "observed_result": "Provides reviewed GO-CAM activity-to-HGNC translation.",
        "scope_limit": "Derived translation artifact, not an independent source.",
        "conclusion": "retain only as linkage for historical compiled witnesses",
    },
}


_VERIFIED_DECISIONS = {
    "complex_portal": "retain_existing_source",
    "depmap": "retain_separate_functional_prior",
    "gencode": "retain_as_supporting_lineage",
    "goa_human": "retain_existing_annotation_source",
    "historical_mechanism_graph": "retain_as_supporting_lineage",
}


def _decision(source: str, verified: bool) -> dict[str, str]:
    record = {
        "source": source,
        **_HISTORICAL_DECISIONS[source],
    }
    record["decision"] = (
        _VERIFIED_DECISIONS.get(source, "revisit_in_isolated_ablation")
        if verified
        else "source_not_recovered"
    )
    record["availability"] = "verified" if verified else "unavailable_or_mismatched"
    return record


@diagnostic(config=DiagnosticConfig)
def review_and_publish_audit(context: StageContext[DiagnosticConfig]) -> None:
    """Publish the source-grounded review and conservative decision ledger."""
    inventory = _load_json(context.input_file("inventory"))
    mappings = _load_json(context.input_file("mapping_audit"))
    assertions = _load_json(context.input_file("assertion_summary"))
    coverage = _load_json(context.input_file("coverage"))
    verified: dict[str, bool] = {}
    for item in inventory["verifications"]:
        source = item["source_id"]
        verified[source] = verified.get(source, True) and item["status"] == "verified"
    decisions = {
        "schema_version": 2,
        "decisions": [
            _decision(source, verified[source]) for source in sorted(verified)
        ],
        "guardrail": (
            "Coverage is feasibility evidence only; candidates require isolated "
            "predictive ablations before production integration."
        ),
    }
    lines = [
        "# Process-prior source audit", "",
        "This audit verifies historical bytes, preserves occurrence-level claims, "
        "and measures coverage without changing the production process graph. "
        "GO-CAM and eCLIP are historical compiled witnesses linked to verified raw "
        "payloads, not fresh raw re-derivations.", "",
        "## Source integrity", "", "| Status | Files |", "|---|---:|",
    ]
    for status, count in sorted(inventory["status_counts"].items()):
        lines.append(f"| {status} | {count} |")
    lines.extend([
        "", "## Identifier and assertion audit", "",
        f"- Mapping decisions: {mappings['mapping_count']:,}",
        f"- Unique HGNC identities: {mappings['unique_hgnc_count']:,}",
        f"- Assertion occurrences: {assertions['occurrence_count']:,}",
        f"- Unique claims: {assertions['unique_claim_count']:,}",
        f"- Cross-source claims: {assertions['cross_source_claim_count']:,}",
        f"- Contradiction groups: {assertions['contradiction_group_count']:,}", "",
        "## Current comparison graph coverage", "",
        "The historical 1,404/77/243 figures are a documented comparator only, "
        "not the graph used to calculate candidate increments.",
        f"The pinned current comparison graph is "
        f"{coverage['current_comparison_graph']['direct_any']['fit']}/"
        f"{coverage['current_comparison_graph']['direct_any']['tune']}/"
        f"{coverage['current_comparison_graph']['direct_any']['hold']}; "
        f"SHA-256 {coverage['current_comparison_graph']['sha256']}.",
        "Resolved-run provenance: "
        f"`{json.dumps(coverage['current_comparison_graph']['resolved_run'], sort_keys=True)}`",
        "Storage provenance: "
        f"`{json.dumps(coverage['current_comparison_graph']['storage_provenance'], sort_keys=True)}`",
        "",
        "| Split | Direct any | FIT-supported | Fallback only | Strict peers |",
        "|---|---:|---:|---:|---:|",
    ])
    for split, record in coverage["current_comparison_graph"]["coverage"]["splits"].items():
        lines.append(
            f"| {split} | {record['direct_any']['count']} | "
            f"{record['direct_fit_supported']['count']} | "
            f"{record['direct_fallback_only']['count']} | "
            f"{record['strict_self_excluded_fit_peer_support']['count']} |"
        )
    strict_definition = coverage["current_comparison_graph"]["coverage"][
        "strict_peer_definition"
    ]["definition"]
    lines.extend([
        "",
        f"Strict peers: {strict_definition}",
        "",
        "## Historical decision record",
        "",
        "| Source | Historical disposition | Experiment | Observed result | "
        "Scope limit | Conclusion |",
        "|---|---|---|---|---|---|",
    ])
    for decision in decisions["decisions"]:
        lines.append(
            f"| {decision['source']} | {decision['historical_disposition']} | "
            f"{decision['experiment']} | {decision['observed_result']} | "
            f"{decision['scope_limit']} | {decision['conclusion']} |"
        )
    lines.extend([
        "", "## Interpretation", "",
        "The recovered sources are technically feasible as typed, source-specific "
        "priors. Coverage alone does not justify merging unlike evidence. GO-CAM "
        "causality, eCLIP binding, curated membership, and DepMap coessentiality "
        "need separate channels and isolated ablations.", "",
        "Historical removals should be read as failures of particular representations "
        "or training routes, not evidence that the underlying databases are invalid.", "",
    ])
    context.outputs["audit"].write_text("\n".join(lines))
    _write_json(context.outputs["decisions"], decisions)
