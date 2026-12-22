"""Run the deterministic, benchmark-only process-prior source audit."""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any, cast

import numpy as np
from viper.config import BuildConfig, DiagnosticConfig
from viper.stages import StageContext, build, diagnostic

from rico.domain.control_state import PerturbationSplitOrder
from rico.files import FileSource, open_binary
from rico.identifiers import GeneCatalog, load_gene_catalog
from rico.priors.process_prior_audit import (
    AssertionOccurrence,
    AssertionParticipant,
    IdentifierResolver,
    MappingRecord,
    SourceFileExpectation,
    SourceVerification,
    baseline_process_coverage,
    build_assertion,
    canonical_json_bytes,
    contradiction_groups,
    read_complex_portal_assertions,
    read_depmap_assertions,
    read_eclip_assertions,
    read_epifactors_assertions,
    read_goa_assertions,
    read_gocam_assertions,
    source_coverage_summary,
    verify_source_files,
)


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
) -> tuple[AssertionOccurrence, ...]:
    expected = _expected_by_input(sources["source_manifest"])
    resolver = IdentifierResolver(catalog)
    result: list[AssertionOccurrence] = []
    result.extend(
        _translate_gocam(
            read_gocam_assertions(
                sources["gocam_witnesses"],
                source_release=expected["gocam_witnesses"].source_release,
                source_sha256=expected["gocam_witnesses"].expected_sha256,
            ),
            _gocam_translation(sources["historical_mechanism_graph"]),
        )
    )
    result.extend(
        read_eclip_assertions(
            sources["eclip_witnesses"],
            source_release=expected["eclip_witnesses"].source_release,
            source_sha256=expected["eclip_witnesses"].expected_sha256,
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
    restricted = _restrict_to_catalog(result, catalog)
    return tuple(sorted(restricted, key=lambda item: item.occurrence_id))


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
    known = {gene.hgnc_id for gene in catalog.genes}
    records: dict[str, MappingRecord] = {}
    for assertion in assertions:
        for participant in assertion.participants:
            hgnc_id = participant.hgnc_id
            if hgnc_id is not None and hgnc_id not in known:
                raise ValueError(f"Mapping lies outside catalog: {hgnc_id}")
            unique = hgnc_id is not None
            direct = participant.raw_identifier == hgnc_id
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
                status="unique" if unique else "unmapped",
                resolution_route=(
                    "hgnc_id" if direct else "reviewed_override" if unique else "none"
                ),
                reason=(
                    "source parser resolved one reviewed catalog identity"
                    if unique
                    else "source parser produced no unique catalog identity"
                ),
            )
            previous = records.setdefault(record.mapping_id, record)
            if previous != record:
                raise ValueError(f"Inconsistent mapping identifier: {record.mapping_id}")
    return tuple(records[key] for key in sorted(records))


def _partition_hgnc_axis(
    partitions: PerturbationSplitOrder, catalog: GeneCatalog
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
        partitions = PerturbationSplitOrder.model_validate_json(stream.read())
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
    assertions = _collect_assertions(
        _sources(context), catalog, eligible_hgnc_ids
    )
    records = _mapping_records(assertions, catalog)
    _write_json(
        context.outputs["audit"],
        {
            "schema_version": 1,
            "mapping_count": len(records),
            "unique_hgnc_count": len({
                item.candidate_hgnc_ids[0]
                for item in records if item.status == "unique"
            }),
            "by_source": dict(sorted(Counter(item.source_id for item in records).items())),
            "by_status": dict(sorted(Counter(item.status for item in records).items())),
            "by_resolution_route": dict(sorted(
                Counter(item.resolution_route for item in records).items()
            )),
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
    partitions: PerturbationSplitOrder,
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
    baseline: Mapping[str, Any],
    candidates: Mapping[str, Any],
) -> list[str]:
    rows = ["scope\tsplit\tsource\tmetric\tcount\tdenominator"]
    for split, record in baseline["splits"].items():
        for metric in (
            "direct_any",
            "direct_fit_supported",
            "direct_fallback_only",
            "strict_self_excluded_fit_peer_support",
        ):
            rows.append(
                f"baseline\t{split}\tcurrent_process_graph\t{metric}\t"
                f"{record[metric]['count']}\t{record['denominator']}"
            )
    for split, record in candidates["splits"].items():
        for source, values in record["sources"].items():
            for metric in (
                "identifier_appearance",
                "raw_increment",
                "exclusive_increment",
            ):
                rows.append(
                    f"candidate\t{split}\t{source}\t{metric}\t"
                    f"{values[metric]['count']}\t{record['denominator']}"
                )
        rows.append(
            f"candidate\t{split}\tall_candidates\tunion_increment\t"
            f"{record['union_increment']['count']}\t{record['denominator']}"
        )
    return rows


@build(config=BuildConfig)
def audit_process_coverage(context: StageContext[BuildConfig]) -> None:
    """Measure baseline, source, marginal, and strict FIT-supported coverage."""
    manifest = _load_json(context.input_file("source_manifest"))
    assertions = _read_assertions(context.input_file("assertions"))
    partitions = PerturbationSplitOrder.model_validate_json(
        context.input_file("partitions").read_bytes()
    )
    graph = _npz(context.input_file("baseline_graph"))
    catalog = load_gene_catalog(context.input_file("catalog"))
    sizes, axis = _partition_axis(graph, catalog, partitions)
    baseline = cast(dict[str, Any], baseline_process_coverage(graph, sizes))
    observed = {
        name: baseline["splits"][name]["direct_any"]["count"]
        for name in sizes
    }
    if observed != manifest["expected_current_direct_any"]:
        raise ValueError(
            f"Current baseline direct-any counts drifted: {observed} != "
            f"{manifest['expected_current_direct_any']}"
        )
    source_genes, complete = _source_genes(assertions)
    baseline_genes = {
        hgnc_id
        for record in baseline["splits"].values()
        for hgnc_id in record["direct_any"]["hgnc_ids"]
    }
    boundaries = np.cumsum([0, *sizes.values()]).tolist()
    split_genes = {
        name: axis[boundaries[index] : boundaries[index + 1]]
        for index, name in enumerate(sizes)
    }
    candidates = cast(
        dict[str, Any],
        source_coverage_summary(source_genes, baseline_genes, split_genes),
    )
    coverage = {
        "schema_version": 1,
        "baseline": baseline,
        "documented_direct_any": manifest["documented_baseline_direct_any"],
        "current_direct_any": observed,
        "source_coverage": candidates,
        "complete_assertions_by_source": dict(sorted(complete.items())),
    }
    _write_json(context.outputs["coverage"], coverage)
    context.outputs["table"].write_text(
        "\n".join(_coverage_rows(baseline, candidates)) + "\n"
    )


def _decision(source: str, verified: bool) -> dict[str, str]:
    if not verified:
        return {"source": source, "decision": "blocked", "basis": "source unavailable"}
    if source == "depmap":
        return {
            "source": source,
            "decision": "retain_separate_functional_prior",
            "basis": "coessentiality is association evidence, not a regulatory edge",
        }
    if source in {"historical_mechanism_graph", "gencode"}:
        return {
            "source": source,
            "decision": "retain_as_supporting_lineage",
            "basis": "mapping or annotation support rather than independent evidence",
        }
    return {
        "source": source,
        "decision": "revisit_in_isolated_ablation",
        "basis": "verified evidence with measurable coverage; prediction is untested",
    }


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
        "schema_version": 1,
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
        "and measures coverage without changing the production process graph.", "",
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
        "## Baseline coverage", "",
        "The historical 1,404/77/243 figures are direct-any activity, not "
        "FIT-supported coverage. This audit keeps those concepts separate.",
        f"The pinned current artifact is {coverage['current_direct_any']['fit']}/"
        f"{coverage['current_direct_any']['tune']}/"
        f"{coverage['current_direct_any']['hold']}; the one-gene FIT drift is retained "
        "as an audit finding.", "",
        "| Split | Direct any | FIT-supported | Fallback only | Strict peers |",
        "|---|---:|---:|---:|---:|",
    ])
    for split, record in coverage["baseline"]["splits"].items():
        lines.append(
            f"| {split} | {record['direct_any']['count']} | "
            f"{record['direct_fit_supported']['count']} | "
            f"{record['direct_fallback_only']['count']} | "
            f"{record['strict_self_excluded_fit_peer_support']['count']} |"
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
