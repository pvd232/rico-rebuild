"""Exercise deterministic source, assertion and coverage audit semantics."""

from __future__ import annotations

import gzip
import hashlib
import json
from collections.abc import Iterator
from contextlib import contextmanager
from io import BytesIO
from pathlib import Path
from typing import BinaryIO, cast

import numpy as np

from rico.domain.control_state import PerturbationSplitOrder
from rico.identifiers import GeneCatalog, GeneIdentity
from rico.priors.process_prior_audit import (
    AssertionContext,
    AssertionOccurrence,
    AssertionParticipant,
    AssertionWitness,
    CausalSign,
    IdentifierNamespace,
    IdentifierResolver,
    MappingRecord,
    SourceFileExpectation,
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
from rico.stages.priors import process_prior_audit as audit_stages
from tests.stage_inputs import LocalInput


class StrictBinaryInput:
    """Require parsers to leave a declared input open for its owner to verify."""

    def __init__(self, payload: bytes) -> None:
        self.payload = payload

    @contextmanager
    def open(self) -> Iterator[BinaryIO]:
        stream = BytesIO(self.payload)
        try:
            yield stream
        finally:
            if stream.closed:
                raise AssertionError("parser closed the declared input stream")
            stream.close()

    def read_bytes(self) -> bytes:
        return self.payload


def _catalog() -> GeneCatalog:
    return GeneCatalog(
        genes=(
            GeneIdentity(
                hgnc_id="HGNC:1",
                symbol="A",
                ensembl_gene_id="ENSG00000000001",
                entrez_gene_id="1",
                biotype="protein_coding",
                aliases=("OLD_A",),
            ),
            GeneIdentity(
                hgnc_id="HGNC:2",
                symbol="B",
                ensembl_gene_id="ENSG00000000002",
                entrez_gene_id="2",
                biotype="protein_coding",
            ),
            GeneIdentity(
                hgnc_id="HGNC:3",
                symbol="C",
                ensembl_gene_id="ENSG00000000003",
                entrez_gene_id="3",
                biotype="protein_coding",
            ),
        )
    )


def _witness(locator: str = "row:1", record: bytes = b"record") -> AssertionWitness:
    return AssertionWitness(
        source_sha256="a" * 64,
        record_locator=locator,
        record_sha256=hashlib.sha256(record).hexdigest(),
    )


def _participants() -> tuple[AssertionParticipant, AssertionParticipant]:
    return (
        AssertionParticipant(
            role="source",
            raw_identifier="A",
            mapping_id="map:a",
            hgnc_id="HGNC:1",
        ),
        AssertionParticipant(
            role="target",
            raw_identifier="B",
            mapping_id="map:b",
            hgnc_id="HGNC:2",
        ),
    )


def _resolve(
    resolver: IdentifierResolver,
    mapping_id: str,
    raw_identifier: str,
    declared_namespace: IdentifierNamespace,
) -> MappingRecord:
    return resolver.resolve(
        mapping_id=mapping_id,
        source_id="source",
        source_release="v1",
        witness_id="row:1",
        endpoint_role="gene",
        raw_identifier=raw_identifier,
        declared_namespace=declared_namespace,
    )


def _dict(value: object) -> dict[str, object]:
    assert isinstance(value, dict)
    return cast(dict[str, object], value)


def test_source_verification_keeps_verified_mismatch_and_unavailable(
    tmp_path: Path,
) -> None:
    """Retain every expected payload instead of silently dropping failures."""
    exact = tmp_path / "exact.bin"
    exact.write_bytes(b"exact")
    changed = tmp_path / "changed.bin"
    changed.write_bytes(b"other")
    expected = (
        SourceFileExpectation(
            source_id="one",
            source_release="v1",
            input_name="exact",
            expected_sha256=hashlib.sha256(b"exact").hexdigest(),
            expected_bytes=5,
            locator="source://one",
            evidence_lineage="primary",
        ),
        SourceFileExpectation(
            source_id="two",
            source_release="v1",
            input_name="changed",
            expected_sha256="0" * 64,
            expected_bytes=5,
            locator="source://two",
            evidence_lineage="primary",
        ),
        SourceFileExpectation(
            source_id="three",
            source_release="v1",
            input_name="missing",
            expected_sha256="1" * 64,
            expected_bytes=1,
            locator="source://three",
            evidence_lineage="manifest_only",
        ),
    )

    result = verify_source_files(
        expected,
        {"exact": LocalInput(exact), "changed": LocalInput(changed)},
    )

    assert [row.input_name for row in result] == ["changed", "exact", "missing"]
    assert [row.status for row in result] == [
        "digest_mismatch",
        "verified",
        "unavailable",
    ]


def test_identifier_resolution_stays_within_declared_namespace() -> None:
    """Use stable IDs and reviewed aliases without cross-namespace fallback."""
    resolver = IdentifierResolver(
        _catalog(),
        uniprot_to_hgnc={
            "P1": {"HGNC:1"},
            "AMB": {"HGNC:1", "HGNC:2"},
        },
    )
    ensembl = _resolve(resolver, "m1", "ENSG00000000001.7", "ensembl")
    alias = _resolve(resolver, "m2", "old_a", "symbol")
    ambiguous = _resolve(resolver, "m3", "AMB", "uniprot")
    no_fallback = _resolve(resolver, "m4", "A", "ensembl")

    assert ensembl.candidate_hgnc_ids == ("HGNC:1",)
    assert ensembl.normalization_steps == ("strip_ensembl_version",)
    assert alias.resolution_route == "alias_symbol"
    assert alias.candidate_hgnc_ids == ("HGNC:1",)
    assert ambiguous.status == "ambiguous"
    assert ambiguous.candidate_hgnc_ids == ("HGNC:1", "HGNC:2")
    assert no_fallback.status == "unmapped"
    assert no_fallback.candidate_hgnc_ids == ()


def test_assertion_fingerprints_preserve_witnesses_and_relation_semantics() -> None:
    """Group identical records while keeping relation classes independent."""
    first = build_assertion(
        source_id="s1",
        source_release="v1",
        witness=_witness("row:1"),
        relation_class="genomic_binding",
        participants=_participants(),
        container_id=None,
        direction="directed",
        causal_sign="unknown",
    )
    repeated = build_assertion(
        source_id="s1",
        source_release="v1",
        witness=_witness("row:2"),
        relation_class="genomic_binding",
        participants=_participants(),
        container_id=None,
        direction="directed",
        causal_sign="unknown",
    )
    regulation = build_assertion(
        source_id="s2",
        source_release="v1",
        witness=_witness("row:3"),
        relation_class="transcriptional_regulation",
        participants=_participants(),
        container_id=None,
        direction="directed",
        causal_sign="unknown",
    )

    assert first.record_fingerprint == repeated.record_fingerprint
    assert first.occurrence_id != repeated.occurrence_id
    assert first.claim_fingerprint == repeated.claim_fingerprint
    assert first.claim_fingerprint != regulation.claim_fingerprint


def test_only_explicit_opposite_causal_signs_are_contradictions() -> None:
    """Exclude unknown causal sign and association polarity from contradictions."""
    def claim(sign: CausalSign, locator: str) -> AssertionOccurrence:
        return build_assertion(
            source_id=locator,
            source_release="v1",
            witness=_witness(locator),
            relation_class="transcriptional_regulation",
            participants=_participants(),
            container_id=None,
            direction="directed",
            causal_sign=sign,
            context=AssertionContext(organism="human"),
        )

    positive = claim("activation", "positive")
    negative = claim("inhibition", "negative")
    unknown = claim("unknown", "unknown")

    groups = contradiction_groups((positive, negative, unknown))

    assert groups == (
        tuple(sorted((positive.occurrence_id, negative.occurrence_id))),
    )


def test_nary_complex_membership_is_not_flattened() -> None:
    """Keep a complex as one n-ary membership assertion."""
    participants = tuple(
        AssertionParticipant(
            role="member",
            raw_identifier=f"G{i}",
            mapping_id=f"m{i}",
            hgnc_id=f"HGNC:{i}",
        )
        for i in range(1, 4)
    )
    assertion = build_assertion(
        source_id="complex_portal",
        source_release="2026",
        witness=_witness(),
        relation_class="complex_membership",
        participants=participants,
        container_id="CPX-1",
        direction="not_applicable",
        causal_sign="not_applicable",
    )

    assert assertion.topology == "nary"
    assert len(assertion.participants) == 3


def test_baseline_coverage_separates_supported_and_fallback() -> None:
    """Distinguish direct activity from compiler grouping and strict FIT peers."""
    graph = {
        "hgnc_ids": np.asarray([f"HGNC:{i}" for i in range(1, 7)]),
        "seed_query": np.asarray([0, 1, 2, 3, 4, 5]),
        "seed_node": np.asarray([0, 0, 0, 0, 0, 1]),
        "seed_value": np.ones(6, dtype=np.float32),
        "process_group": np.asarray([0, -1]),
    }

    coverage = baseline_process_coverage(
        graph,
        {"fit": 4, "tune": 1, "hold": 1},
        minimum_fit_peers=3,
    )
    splits = _dict(coverage["splits"])
    fit = _dict(splits["fit"])
    tune = _dict(splits["tune"])
    hold = _dict(splits["hold"])

    assert _dict(fit["direct_any"])["count"] == 4
    assert _dict(fit["strict_self_excluded_fit_peer_support"])["count"] == 4
    assert _dict(tune["direct_fit_supported"])["hgnc_ids"] == ["HGNC:5"]
    assert _dict(hold["direct_fallback_only"])["hgnc_ids"] == ["HGNC:6"]
    assert _dict(hold["strict_self_excluded_fit_peer_support"])["count"] == 0


def test_source_increment_and_overlap_arithmetic_does_not_double_count() -> None:
    """Report marginal, exclusive and union increments as distinct quantities."""
    result = source_coverage_summary(
        {"s1": {"HGNC:2", "HGNC:3"}, "s2": {"HGNC:3", "HGNC:4"}},
        {"HGNC:1"},
        {"fit": {"HGNC:1", "HGNC:2", "HGNC:3", "HGNC:4"}},
    )
    fit = _dict(_dict(result["splits"])["fit"])
    sources = _dict(fit["sources"])
    s1 = _dict(sources["s1"])
    s2 = _dict(sources["s2"])
    overlap = _dict(_dict(fit["pairwise_gene_overlap"])["s1|s2"])

    assert _dict(s1["raw_increment"])["count"] == 2
    assert _dict(s1["exclusive_increment"])["hgnc_ids"] == ["HGNC:2"]
    assert _dict(s2["exclusive_increment"])["hgnc_ids"] == ["HGNC:4"]
    assert _dict(fit["union_increment"])["count"] == 3
    assert _dict(overlap["intersection"])["hgnc_ids"] == ["HGNC:3"]
    assert overlap["jaccard"] == 1 / 3


def test_historical_jsonl_parsers_keep_sign_discipline(
    tmp_path: Path,
) -> None:
    """Treat eCLIP as unsigned binding and GO-CAM sign as activity semantics."""
    eclip_path = tmp_path / "eclip.jsonl.gz"
    with gzip.open(eclip_path, "wt", encoding="utf-8") as stream:
        stream.write(
            json.dumps(
                {
                    "source": "HGNC:1",
                    "target": "HGNC:2",
                    "unknown_expression_sign": True,
                    "witness": {"file": "ENCFF1"},
                }
            )
            + "\n"
        )
    gocam_path = tmp_path / "gocam.jsonl.gz"
    with gzip.open(gocam_path, "wt", encoding="utf-8") as stream:
        stream.write(
            json.dumps(
                {
                    "source": "GOCAM:A",
                    "target": "GOCAM:B",
                    "sign": -1,
                    "predicate": "RO:1",
                    "model": "model.ttl",
                }
            )
            + "\n"
        )

    eclip = read_eclip_assertions(
        eclip_path, source_release="2026", source_sha256="a" * 64
    )
    gocam = read_gocam_assertions(
        gocam_path, source_release="2026", source_sha256="b" * 64
    )

    assert eclip[0].relation_class == "genomic_binding"
    assert eclip[0].causal_sign == "unknown"
    assert eclip[0].mapping_status == "unique"
    assert gocam[0].relation_class == "molecular_activity"
    assert gocam[0].causal_sign == "inhibition"
    assert gocam[0].mapping_status == "unmapped"


def test_goa_preserves_not_qualifier_and_evidence(tmp_path: Path) -> None:
    """Keep negated GO annotations distinct from positive memberships."""
    source = tmp_path / "goa.gaf.gz"
    columns = [
        "UniProtKB",
        "P1",
        "A",
        "NOT|contributes_to",
        "GO:0001",
        "PMID:1",
        "IDA",
        "",
        "P",
        "name",
        "",
        "protein",
        "taxon:9606",
        "20261221",
        "UniProt",
        "",
        "",
    ]
    with gzip.open(source, "wt", encoding="utf-8") as stream:
        stream.write("!gaf-version: 2.2\n")
        stream.write("\t".join(columns) + "\n")

    assertions = read_goa_assertions(
        source,
        IdentifierResolver(_catalog()),
        source_release="2026-12-21",
        source_sha256="a" * 64,
    )

    assert len(assertions) == 1
    assert assertions[0].negated
    assert assertions[0].container_id == "GO:0001"
    assert assertions[0].evidence_codes == ("IDA", "NOT", "contributes_to")
    assert assertions[0].participants[0].hgnc_id == "HGNC:1"
    assert read_goa_assertions(
        source,
        IdentifierResolver(_catalog()),
        source_release="2026-12-21",
        source_sha256="a" * 64,
        eligible_hgnc_ids={"HGNC:2"},
    ) == ()


def test_epifactors_uses_csv_once_and_keeps_complex_membership() -> None:
    """Parse CSV inputs once without closing VIPER-owned binary streams."""
    sources: dict[str, StrictBinaryInput] = {}
    rows = {
        "main": "Id,HGNC_symbol,Function\n1,A,chromatin\n",
        "histones": "Id,HGNC_Symbol,Function\n1,B,histone\n",
        "lncrnas": (
            "Id,HGNC approved symbol,Function\n1,OLD_A,RNA binding\n"
        ),
        "complexes": "Id,Complex_name,Protein\n1,C1,\"A, B\"\n",
    }
    for name, payload in rows.items():
        sources[name] = StrictBinaryInput(payload.encode("utf-8"))

    assertions = read_epifactors_assertions(
        sources,
        IdentifierResolver(_catalog()),
        source_release="2.1",
        source_sha256={name: "a" * 64 for name in sources},
    )

    assert len(assertions) == 4
    complex_assertion = next(
        item for item in assertions if item.relation_class == "complex_membership"
    )
    assert complex_assertion.container_id == "epifactors:C1"
    assert {item.hgnc_id for item in complex_assertion.participants} == {
        "HGNC:1",
        "HGNC:2",
    }


def test_complex_portal_remains_one_nary_assertion(tmp_path: Path) -> None:
    """Avoid replacing one complex witness with synthetic pairwise edges."""
    source = tmp_path / "complex.tsv"
    header = [f"h{i}" for i in range(17)]
    row = ["CPX-1", "A|B|C", "", "9606", "", "", "", "", "", "", "", "", "", "", "", "", ""]
    source.write_text(
        "\t".join(header) + "\n" + "\t".join(row) + "\n",
        encoding="utf-8",
    )

    assertions = read_complex_portal_assertions(
        source,
        IdentifierResolver(_catalog()),
        source_release="2026",
        source_sha256="a" * 64,
    )

    assert len(assertions) == 1
    assert assertions[0].container_id == "CPX-1"
    assert assertions[0].topology == "nary"
    assert len(assertions[0].participants) == 3


def test_depmap_uses_association_polarity_without_causal_sign(
    tmp_path: Path,
) -> None:
    """Deduplicate symmetric edges and retain functional association semantics."""
    source = tmp_path / "depmap.npz"
    np.savez_compressed(
        source,
        hgnc_ids=np.asarray(["HGNC:1", "HGNC:2"]),
        relation_depmap=np.asarray([[0, 1], [1, 0]], dtype=np.int64),
        observed_mask=np.asarray([True, True]),
    )

    assertions = read_depmap_assertions(
        source,
        source_release="24Q4",
        source_sha256="a" * 64,
    )

    assert len(assertions) == 1
    assert assertions[0].relation_class == "coessentiality"
    assert assertions[0].association_polarity == "positive"
    assert assertions[0].causal_sign == "not_applicable"
    assert contradiction_groups(assertions) == ()


def test_partition_axis_resolves_reviewed_catalog_aliases() -> None:
    """Resolve legacy perturbation labels only through catalog-owned aliases."""
    partitions = PerturbationSplitOrder(
        fit=("OLD_A",),
        tune=("B",),
        hold=("C",),
    )

    assert audit_stages._partition_hgnc_axis(partitions, _catalog()) == (
        "HGNC:1",
        "HGNC:2",
        "HGNC:3",
    )


def test_out_of_catalog_identity_remains_raw_and_unresolved() -> None:
    """Exclude stale HGNC identities from coverage without dropping their witness."""
    assertion = build_assertion(
        source_id="depmap",
        source_release="24Q4",
        witness=_witness(),
        relation_class="coessentiality",
        participants=(
            AssertionParticipant(
                role="associated_gene",
                raw_identifier="HGNC:32207",
                mapping_id="depmap:stale",
                hgnc_id="HGNC:32207",
            ),
        ),
        container_id=None,
        direction="undirected",
        causal_sign="not_applicable",
        association_polarity="positive",
    )

    (restricted,) = audit_stages._restrict_to_catalog((assertion,), _catalog())

    assert restricted.participants[0].raw_identifier == "HGNC:32207"
    assert restricted.participants[0].hgnc_id is None
    assert restricted.mapping_status == "unmapped"


def test_canonical_serialization_is_order_independent_for_mappings() -> None:
    """Serialize equivalent mappings to byte-identical JSON."""
    left = {"b": [2, 1], "a": {"d": 4, "c": 3}}
    right = {"a": {"c": 3, "d": 4}, "b": [2, 1]}

    assert canonical_json_bytes(left) == canonical_json_bytes(right)
