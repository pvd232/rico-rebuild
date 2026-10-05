"""Observe source-specific sign selection and conflicting regulatory claims."""

from rico.priors.curated_regulation import (
    RegulatoryEvidence,
    select_curated_regulatory_edges,
)


def test_curated_regulation_preserves_unsigned_support_and_sign_conflicts():
    """Confidence C stays unsigned; reviewed CollecTRI signs require two resources."""
    dorothea = (
        RegulatoryEvidence("TF", "A", 1, "dorothea_omnipath", dorothea_levels=("A",)),
        RegulatoryEvidence("TF", "B", 1, "dorothea_omnipath", dorothea_levels=("C",)),
    )
    collectri = (
        RegulatoryEvidence("TF", "A", -1, "collectri", ("SIGNOR", "other")),
        RegulatoryEvidence("TF", "C", 1, "collectri", ("SIGNOR",)),
        RegulatoryEvidence("TF", "D", 1, "collectri", ("unreviewed", "other")),
    )
    edges = select_curated_regulatory_edges(dorothea, collectri)
    assert {(e.source_gene, e.target_gene) for e in edges.unsigned_edges} == {
        ("TF", "A"),
        ("TF", "B"),
        ("TF", "C"),
        ("TF", "D"),
    }
    assert {(e.source_gene, e.target_gene, e.sign) for e in edges.signed_edges} == {
        ("TF", "A", 1),
        ("TF", "A", -1),
    }
