"""Check that the compact process artifact preserves MIL's direct pooled readout."""

import gzip
import io
from pathlib import Path

import numpy as np
import pytest
import torch

from rico.domain.mil.programs import ProcessProgramEncoder
from rico.priors.process_exposures import _read_mitocarta, corum_memberships
from tests.stage_inputs import LocalInput


def test_compact_process_states_preserve_direct_readout():
    """Unconsumed gene and stress states leave seeded process pooling unchanged."""
    full = {
        "state_ids": np.array(["G:1", "P:1", "P:2", "G:2", "P:3", "STRESS:1"]),
        "process_ids": np.array(["P:1", "P:2", "P:3"]),
        "process_group": np.array([-1, 0, 0, -1, -1, -1]),
        "hgnc_ids": np.array(["HGNC:1", "HGNC:2"]),
        "seed_query": np.array([0, 0, 1]),
        "seed_node": np.array([1, 4, 2]),
        "seed_role": np.array([0, 5, 1]),
        "seed_value": np.array([1.0, 0.5, 1.0], dtype=np.float32),
    }
    compact = {
        **full,
        "state_ids": full["process_ids"],
        "process_group": np.array([0, 0, -1]),
        "seed_node": np.array([0, 2, 1]),
    }
    basis = torch.eye(4)
    original = ProcessProgramEncoder(full, basis, rank=2)
    rebuilt = ProcessProgramEncoder(compact, basis, rank=2)
    queries = torch.arange(2)
    torch.testing.assert_close(
        original.activities(queries), rebuilt.activities(queries), rtol=0, atol=0
    )


def test_corum_nested_membership_excludes_ambiguous_accessions(tmp_path: Path):
    """Nested protein references retain unique human genes and exclude ambiguous IDs."""
    source = tmp_path / "corum.xml.gz"
    xml = b"""<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"
        xmlns:bp="http://www.biopax.org/release/biopax-level3.owl#">
      <bp:Complex rdf:ID="C"><bp:component rdf:resource="#A"/>
        <bp:component rdf:resource="#Nested"/></bp:Complex>
      <bp:Complex rdf:ID="Nested"><bp:component rdf:resource="#B"/>
        <bp:component rdf:resource="#D"/></bp:Complex>
      <bp:Protein rdf:ID="A"><bp:name>P12345</bp:name></bp:Protein>
      <bp:Protein rdf:ID="B"><bp:name>Q12345</bp:name></bp:Protein>
      <bp:Protein rdf:ID="D"><bp:name>O12345</bp:name></bp:Protein>
    </rdf:RDF>"""
    with gzip.open(source, "wb") as stream:
        stream.write(xml)
    memberships = corum_memberships(
        LocalInput(source),
        {
            "P12345": {"HGNC:1"},
            "Q12345": {"HGNC:2"},
            "O12345": {"HGNC:3", "HGNC:4"},
        },
        {"HGNC:1", "HGNC:2"},
    )
    assert memberships == {"C": {"HGNC:1", "HGNC:2"}}
    assert (
        corum_memberships(
            source,
            {"P12345": {"HGNC:1"}, "Q12345": {"HGNC:2"}},
            {"HGNC:1"},
        )
        == {}
    )


def test_mitocarta_returns_stream_to_verifier():
    """The caller can reread the source after either parsing or a decode error."""
    payload = b'group\t"gene\talias"\r\n'
    with io.BytesIO(payload) as raw:
        assert _read_mitocarta(raw) == [["group", "gene\talias"]]
        raw.seek(0)
        assert raw.read() == payload
    with io.BytesIO(b"\xff") as malformed:
        with pytest.raises(UnicodeDecodeError):
            _read_mitocarta(malformed)
        malformed.seek(0)
        assert malformed.read() == b"\xff"
