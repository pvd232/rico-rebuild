"""Scientific semantics that must survive source compilation."""

import importlib.util
import io
import unittest
from pathlib import Path

SPEC = importlib.util.spec_from_file_location(
    "process_builder",
    Path(__file__).parents[1] / "tools/build_process_activity_graph.py",
)
builder = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(builder)


class ProcessActivitySemantics(unittest.TestCase):
    def test_complex_and_alternative_set_remain_distinct(self):
        xml = b"""<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"
        xmlns:bp="http://www.biopax.org/release/biopax-level3.owl#">
        <bp:Complex rdf:ID="C"><bp:component rdf:resource="#A"/>
          <bp:component rdf:resource="#S"/><bp:componentStoichiometry rdf:resource="#N"/></bp:Complex>
        <bp:Protein rdf:ID="S"><bp:memberPhysicalEntity rdf:resource="#B"/>
          <bp:memberPhysicalEntity rdf:resource="#D"/></bp:Protein>
        <bp:Stoichiometry rdf:ID="N"><bp:physicalEntity rdf:resource="#A"/>
          <bp:stoichiometricCoefficient>2</bp:stoichiometricCoefficient></bp:Stoichiometry>
        </rdf:RDF>"""
        r = builder.parse_biopax(io.BytesIO(xml))
        self.assertEqual(r["C"]["refs"]["component"], ["A", "S"])
        self.assertNotIn("component", r["S"]["refs"])
        self.assertEqual(r["S"]["refs"]["memberPhysicalEntity"], ["B", "D"])
        self.assertEqual(r["N"]["values"]["stoichiometricCoefficient"], ["2"])

    def test_reverse_conversion_is_not_silently_flipped(self):
        row = {
            "refs": {"left": ["A"], "right": ["B"]},
            "values": {"conversionDirection": ["RIGHT-TO-LEFT"]},
        }
        self.assertEqual(builder.reaction_sides(row), (["B"], ["A"], False))
        row["values"]["conversionDirection"] = ["REVERSIBLE"]
        self.assertEqual(builder.reaction_sides(row), (["A"], ["B"], True))

    def test_unknown_sign_is_masked_and_inhibition_preserved(self):
        self.assertEqual(builder.control_sign({"values": {}}), (0, False))
        self.assertEqual(
            builder.control_sign({"values": {"controlType": ["INHIBITION"]}}),
            (-1, True),
        )

    def test_fit_support_excludes_self_and_withheld_identities(self):
        members = {"fit1", "fit2", "fit3", "tune", "hold"}
        self.assertEqual(
            builder.fit_support(members, {"fit1", "fit2", "fit3"}, "fit1"),
            ["fit2", "fit3"],
        )
        self.assertEqual(builder.fit_support({"hold"}, {"fit1", "fit2"}, "hold"), [])

    def test_pathway_closure_handles_shared_events_and_cycles(self):
        rows = {
            "a": {"refs": {"pathwayComponent": ["b", "c"]}},
            "b": {"refs": {"pathwayComponent": ["a", "c"]}},
            "c": {"refs": {}},
        }
        self.assertEqual(
            builder.closure(rows, "a", "pathwayComponent"), {"a", "b", "c"}
        )


if __name__ == "__main__":
    unittest.main()
