import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from compile_process_interventions import PhysicalLoss, matched_permutation


class ProcessInterventionSemantics(unittest.TestCase):
    def test_required_subunit_and_alternative_are_distinct(self):
        records = {
            "required": {"refs": {"component": ["a", "b"]}},
            "alternative": {"refs": {"memberPhysicalEntity": ["a", "b", "unmapped"]}},
            "nested": {"refs": {"component": ["alternative", "c"]}},
        }
        loss = PhysicalLoss(
            records,
            {"a": ["HGNC:1"], "b": ["HGNC:2"], "c": ["HGNC:3"]},
            ["HGNC:1", "HGNC:2", "HGNC:3"],
        )
        self.assertEqual(loss("required")["HGNC:1"], 1.0)
        self.assertAlmostEqual(loss("alternative")["HGNC:1"], 1.0 / 3.0)
        self.assertEqual(loss("nested")["HGNC:3"], 1.0)
        self.assertAlmostEqual(loss("nested")["HGNC:1"], 1.0 / 3.0)

    def test_profile_null_preserves_role_coverage_without_column_relabeling(self):
        values = np.array(
            [[1, 0, 1], [0, 1, 1], [0.5, 0.5, 1], [0, 0, 0]], dtype=np.float32
        )
        channels = np.array([0, 0, 1])
        permutation = matched_permutation(values, channels, np.array(["fit"] * 4))
        self.assertEqual(permutation[-1], 3)
        self.assertTrue(np.all(permutation[:3] != np.arange(3)))
        for c in range(2):
            np.testing.assert_array_equal(
                values[:, channels == c].any(1),
                values[permutation][:, channels == c].any(1),
            )


if __name__ == "__main__":
    unittest.main()
