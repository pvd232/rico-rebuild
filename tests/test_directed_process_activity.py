import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from compile_directed_process_graph import directed_sides, refine_groups, rewire


class DirectedCompilerTests(unittest.TestCase):
    def test_direction_and_ambiguous_reversible(self):
        row = {
            "refs": {"left": ["a"], "right": ["b"]},
            "values": {"conversionDirection": ["RIGHT-TO-LEFT"]},
        }
        self.assertEqual(directed_sides(row), (["b"], ["a"]))
        row["values"]["conversionDirection"] = ["REVERSIBLE"]
        self.assertEqual(directed_sides(row), ([], []))

    def test_sharing_respects_incoming_direction_and_type(self):
        columns = [[(0, 0, 1.0)], [], [], [], []]
        group = refine_groups(
            columns,
            np.array([0, 0, 0, 1]),
            np.array([1, 2, 3, 4]),
            np.array([1, 1, 3, 1]),
            ["reaction"] * 5,
        )
        self.assertEqual(group[1], group[2])
        self.assertNotEqual(group[1], group[3])
        self.assertNotEqual(group[1], group[4])

    def test_rewire_preserves_typed_degrees(self):
        src = np.arange(12)
        dst = np.roll(src, 1)
        rel = np.zeros(12, np.int64)
        shuffled, receipt = rewire(
            src, dst, rel, [("Protein", ())] * 12, np.ones(12, bool)
        )
        np.testing.assert_array_equal(np.bincount(dst), np.bincount(shuffled))
        self.assertFalse(np.any(src == shuffled))
        self.assertGreater(receipt["changed_edges"], 0)


if __name__ == "__main__":
    unittest.main()
