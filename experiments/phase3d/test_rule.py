"""An unmeasured intervention never becomes a positive hit via an optimistic bound."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.phase3d import arms as a, design as d, rule


class Bounds(unittest.TestCase):
    def test_partial(self):
        rows = [x | dict(rule_joint=x["alphabet"] == "XY") for x in d.layouts(("XY", "PQ"))]
        layouts = [x | dict(arm=arm, name_hit=arm != "sham", joint_hit=(
                           x["rule_joint"] and arm != "sham" and x["phrase"] == "called"))
                   for x in rows for arm in a.ARMS]
        intervals = list(rule.intervals(rows, layouts))
        bounds = {x["arm"]: x for x in rule.limits(intervals)}
        self.assertEqual((bounds["band4"]["lower"], bounds["band4"]["upper"]), (8, 16))
        self.assertEqual((bounds["sham"]["lower"], bounds["sham"]["upper"]), (0, 0))
        self.assertEqual(bounds["band4"]["main"], 8)
        self.assertFalse(bounds["band4"]["ceiling_meets_coverage"])
        with self.assertRaises(AssertionError):
            list(rule.intervals(rows, layouts + layouts[:1]))


if __name__ == "__main__":
    unittest.main()
