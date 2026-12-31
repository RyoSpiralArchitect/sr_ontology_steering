"""An output set may be constant even though the four margins separate."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.phase3d import order as o


class Order(unittest.TestCase):
    def group(self, signs=1, shift=6):
        return [dict(source=x, probe=y, expects_fish=x == y, mass=1.0, fish_mass=0.5,
                     capital=shift+signs*(1 if x == y else -1), gap=shift+signs*(1 if x == y else -1))
                for x in range(2) for y in range(2)]

    def test_constant_winner(self):
        result = o.compare(self.group())
        self.assertTrue(result["ordered"])
        self.assertGreater(result["clock_ceiling"], 0)
        self.assertEqual(result["contrast"], 1)
        self.assertEqual(result["mean"], 6)
        self.assertEqual(o.compare(self.group(shift=-4))["separation"], result["separation"])
        self.assertEqual(o.compare(self.group(signs=-1))["reverse"], result["separation"])
        self.assertFalse(o.compare(self.group(signs=0))["ordered"])

    def test_reversal_requires_both_baselines(self):
        first = []
        for stage, arm in (("d2", "base"), ("d3", "base"), ("d3", "band4")):
            for route in ("K", "N"):
                for i in range(2):
                    first.append(dict(stage=stage, layout="A", arm=arm, route=route, order=i,
                                      ordered=arm == "base", flipped=arm == "band4"))
        layouts = [dict(layout="A", arm="band4", F_hit=True, sum_hit=True, joint_hit=False)]
        result, = o.changes(first, layouts)
        self.assertTrue(result["ordered_plus_facts"])
        self.assertFalse(result["joint_generated"])
        first[0]["ordered"] = False
        result, = o.changes(first, layouts)
        self.assertFalse(result["ordered_plus_facts"])
        self.assertTrue(result["name_plus_facts"])
        layouts[0]["F_hit"] = False
        result, = o.changes(first, layouts)
        self.assertFalse(result["name_plus_facts"])


if __name__ == "__main__":
    unittest.main()
