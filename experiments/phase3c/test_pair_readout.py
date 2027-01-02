"""Paired classification without readout-specific tuning."""
import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.phase3c import binding as b, pair_readout as p


class ReadoutTests(unittest.TestCase):
    def test_external_mean_never_sees_the_current_family(self):
        items = [[float(i+1), 0.] for i in range(16)]
        items[2] = [-1.e6, 3.]
        fit = list(p.cross_fit(items))
        self.assertEqual(len(fit), 16)
        for i in range(4):
            self.assertEqual(fit[i][1], 10.5)
            self.assertEqual(fit[i][2], items[i][0]*10.5)
        for i in range(4, 16):
            self.assertLess(fit[i][2], 0.)

    def test_zero_and_disagreeing_signs(self):
        pair = next(b.layouts(False))
        for x in (0., None):
            row = p.decide(pair, [(0., x)]*17)
            self.assertEqual(row["status"], "tie")
            self.assertFalse(row["correct"])
        mixed = p.decide(pair, [(1., 1.)]*16+[(-0.2, -0.5)])
        self.assertEqual(mixed["status"], "mixed")
        self.assertIsNone(mixed["prediction"])
        small = p.decide(pair, [(1., 1.)]*16+[(1.e-6, 1.e-6)])
        self.assertTrue(small["correct"])
        self.assertFalse(small["above_band"])

    def test_recover_tag_without_using_mention_as_truth(self):
        pairs = list(b.layouts(False))
        results = []
        for pair in pairs:
            row = p.decide(pair, [(5., 0.1)]*17)
            self.assertEqual(row["prediction"], pair["selectors"][0])
            self.assertTrue(row["above_band"])
            self.assertEqual(p.decide(pair, [(-5., -0.1)])["prediction"], pair["selectors"][1])
            results.append(row)
        self.assertEqual(sum(r["first_mention"] for r in results), 8)
        self.assertEqual(sum(r["first_tag"] for r in results), 8)

    def test_nuisance_rules_reach_half(self):
        for factor in ("tag", "mention"):
            scores = []
            for pair in b.layouts(False):
                # If only the indicated reference is preferred, the other
                # is chosen whenever the role happens to be reversed.
                tag = 0 if factor == "tag" else pair["reverse"]
                sign = 1. if pair["tags"][tag] == pair["selectors"][0] else -1.
                out = p.decide(pair, [(sign, sign)])
                self.assertEqual(out["prediction"], pair["tags"][tag])
                scores.append(out["correct"])
            self.assertEqual(sum(scores), 8)

    def test_pooled_dot_and_norm(self):
        obs = [[(0., 0., 0.), (0., 0., 0.)] for _ in range(64)]
        obs[7][0] = (2., 3., 6.)
        obs[8][1] = (3., 4., -12.)
        rows = p.pool(obs)
        self.assertEqual(rows["00-03", "v", "selector"], (6., 1.))
        self.assertEqual(rows["00-03", "k", "selector"], (0., None))
        self.assertEqual(rows["04-07", "k", "both"], (-12., -1.))
        self.assertAlmostEqual(rows["all", "both", "both"][1], -6/(math.sqrt(13)*5))


if __name__ == "__main__":
    unittest.main()
