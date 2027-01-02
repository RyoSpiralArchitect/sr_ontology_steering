"""Direct small-vocabulary checks for the supplementary KL contrast."""
import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.phase3c import distributions as d, binding as b

F, C = (0.8, 0.1, 0.1), (0.05, 0.25, 0.7)


def kl(p, q):
    return math.fsum(x*math.log(x/y) for x, y in zip(p, q))


def columns(u, v):
    return ((kl(F, u), kl(C, u)), (kl(C, v), kl(F, v)))


def move(p):
    z = [x*y for x, y in zip(p, (2, 0.4, 8))]
    return tuple(x/sum(z) for x in z)


class DistributionTests(unittest.TestCase):
    def score(self, u, v):
        row = d.contrast(columns(F, C), columns(u, v))
        direct = sum((x-y)*math.log(j/i) for x, y, i, j in zip(F, C, u, v))
        self.assertAlmostEqual(row["S"], direct)
        return row

    def test_endpoints(self):
        base, swapped = self.score(F, C), self.score(C, F)
        self.assertAlmostEqual(base["S"], -base["natural_J"])
        self.assertAlmostEqual(swapped["S"], swapped["natural_J"])
        self.assertTrue(swapped["both_conditions"])
        self.assertFalse(base["both_conditions"])

    def test_collapse_can_bring_both_closer(self):
        mean = tuple((x+y)/2 for x, y in zip(F, C))
        shared = self.score(mean, mean)
        self.assertTrue(shared["both_closer"])
        self.assertFalse(shared["reversed"])
        self.assertAlmostEqual(shared["S"], 0)

    def test_common_additive_logit_edit(self):
        shifted = self.score(move(C), move(F))
        swapped = self.score(C, F)
        self.assertAlmostEqual(shifted["S"], swapped["S"])
        self.assertGreater(shifted["crossed"], swapped["crossed"])

    def test_both_orders_required(self):
        good = dict(probe="part", order=0, **self.score(C, F))
        bad = dict(probe="part", order=1, **self.score(F, C))
        with self.assertRaises(AssertionError):
            d.average([good])
        with self.assertRaises(AssertionError):
            d.average([good, good])
        self.assertFalse(d.average([good, bad])["both_conditions"])

    def test_complements_and_invalid_receipt(self):
        rows = []
        for arm in b.ARMS:
            u, v = {"both": (C, F), "selector": (move(C), F),
                    "tail": (F, move(C))}.get(arm, (F, C))
            for i, (own, opposite) in enumerate(columns(u, v)):
                rows.append(dict(arm=arm, base=i, kl_from_self=own, kl_from_other=opposite))
        record = dict(spec=dict(key="k", layout="X", tags="PQ", probe="sum", order=0), replies=rows)
        a = {x["arm"]: x for x in d.comparisons(record)}
        self.assertAlmostEqual(a["selector"]["S"], -a["tail"]["S"])
        next(x for x in rows if x["arm"] == "tail")["kl_from_other"] += 0.001
        with self.assertRaises(AssertionError):
            list(d.comparisons(record))


if __name__ == "__main__":
    unittest.main()
