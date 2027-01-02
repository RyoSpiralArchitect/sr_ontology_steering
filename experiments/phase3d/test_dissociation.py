"""What separates a preserved pair from a common answer or an unresolved reply?"""
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.phase3c import audit as v
from experiments.phase3d import design as d, dissociation as ds, rule
from experiments.phase3d.compact import masks as m, results
from experiments.phase3d.test_measure import fake, perfect


def simulate(spec):
    ref = perfect(spec)
    result = []
    for arm in spec["arms"]:
        swap = arm in ("both", "from8", "mid4") or (
            arm == "band8" and spec["route"] == "K" or arm == "from12" and spec["route"] == "N")
        for i in range(2):
            row = ref["replies"][i ^ int(swap)] | dict(arm=arm, base=i)
            if (arm == "from12" and spec["route"] == "K" and spec["probe"] == "other"
                    and spec["layout"] == m.FIRST and i == 1):
                row.update(output="clock")
            result.append(row)
    return dict(spec=spec, replies=result)


class Dissociation(unittest.TestCase):
    def test_both_panels(self):
        chosen = dict(K="partner.free", N="legacy.name", F="legacy.word")
        base = [perfect(s) for s in d.schedule(chosen, fake)]
        twin = [perfect(s) for s in d.schedule(chosen | dict(K="partner.word"), fake) if s["route"] == "K"]
        reference = results.prepared(base, twin)
        first = [simulate(x) for x, in m.schedule(chosen, fake, "d4a")]
        second = [simulate(x) for x, in m.schedule(chosen, fake, "d4b")]
        earlier = [simulate(x) for x in d.schedule(chosen, fake, m.COMMON + m.PREVIOUS)]
        prior = ds.evaluate(ds.raw_units(earlier), ds.raw_units(base))
        addendum, wide = results.build(first, [x for x in earlier if m.keep(x["spec"], "d4b")],
                                       reference, True)
        fresh, compact = results.build(first, second, reference, False)
        self.assertEqual(wide["from8"]["joint"]["hits"], 32)
        self.assertEqual(wide["from12"]["name"]["hits"], 32)
        self.assertEqual(wide["from12"]["joint"]["hits"], 0)
        self.assertEqual(compact["mid8"]["joint"]["hits"], 0)
        self.assertEqual(compact["mid4"]["joint"]["hits"], 32)
        for group in (prior, addendum):
            counts = {(x["part"], x["source"]): x for x in group["transitions"] if x["start"] == 8}
            self.assertEqual(counts["first", "sources"]["exact"], 1)
            self.assertEqual(counts["first", "sources"]["any_name_gap"], 2)
            self.assertEqual(counts["first", "both_directions"]["exact"], 0)
            self.assertEqual(counts["remaining", "both_directions"]["exact"], 31)
            self.assertEqual(counts["remaining", "both_directions"]["double"], 31)
        pre = [x | dict(rule_joint=True) for x in d.layouts(("XY", "PQ"))]
        limits = list(rule.intervals(pre, prior["pairs"]))
        cases = results.ceilings(addendum, limits)
        self.assertTrue(all(x["observed_hit"] for x in cases if x["arm"] == "from8"))
        self.assertEqual(sum(r["was_unknown_possible"] for r in cases if r["arm"] == "from12"), 16)
        with tempfile.TemporaryDirectory() as work:
            for n, result in enumerate((fresh, addendum, prior)):
                v.write(Path(work)/str(n), result, {})


if __name__ == "__main__":
    unittest.main()
