"""Synthetic tests for strict eligibility, role reversal, collapse, control leads and R."""
from pathlib import Path
import math
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.phase3c import audit as v
from experiments.phase3d import arms as a, design as d, margins as g, outcomes as o, routing as t
from experiments.phase3d.test_measure import fake, perfect


class Analysis(unittest.TestCase):
    def test_denominators(self):
        chosen = dict(K="lookup.word", N="legacy.name", F="legacy.letter")
        confirmed = [perfect(x) for x in d.schedule(chosen, fake)]
        records = []
        first, second = [x["layout"] for x in d.layouts(("XY", "PQ"))][:2]
        for c in confirmed:
            spec = c["spec"]
            replies = []
            for arm in a.ARMS:
                for i in range(2):
                    exchange = arm in ("both", "band4", "role_4", "role", "tag")
                    if arm == "band8" and i == 0:
                        exchange = True
                    answer = c["replies"][i ^ int(exchange)].copy()
                    if arm == "key4" and spec["route"] == "F":
                        # Set both fixed names to clock. H maps to clock in the second presentation.
                        answer["output"] = "HJ"[1-spec["order"]]
                    if (arm == "base" and spec["layout"] == first and
                            spec["route"] == "N" and i == 0):
                        answer["ties"] = [1, 2]
                    replies.append(answer | dict(arm=arm, base=i))
            records.append(dict(spec=spec | dict(arms=list(a.ARMS)), replies=replies))
            if spec["layout"] == second and spec["route"] == "K":
                c["replies"][1]["stopped"] = False
        tables, report = o.evaluate_all(records, confirmed, True)
        counts = {(x["arm"], x["endpoint"]): x for x in tables["counts"]}
        row = counts["band4", "joint"]
        self.assertEqual((row["n"], row["eligible"], row["hit"], row["raw"]), (32, 30, 30, 32))
        self.assertEqual((row["eligible_sides"], row["hit_sides"]), (62, 62))
        self.assertEqual(counts["band8", "joint"]["one_of_two"], 30)
        self.assertEqual(counts["band8", "joint"]["hit"], 0)
        self.assertEqual(counts["role", "kind"]["hit"], 31)
        self.assertEqual(counts["role", "name"]["hit"], 31)
        self.assertEqual(counts["key4", "F"]["kept"], 0)
        self.assertEqual(counts["base", "sum"]["hit"], 32)
        self.assertEqual(counts["base", "joint"]["hit"], 0)
        self.assertTrue(report["decisions"]["band4"]["preferential"])
        self.assertTrue(report["decisions"]["role_4"]["passed"])
        self.assertEqual(report["decisions"]["role"]["first_failed"], "controls")
        for r in tables["counts"]:
            r["routed"] = False
        self.assertEqual(o.judgment(tables["counts"])["band4"]["first_failed"], "reconstruction")
        t0, = [x for x in tables["patterns"] if x["arm"] == "key4" and
               x["route"] == "F" and x["pool"] == "all"]
        self.assertEqual(t0["same_source"], 32)
        self.assertEqual(t0["same_destination"], 32)
        with tempfile.TemporaryDirectory() as work:
            v.write(Path(work), tables, report)

    def test_gaps(self):
        # Both noun forms receive probability. Letter assignment varies with order.
        r = dict(choice_p=dict(fish=.1, Fish=.2, clock=.2, Clock=.4, H=.2, J=.4, X=.1, Y=.3))
        spec = dict(route="K", form="free", order=0, probe="self", alphabet="XY", selected="YX")
        def gap(i=0, **changes):
            return g.readout(spec | changes, r | dict(base=i))[0]
        self.assertAlmostEqual(gap(), math.log(2))
        self.assertAlmostEqual(gap(1), -math.log(2))
        self.assertAlmostEqual(gap(probe="other"), -math.log(2))
        self.assertAlmostEqual(gap(form="letter", order=1), -math.log(2))
        self.assertAlmostEqual(gap(route="F", probe="first"), math.log(2))
        self.assertAlmostEqual(gap(1, route="F", probe="second"), -math.log(2))
        self.assertAlmostEqual(gap(route="N", form="name"), -math.log(3))
        self.assertAlmostEqual(gap(route="L", form="list", probe="list_name", order=1), math.log(3))
        self.assertAlmostEqual(gap(route="L", form="list", probe="list_kind", order=1), -math.log(2))
        self.assertIsNone(gap(route="P"))
        self.assertIsNone(gap(route="A"))

    def test_separation_and_bias(self):
        def pair(x, y):
            rows = [dict(layout="PQ/labeled/0/0/shared", order=1, arm="role", source="fish",
                         tag="P", route="F", probe=k, current=q, start=3, shift=q-3, accurate=q > 0)
                    for k, q in zip(d.FACTS, [-x, y])]
            item, = g.referents(rows)
            return item
        fixed = pair(-3, 3)
        common = pair(1, 7)
        inverted = pair(7, 1)
        self.assertEqual((fixed["bias"], fixed["separation"]), (0, 3))
        self.assertEqual((common["bias"], common["separation_change"]), (4, 0))
        self.assertFalse(common["both_correct"])
        self.assertEqual((inverted["bias"], inverted["separation"]), (4, -3))

    def test_distance_checks(self):
        # Synthetic norm of 1 in S, norm of 2 in T on every projection.
        spec = dict(layout="a", key="b")
        audit = dict(natural_sha="a"*64, natural=[[[1, 1, 1], [2, 2, 4]]]*64,
                     applied={}, tail_by_band={})
        for arm in a.ARMS:
            masks = [a.sites(arm, j//2, "kv"[j%2]) for j in range(64)]
            distance = [math.sqrt(sum(m[i] not in ("free", "keep") for m in masks))*(1+i)
                        for i in range(2)]
            audit["applied"][arm] = [[x, x] for x in distance]
            audit["tail_by_band"][arm] = [
                [2*math.sqrt(sum(m[1] not in ("free", "keep") for m in masks[j:j+8]))]*2
                for j in range(0, 64, 8)]
        ref = [[1, 2]]*64
        data = dict(spec=spec, audit=audit)
        self.assertEqual(len(list(t.geometry(data, ref))), 40)
        audit["applied"]["pin4"][0][1] = 0.1
        with self.assertRaises(AssertionError):
            list(t.geometry(data, ref))


if __name__ == "__main__":
    unittest.main()
