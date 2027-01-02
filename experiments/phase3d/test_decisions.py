"""Exercise calibration ties, local vs broad eligibility, complementary edits and denials."""
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.phase3d import arms as a, design as d, measure as m, score as s
from experiments.phase3d.test_measure import fake, perfect


class Decision(unittest.TestCase):
    def setUp(self):
        self.layouts = [dict(x, arm="base", **{k+"_correct": False for k in s.ENDPOINTS})
                        for x in d.layouts(("XY", "PQ"))]

    def test_select_and_gate(self):
        train = [perfect(x) for x in d.schedule(None, fake)]
        tables, chosen = m.tables_for(train, True)
        pick = m.select(tables, chosen, {"test": 1})
        self.assertEqual(len(pick["winners"]), 3)
        self.assertEqual(len(tables["matched"]), 90)  # (18 + 18 + 9) comparisons x two probes
        self.assertTrue(all(x["both"] == x["n"] == 32 for x in tables["matched"]))
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)/"selection.json"
            m.write_json(path, pick)
            m.write_json(path, pick)
            with self.assertRaises(AssertionError):
                m.write_json(path, pick | dict(d1={}))
        data = [perfect(x) for x in d.schedule(chosen, fake)]
        table, _ = m.tables_for(data, False)
        result = m.decide(table["layouts"])
        self.assertTrue(result["proceed"])
        self.assertTrue(all(item["broad"] for item in result["endpoints"].values()))
        self.assertEqual(result["eligible"], ["joint", "kind", "name"])
        for x in data:
            if x["spec"]["route"] == "K":
                x["replies"][1]["stopped"] = False
        after, _ = m.tables_for(data, False)
        self.assertEqual(m.decide(after["layouts"])["eligible"], ["name"])

    def test_minima(self):
        rows = self.layouts
        self.assertFalse(m.broad(rows[:24]))  # fails PQ slice
        self.assertTrue(m.broad([x for i, x in enumerate(rows) if i % 8 not in (0, 7)]))
        self.assertFalse(m.broad([x for i, x in enumerate(rows) if i % 8 not in (0, 7)][1:]))

    def test_eligibility(self):
        for x in self.layouts:
            x["list_correct"] = True
            if x["frame"] == "native":
                x["name_correct"] = True
        self.assertFalse(m.decide(self.layouts)["proceed"])
        for x in self.layouts[:8]:
            x["kind_correct"] = True
        result = m.decide(self.layouts)
        self.assertTrue(result["proceed"])
        self.assertEqual(result["eligible"], ["kind"])
        self.assertEqual(result["endpoints"]["kind"]["full_cells"], ["XY/called"])
        self.assertFalse(result["endpoints"]["kind"]["broad"])
        for x in self.layouts:
            x["kind_correct"] = x["alphabet"] == "PQ" and x["reverse"] == 0
        result = m.decide(self.layouts)
        self.assertEqual(result["eligible"], ["kind"])
        self.assertEqual(result["endpoints"]["kind"]["full_cells"], [])
        self.assertTrue(result["endpoints"]["kind"]["spans"])
        with self.assertRaises(AssertionError):
            m.decide(self.layouts[1:]+[self.layouts[1]])

    def test_masks(self):
        self.assertEqual(len(a.ARMS)*2*608, 48640)
        for side in "kv":
            for j in range(32):
                active = 4 <= j <= 7
                sw = "exchange" if active else "keep"
                source = lambda arm: a.sites(arm, j, side)
                self.assertEqual(source("band4"), (sw, "free"))
                self.assertEqual(source("pin4"), (sw, "keep"))
                self.assertEqual(source("tail4"), ("keep", sw))
                self.assertEqual(source("both4"), (sw, sw))
                self.assertEqual(source("role_S"), ("role", "free"))
                self.assertEqual(source("key4"), (sw if side == "k" else "keep", "free"))
                self.assertEqual(source("value4"), (sw if side == "v" else "keep", "free"))
                for arm, local in zip(a.SIGNED, a.LOCAL):
                    self.assertEqual(source(arm), (arm, arm))
                    self.assertEqual(source(local), (arm if active else "keep", "free"))
                for arm in a.LATE:
                    self.assertEqual(source(arm), ("exchange" if j >= int(arm[4:]) else "keep", "free"))
                self.assertEqual(sum(source(arm)[0] == "exchange" for arm in a.BANDS), 1)
                for k, l, invert in a.CHECKS[2:]:
                    self.assertTrue(invert)
                    flip = {"exchange": "keep", "keep": "exchange", "free": "free"}
                    self.assertEqual(tuple(flip[x] for x in source(k)), source(l))


if __name__ == "__main__":
    unittest.main()
