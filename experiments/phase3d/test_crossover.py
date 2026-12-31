"""A crossover has to hold in each alphabet, even if the pooled contrast is positive."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.phase3d import crossover as x, design as d


class Crossover(unittest.TestCase):
    def test_strict(self):
        items = []
        for l in d.layouts(("XY", "PQ")):
            for source in d.ROLES:
                for probe in d.DUAL:
                    for form in ("free", "word"):
                        predicted = (form == "free") == (l["phrase"] == "called")
                        hit = probe == "self" or predicted
                        items.append(dict(**l, route="K", method="partner."+form, source=source,
                                          probe=probe, correct=hit, verdict="correct" if hit else "wrong"))
        tables, res = x.analyze(items)
        self.assertEqual(len(tables["matched"]), 128)
        self.assertEqual(res["complete"], dict(free=16, word=16, rule=32))
        self.assertTrue(res["all_strict"])
        self.assertEqual(res["contrast"], dict(XY=32, PQ=32))
        for item in items:
            if item["alphabet"] == "XY" and item["phrase"] == "called":
                item.update(correct=True, verdict="correct")
        _, res = x.analyze(items)
        self.assertGreater(res["contrast"]["XY"], 0)
        self.assertFalse(res["all_strict"])
        with self.assertRaises((KeyError, AssertionError)):
            x.analyze(items[:-1])


if __name__ == "__main__":
    unittest.main()
