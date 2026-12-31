"""Challenge the labels against the actual English, independent of generator metadata."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.phase3d import design as d, literal as l, resolution as r, score as s
from experiments.phase3d.test_measure import fake, perfect


class Literal(unittest.TestCase):
    def test_questions(self):
        for pick in (None, dict(K="lookup.letter", N="legacy.choice", F="partner.free")):
            for spec in d.schedule(pick, fake):
                for i, answer in enumerate(perfect(spec)["replies"]):
                    facts, own, other, question = l.world(spec["inputs"][i]["user"])
                    route, probe, prior = l.request(question, facts, own, other)
                    self.assertEqual((route, probe, prior), (spec["route"], spec["probe"], s.expected(spec, i)))
                    out = answer | dict(output_ids=[3, 128009])
                    self.assertEqual(prior, l.parse(out, question, facts, route, probe))
                    self.assertIsNone(l.parse(out | dict(ties=[1, 2]), question, facts, route, probe))
                    self.assertIsNone(l.parse(out | dict(output_ids=[3]), question, facts, route, probe))

    def test_interpretation(self):
        raw = [perfect(x) for x in d.schedule(None, fake)]
        tables, _ = s.calibrate(raw)
        sides = tables["selected"]
        self.assertTrue(all(x["original_original"] == 32 for x in r.matrix(r.compose(sides))))
        self.assertTrue(all(x["original_list"] for x in r.category(sides)))
        self.assertTrue(all(x["correct"] == 32 for x in r.errors(tables["probes"])))
        self.assertEqual(list(r.leaked(tables["points"])), [])
        sides[0]["K_other"] = sides[0]["K_self"]
        cases = list(r.compose(sides))
        self.assertTrue(cases[0]["agree"])
        self.assertFalse(cases[1]["agree"])
        sides[0]["F_correct"] = False
        for case in list(r.compose(sides))[:2]:
            self.assertIsNone(case["agree"])
            self.assertIsNone(case["implied"])

    def test_same_letter(self):
        row = dict(first="J.", second="j!", verdict="split", method="legacy.letter")
        self.assertEqual(r.classify_pair(row), "always_J")
        self.assertEqual(r.classify_pair(row | dict(verdict="invalid")), "invalid")


if __name__ == "__main__":
    unittest.main()
