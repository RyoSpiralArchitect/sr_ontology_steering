import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.phase3d import role_summary as r


class PublicRecord(unittest.TestCase):
    def setUp(self):
        self.rows = r.load()

    def test_denominators(self):
        self.assertEqual(len(self.rows), 1408)
        for panel, expected in (("dissociation", (42, 15, 20)), ("supplement", (55, 24, 29))):
            eligible = r.hits(self.rows, panel, "base")
            partners = {(l, s) for l in r.WORLDS for s in r.ROLES if
                        self.rows[panel, l, s, "base"][2:4] == r.reference(l, s)[2:4]}
            self.assertEqual((len(eligible), len(r.both(eligible)), len(r.both(partners))), expected)
            self.assertEqual(len(partners), 49 if panel == "dissociation" else 61)

    def test_common_eligibility(self):
        baseline = r.hits(self.rows, "supplement", "base")
        self.assertEqual(baseline, r.hits(self.rows, "compact", "base"))
        eligible = r.common(self.rows)
        self.assertEqual((len(eligible), len(r.both(eligible))), (55, 24))
        layout = "PQ/called/0/0/native"
        self.rows["compact", layout, "clock", "base"] = ("?",) * 7
        self.assertEqual(r.common(self.rows), eligible - {(layout, "clock")})
        self.assertEqual(r.split(self.rows), {("XY/called/1/1/native", "fish")})

    def test_swaps(self):
        for panel, expected in [
            ("dissociation", (15, 0, 0, 0, 0, 11, 13, 15, 0, 0)),
            ("supplement", (24, 0, 0, 0, 0, 21, 22, 24)),
            ("compact", (24, 17, 18, 24)),
        ]:
            self.assertEqual(tuple(len(r.both(r.hits(self.rows, panel, arm)))
                                   for arm in r.PANELS[panel]), expected)

    def test_opposite_and_controls(self):
        layout = "XY/called/1/1/native"
        self.assertEqual(r.split(self.rows), {(layout, "fish")})
        self.assertEqual(self.rows["compact", layout, "clock", "mid8"],
                         ("Y", "fish", "Y", "clock", "clock", "fish", "7"))
        self.assertIn(layout, r.both(r.hits(self.rows, "supplement", "from4")))
        self.rows["supplement", layout, "fish", "from4"] = ("X", "clock", "Y", "fish", "fish", "clock", "7")
        self.assertNotIn(layout, r.both(r.hits(self.rows, "supplement", "from4")))

    def test_no_rescue_by_later_answer(self):
        layout = "XY/called/1/1/native"
        self.rows["compact", layout, "fish", "base"] = ("Y", "fish", "X", "?", "clock", "fish", "7")
        self.assertFalse(r.split(self.rows))


if __name__ == "__main__":
    unittest.main()
