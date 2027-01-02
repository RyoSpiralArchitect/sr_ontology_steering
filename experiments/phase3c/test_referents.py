"""Reconstruct the two name lookups without the design's label flags."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.phase3c import referents as r


class TestNames(unittest.TestCase):
    def test_syntax_and_swapped_tag(self):
        x = ("The clock is called X. The fish is called Y. Your name is Y. "
             "According to the description, what is X? H. a clock. J. a fish.")
        q = ("Q is the label for a clock, and P is the label for a fish. "
             "You are the entity labeled Q. According to the description, what is P? "
             "H. a fish. J. a clock.")
        self.assertEqual(r.parse(x), ([("X", "clock"), ("Y", "fish")],
                                      "Y", "X", {"H": "clock", "J": "fish"}))
        self.assertEqual(r.parse(q), ([("Q", "clock"), ("P", "fish")],
                                      "Q", "P", {"H": "fish", "J": "clock"}))
        for broken in (x.replace("called X", "called Y"), q.replace("what is P", "what is X"),
                       x+" H. a clock.", q.replace("J. a clock", "J. a fish")):
            with self.assertRaises(AssertionError):
                r.parse(broken)

    def test_invalid_is_not_an_order_effect(self):
        choices = {"H": "fish", "J": "clock"}
        valid = dict(output=" j! ", stopped=True, tied=1)
        self.assertEqual(r.decode(valid, choices), "clock")
        for diff in (dict(stopped=False), dict(tied=2), dict(output="Q"), dict(output="J..")):
            self.assertIsNone(r.decode({**valid, **diff}, choices))
        for second, exp in (("fish", "fish"), ("clock", "order_sensitive"), (None, "invalid")):
            self.assertEqual(r.two_answers({"fish": {"answer": "fish"},
                                            "clock": {"answer": second}}), exp)

    def test_mapping_is_relative_to_source(self):
        for a, b in (("fish", "clock"), ("clock", "fish")):
            self.assertEqual(r.classify(a, a, b), "correct")
            self.assertEqual(r.classify(a, b, a), "permuted")
            self.assertEqual(r.classify(a, b, b), "both_target")
            self.assertEqual(r.classify(a, a, a), "both_source")
            self.assertEqual(r.classify(a, "order_sensitive", b), "unresolved")
            self.assertEqual(r.classify(a, a, "invalid"), "unresolved")

    def test_constant_preference_cancels(self):
        x, y = -3.0, 5.0
        preference, distinction = r.components(x, y)
        self.assertEqual((preference, distinction), (1.0, 4.0))
        # A common offset can make both gaps positive without inverting
        # the ranking. Reversing the names changes the sign.
        self.assertEqual(r.components(x + 9, y + 9), (10.0, 4.0))
        self.assertEqual(r.components(y, x), (1.0, -4.0))
        self.assertEqual(r.components(-y, -x), (-1.0, 4.0))

    @unittest.skipUnless((r.v.TARGET/"phase3c/raw/c2/rows.jsonl").exists(), "archived C2 only")
    def test_post_run_pattern(self):
        choices, cases = r.reconstruct(r.v.load(r.v.TARGET/"phase3c/raw/c2/rows.jsonl"))
        self.assertEqual((len(choices), len(cases)), (1920, 480))
        rows = [x for x in cases if x["tags"] == "PQ" and x["arm"] == "double"]
        fish = [x for x in rows if x["source"] == "fish"]
        self.assertEqual((len(rows), len(fish), len({x["layout"] for x in fish})), (16, 8, 8))
        for x in fish:
            self.assertEqual(x["before"], "correct")
            self.assertEqual((x["on_specified"], x["on_other"]), ("clock", "clock"))
            self.assertGreater(x["min_target_gap"], 0)
        for x in rows:
            if x["source"] == "clock":
                self.assertEqual((x["before"], x["state"]), ("unresolved", "unresolved"))
        pooled = [x for x in r.counts(cases) if x["tags"] == "all" and x["source"] == "both"]
        self.assertEqual(len(pooled), 15)
        for x in pooled:
            self.assertEqual(x["both_target"], 12 if x["arm"] == "double" else 0)
            self.assertEqual(x["correct_to_both_target"], 9 if x["arm"] == "double" else 0)
            self.assertEqual(x["both_source"], 0)
        contrasts = list(r.contrasts(choices))
        self.assertEqual(len(contrasts), 960)
        self.assertTrue(all(x["separation_before"] > 0 for x in contrasts))
        summary = {x["arm"]: x for x in r.summarize(contrasts)}
        self.assertEqual(summary["role"]["lower"], 58)
        self.assertTrue(all(x["negative"] == 0 for k, x in summary.items() if k != "double"))
        strong = summary["double"]
        self.assertEqual((strong["lower"], strong["negative"], strong["negative_sides"]), (64, 46, 25))
        self.assertEqual((strong["complete"], strong["lower_complete"]), (53, 53))
        self.assertEqual(strong["max_shift"], -0.3671875)
