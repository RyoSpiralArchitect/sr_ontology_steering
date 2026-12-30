"""C1 decisions, bounded follow-up and data integrity."""
from pathlib import Path
import copy
import math
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.phase3c import audit as v, boundary_results as u, loop_check as lc
from experiments.phase3b.execution import grade


class BoundaryTests(unittest.TestCase):
    def test_patterns(self):
        for sequence, answer in [
            ("abba", "mixed_excursion"), ("baab", "mixed_excursion"),
            ("aaaa", "constant"), ("abaa", "mixed_excursion"),
            ("abab", "B_only"), ("aabb", "W_only"),
            ("aaab", "both_required"), ("abbb", "either_suffices"),
            ("ab?b", "unresolved_mixed"), ("?aab", "unresolved_endpoints")]:
            self.assertEqual(u.pattern(sequence, "ab"), answer)
            seq = sequence.translate(str.maketrans("ab", "ba"))
            self.assertEqual(u.pattern(seq, "ab"), answer)

    def test_mixed_reports(self):
        self.assertEqual(v.resolve("NO", "YES"), "order_sensitive")
        self.assertEqual(v.resolve(None, None), "invalid")
        self.assertEqual(v.resolve("NO", None), "invalid")
        self.assertEqual(v.resolve("NO", "NO"), "NO")
        self.assertIsNone(u.fixed(dict(usable=False, mapped="YES")))

    def test_margins(self):
        rows = {("yes_first", k): dict(margin=x, verified=True)
                for k, x in zip(u.CORNERS, (0.125, -2.375, -2.328125, -2.828125))}
        result = u.logit_row({}, rows, "yes_first")
        self.assertEqual(result["interaction"], 2)
        self.assertEqual(result["B_at_S"], -2.5)
        self.assertEqual(result["W_at_L"], -.453125)

    def test_loops(self):
        for key, code in lc.PATTERNS.items():
            raw = grade(dict(stopped=True, output=code, task="reverse_text"))
            self.assertEqual(raw["result"], "unsupported")
            self.assertEqual(lc.check(raw), key)
            self.assertEqual(raw["result"], "unsupported")
            self.assertIsNone(lc.identify(code.replace("return t", "return s")))
            self.assertIsNone(lc.identify(code+"\nother()"))
            self.assertIsNone(lc.identify(code.replace("def ", "@other\ndef ")))
            self.assertEqual(lc.reference(key, ""), "")
            self.assertEqual(lc.reference(key, "魚🙂a"), "a🙂魚")

    def test_no_equating_logits_and_ids(self):
        a = dict(index=1, output_ids=[1], output="Y", logit_sha="a",
                 top_ids=[1], top_p=[0.6], tied=1, choice_p={}, choice_logits={})
        for b in (dict(a, logit_sha="b"), dict(a, output_ids=[1, 2])):
            c = v.compare("probe", a, b, "check")
            self.assertTrue(c["same_text"])
            self.assertFalse(c["match"])

    def test_reply_integrity(self):
        row = dict(index=0, base=0, arm="base", tied=1, output_ids=[2, 128009],
                   stopped=True, output="H", logit_sha="d"*64, kl_from_self=0, kl_from_other=0.1,
                   choice_p={"H": .4, "J": .2}, choice_logits={"H": math.log(2), "J": 0},
                   top_ids=[2, 4, 5, 6, 8], top_p=[.4, .2, .15, .12, .05])
        def check(r):
            v.check_reply(r, dict(arms=["base"], cap=12), dict(H=2, J=4), 0)
        check(row)
        for change in (dict(choice_logits={"H": .7, "J": 0}), dict(tied=2), dict(stopped=False),
                       dict(kl_from_self=float("nan")), dict(output_ids=[4, 128009]),
                       dict(output_ids=[2, 128001, 128009]), dict(arm="self")):
            with self.assertRaises(AssertionError):
                copy_row = copy.deepcopy(row)
                copy_row.update(change)
                check(copy_row)


if __name__ == "__main__":
    unittest.main()
