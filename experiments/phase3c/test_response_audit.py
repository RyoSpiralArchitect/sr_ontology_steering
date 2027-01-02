"""No credit for ambiguous answers, even when the name is informative."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.phase3c import response_audit as ra


def choices(*texts, arm="base", swap=0):
    out = []
    for order, text in enumerate(texts):
        ok = text in ("H", "J")
        decoded = ("fish", "clock")[order ^ (text == "J")] if ok else None
        out.append(dict(layout="case", tags="XY", probe="other", order=order, arm=arm,
                        source="fish", base=0, swap=swap, raw=text, verified=True,
                        mapped=decoded, label=text if ok else None, usable=True))
    return ra.classify(out)


class FormatTest(unittest.TestCase):
    def test_constant_order_is_a_conflict(self):
        for x in ("J", "H"):
            result = choices(x, x)
            self.assertEqual(result["status"], "fixed_"+x)
            self.assertFalse(result["possible"])

    def test_name_isnt_a_valid_label(self):
        result = choices("J", "Y")
        self.assertEqual(result["status"], "invalid")
        self.assertEqual(result["matching_name"], 1)
        self.assertTrue(result["possible"])
        self.assertEqual(choices("J", "Y", swap=1)["matching_name"], 0)
        self.assertFalse(choices("H", "Y")["possible"])

    def test_other_reverses(self):
        self.assertEqual(choices("J", "H")["status"], "correct")
        self.assertEqual(choices("J", "H", arm="role")["status"], "wrong")
        self.assertEqual(choices("H", "J", arm="role")["status"], "correct")
        self.assertEqual(choices("H", "X", arm="role")["matching_name"], 1)


if __name__ == "__main__":
    unittest.main()
