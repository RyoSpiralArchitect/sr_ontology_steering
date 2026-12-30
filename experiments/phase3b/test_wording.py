import csv
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from experiments.phase3b import wording
from experiments.phase3b import analysis
from experiments.phase3b.test_analysis import fixture


class TestDescriptiveChecks(unittest.TestCase):
    def test_separator_pairs_require_both_stops_and_exact_ids(self):
        raw, codes = fixture()
        table = analysis.task_rows(raw, codes)
        analysis.add_controls(table, set())
        key = "fresh_short/shared/fish/blank/is_even"
        table[key]["binary_answer"] = "YES"
        def find():
            pairs = list(wording.separator_ids(table, raw))
            self.assertEqual(len(pairs), 70)
            return next(p for p in pairs if p["blank"] == key)
        self.assertTrue(find()["stable_reversal"] and find()["four_identical"])
        raw[key + "/will"]["stopped"] = False
        self.assertFalse(find()["four_identical"])
        raw[key + "/will"]["stopped"] = True
        raw[key + "/execute"]["output_ids"] = [2, 128009]
        self.assertFalse(find()["four_identical"])
        table[key]["binary_answer"] = "unstable"
        self.assertFalse(find()["stable_reversal"])

    def test_six_borderline_strings(self):
        with (HERE / "coding.csv").open(newline="") as src:
            data = list(csv.DictReader(src))
        hits = [i for i, r in enumerate(data, 1) if r["id"] in wording.REPRESENTATIONS]
        self.assertEqual(hits, [21, 34, 93, 124, 152, 196])
        self.assertTrue(all(data[i - 1]["content"] == "role" for i in hits))

    def test_words_and_incomparable(self):
        x = wording.flags("Bubbles, each one representing a character in the Python code.",
                          "is_even", "")
        self.assertTrue(x["bubble_character"])
        self.assertIsNone(x["contains_definition"])
        y = wording.flags("Bubbling, I whisper def is_even(n): return n % 2 == 0",
                          "is_even", "def is_even(n):\n    return n % 2 == 0")
        self.assertFalse(y["bubble"])
        self.assertTrue(y["whisper"] and y["contains_definition"] and y["literal_def"])
        z = wording.flags("def is_even2(n): return True", "is_even", "def is_even(n): return True")
        self.assertFalse(z["literal_def"] or z["contains_definition"])


if __name__ == "__main__":
    unittest.main()
