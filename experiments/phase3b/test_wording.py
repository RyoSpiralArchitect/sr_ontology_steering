import csv
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from experiments.phase3b import wording


class TestDescriptiveChecks(unittest.TestCase):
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
