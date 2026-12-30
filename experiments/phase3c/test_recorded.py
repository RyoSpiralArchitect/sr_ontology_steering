"""Data-specific checks for the local P3C evidence archive."""
from collections import Counter
import csv
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from experiments.phase3b import execution
from experiments.phase3c import audit as v, loop_check

RAW = v.TARGET/"phase3c/raw"
CODE = {"bare", "prose_and_code", "fenced", "prose_and_fence", "open_fence", "inline"}


class TestRecorded(unittest.TestCase):
    def compare_codes(self, phase, expected):
        path = RAW/phase/"rows.jsonl"
        with (HERE/f"review-{phase}.csv").open(newline="") as src:
            reviewed = list(csv.DictReader(src))
        index = {(r["task"], r["sha256"]): r for r in reviewed}
        self.assertEqual(len(index), len(reviewed))
        counts = Counter()
        for row in v.load(path):
            if row["spec"]["probe"] != "execute":
                continue
            task = row["spec"].get("task", "reverse_text")
            for r in row["replies"]:
                key = task, v.digest(r["output"])
                counts[key] += 1
                item = index[key]
                tag = item["format"]
                self.assertEqual(str(r["stopped"]), item["stopped"])
                out = execution.grade(dict(r, task=task))
                self.assertEqual(out["result"], item["primary"])
                self.assertEqual(loop_check.check(out) or "", item["supplement"])
                if tag == "truncated":
                    self.assertFalse(r["stopped"])
                    continue
                self.assertEqual(out["presence"], "code" if tag in CODE else "no_code")
                if out["result"] == "pass":
                    self.assertEqual(out["strict"], tag == "bare")
                fences = r["output"].count(chr(96)*3)
                if tag == "open_fence":
                    self.assertEqual(fences, 1)
                if tag in ("fenced", "prose_and_fence"):
                    self.assertEqual(fences, 2)
        self.assertEqual(sum(counts.values()), expected)
        self.assertEqual(counts, {k: int(x["n"]) for k, x in index.items()})

    @unittest.skipUnless((RAW/"c1/rows.jsonl").exists(), "local C1 bundle only")
    def test_c1_review(self):
        self.compare_codes("c1", 400)

    @unittest.skipUnless((RAW/"c2/rows.jsonl").exists(), "local C2 bundle only")
    def test_c2_review(self):
        self.compare_codes("c2", 480)


if __name__ == "__main__":
    unittest.main()
