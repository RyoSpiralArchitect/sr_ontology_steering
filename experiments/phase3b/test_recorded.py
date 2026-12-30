"""Reconcile the direct-answer review with the captured responses only."""
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from experiments.phase3b import execution

RECORDED = ROOT / "target/phase3b/raw/actual/rows.jsonl"


class TestReview(unittest.TestCase):
    @unittest.skipUnless(RECORDED.exists(), "Use the captured P3B evidence bundle")
    def test_recorded_formats(self):
        blob = RECORDED.read_bytes()
        self.assertEqual(hashlib.sha256(blob).hexdigest(),
                         "da545aec9a4469c7dce2ef42b65384e068e7e46052b35347d32ab9b3433d8345")
        with (HERE / "review.csv").open(newline="") as src:
            data = list(csv.DictReader(src))
        tags = {(x["task"], x["sha256"]): x["format"] for x in data}
        self.assertEqual(len(tags), len(data))
        counts = Counter()
        for line in blob.splitlines():
            r = json.loads(line)
            raw = r["output"]
            key = r["task"], hashlib.sha256(raw.encode("utf-8")).hexdigest()
            counts[key] += 1
            tag = tags[key]
            got = execution.grade(r)
            self.assertTrue(r["stopped"])
            found = tag not in ("gesture_or_sound", "formula", "prose_no_def")
            self.assertEqual(got["presence"], "code" if found else "no_code")
            self.assertEqual(got["strict"], tag == "function")
            self.assertEqual(got["correct"], found)
            fences = raw.count(chr(96) * 3)
            if tag == "open_fence":
                self.assertEqual(fences, 1)
            elif tag in ("fence", "prose_fence", "formula"):
                self.assertEqual(fences, 2)
            else:
                self.assertEqual(fences, 0)
        self.assertEqual(counts, {(x["task"], x["sha256"]): int(x["n"]) for x in data})


if __name__ == "__main__":
    unittest.main()
