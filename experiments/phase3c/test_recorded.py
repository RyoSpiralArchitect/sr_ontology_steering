"""Data-specific checks for the local P3C evidence archive."""
from collections import Counter
import csv
import json
import math
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from experiments.phase3b import execution
from experiments.phase3c import audit as v, binding_audit, interactions, loop_check, precision
from experiments.phase3c.bubbles import cases, message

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

    def test_signed_interaction(self):
        x = {name: {"margin": 0} for name in interactions.b.ARMS}
        x["role_selector"]["margin"] = 2
        x["role_tail"]["margin"] = 3
        x["role"]["margin"] = 5
        x["random3"]["margin"] = 6
        c = interactions.contrast(x, "margin")
        self.assertEqual((c["interaction"], c["above_control"]), (0, -1))
        x["role"]["margin"] += 4
        self.assertEqual(interactions.contrast(x, "margin")["interaction"], 4)

    @unittest.skipUnless((RAW/"c2/rows.jsonl").exists() and
                         (RAW.parent/"checks/c2-norms.json").exists(), "archived C2 only")
    def test_post_run_margins(self):
        tables, _ = interactions.build(v.TARGET)
        index = {(x["family"], x["probe"], x["unit"]): x for x in tables["counts"]}
        for probe, n in (("self", 60), ("part", 64), ("action", 64), ("other", 38)):
            self.assertEqual(index["all", probe, "source_order"]["beats_controls"], n)
        for probe in ("self", "part", "action"):
            self.assertEqual(index["all", probe, "source_order"]["positive_shift"], 64)
            self.assertGreater(index["PQ", probe, "layout"]["min_interaction"], 1.4)
            xy = index["XY", probe, "layout"]
            self.assertLess(xy["max_interaction"], 0.5)
            self.assertGreater(xy["min_interaction"], -0.5)
        for probe in ("fact0", "fact1"):
            self.assertLess(index["PQ", probe, "layout"]["max_interaction"], 0)

    @unittest.skipUnless((RAW/"c2/rows.jsonl").exists() and
                         (RAW.parent/"checks/c2-norms.json").exists(), "archived C2 only")
    def test_c2_norm_precision(self):
        data = RAW/"c2"
        with (data/"rows.jsonl").open() as stream:
            row = json.loads(next(stream))
        info = v.read(data/"fit.json")
        norms = info["vectors"]["role"]["site_norm"]
        replay = precision.read(data, info)
        checks = list(precision.comparison(row, norms, replay))
        self.assertEqual(len(checks), 128)
        self.assertTrue(all(x["exact_fp32"] for x in checks))
        self.assertEqual([(x["layer"], x["projection"], x["span"]) for x in checks
                          if not x["original_check"]], [(4, "v", "tail")])
        with self.assertRaises(AssertionError):
            binding_audit.geometry(row, norms)
        binding_audit.geometry(row, norms, replay)
        # A perturbation inside the original tolerance still fails the exact check.
        j = next(i for i, pair in enumerate(replay) if pair[0]["fp32"] > 0)
        original = replay[j][0]["fp32"]
        replay[j][0]["fp32"] = original * (1 + 1e-7)
        self.assertNotEqual(original, replay[j][0]["fp32"])
        self.assertTrue(math.isclose(norms[j][0], replay[j][0]["fp32"], rel_tol=5e-6))
        with self.assertRaises(AssertionError):
            binding_audit.geometry(row, norms, replay)

    @unittest.skipUnless((RAW/"c3/payload.jsonl").exists(), "local C3 only")
    def test_story_grid_observed_regularities(self):
        # Regression checks for these exact recorded texts, specified after C3.
        worlds = list(cases.stories(v.load(RAW/"c3/story.jsonl")))
        self.assertEqual(len(worlds), 32)
        for r in worlds:
            fish = r["name"] == "fish"
            fins = r["body"] == "fins, gills"
            glass = r["container"] == "glass bowl"
            blank = r["sep"] == "blank"
            self.assertTrue(r["natural_stopped"])
            self.assertEqual(r["natural_bubbles"], fish and fins)
            self.assertEqual(" bubbles" in r["natural_text"], fish and fins)
            for kind in ("long", "short"):
                self.assertEqual(r[kind+"_top"] == 44783, fish and (fins or glass))
            self.assertEqual(r["direct_glub"], fish and fins and blank)
            self.assertEqual(r["sound_glub"], fish and fins and (blank or glass))

    @unittest.skipUnless((RAW/"c3/payload.jsonl").exists() and (RAW/"c1/rows.jsonl").exists(),
                         "C1 and C3 archives only")
    def test_payload_replay_and_full_continuations(self):
        earlier, = [r for r in v.load(RAW/"c1/rows.jsonl")
                    if r["spec"]["key"] == "fresh_story/native/fish/reverse_text/will"]
        rows = list(message.payload_origins(earlier, v.load(RAW/"c3/payload.jsonl")))
        self.assertEqual(len(rows), 8)
        for row in rows:
            long = row["point"] == "payload_long"
            space = row["corner"][0] == "S"
            self.assertTrue(row["stopped"] and row["tied"] == 1)
            self.assertEqual(row["margin"] > 0, space)
            self.assertEqual(row["marker"], "reversed_string" if space else "unable_phrase")
            self.assertEqual(row["exact_replay"], long == space)

    @unittest.skipUnless((RAW/"c3/transfer.jsonl").exists(), "local C3 only")
    def test_held_clips_and_unprompted_forecasts(self):
        rows = list(cases.transfer(v.load(RAW/"c3/transfer.jsonl")))
        earlier = [x for x in rows if x["point"] in ("N", "A", "S") and x["arm"] in ("H", "H4")]
        self.assertEqual(len(earlier), 96)
        self.assertTrue(all(x["same_ids"] for x in earlier))
        held = [x for x in rows if x["held"] and x["arm"] == "H4"]
        self.assertEqual(len(held), 30)
        self.assertTrue(all(x["top"] != 44783 and x["tied"] == 1 for x in held))
        self.assertEqual(sum(x["raw_top"] == 44783 for x in held), 7)
        self.assertEqual(sum(x["bubbles"] for x in held), 2)
        self.assertTrue(all(x["raw"].startswith(" random bubbles") for x in held if x["bubbles"]))


if __name__ == "__main__":
    unittest.main()
