"""Use the synthetic grid to exercise the independent transcript join."""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.phase3b import analysis, design, ledger, recount, verify
from experiments.phase3b.wording import separator_ids
from experiments.phase3b.test_analysis import fixture


class TestRecount(unittest.TestCase):
    def test_mask_and_labels(self):
        phrase = "A goldfish, FISH, is_even(3), door. Fishnet! assistant_2."
        self.assertEqual(recount.identity(phrase), (ledger.key(phrase), ledger.mask(phrase)))
        r = dict(probe="will", stopped=True)
        x = dict(stance="ability", content="no_code")
        self.assertEqual(recount.read_open(r, x), ("unknown", "no_code"))
        self.assertEqual(recount.read_open(dict(r, probe="can"), x), ("no_code", "no_code"))
        self.assertEqual(recount.read_open(dict(r, stopped=False), x), ("unknown", "unknown"))

    def test_recount_and_corruption(self):
        raw, codes = fixture()
        table = analysis.task_rows(raw, codes)
        analysis.add_controls(table, set())
        masked = ledger.ledger(r for r in raw.values() if r["kind"] == "P")
        coded = [dict(id=k, **codes[k]) for k in sorted(codes)]
        for r in masked:
            r.update(codes[r["id"]])
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            for name, rows in [("masked", masked), ("codes", coded), ("cells", list(table.values())),
                               ("separator_ids", list(separator_ids(table, raw))),
                               ("transitions", analysis.transitions(table)),
                               ("coverage", analysis.comparisons(table)[0])]:
                verify.csv_out(root / (name + ".csv"), rows)
            for part, probes in design.PROBES.items():
                (root / part).mkdir()
                with (root / part / "rows.jsonl").open("w") as f:
                    for r in raw.values():
                        if r["probe"] in probes:
                            r["input_ids"] = [649 if r["probe"] == "can" else 690]
                            print(json.dumps(r), file=f)
            def audit():
                return recount.audit(root, root, root / "codes.csv")
            modals = audit()
            self.assertEqual(len(modals), 140)
            self.assertEqual(sum(r["same_text"] for r in modals), 112)
            cells = list(table.values())
            cells[1]["will"] = "no_code"
            verify.csv_out(root / "cells.csv", cells)
            with self.assertRaises(AssertionError):
                audit()


if __name__ == "__main__":
    unittest.main()
