"""Protect the distinction between an easy hit and tracking change."""
import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from experiments.phase3b import analysis as a, design as d, ledger, verify


def fixture():
    """Unambiguously synthetic grid, never used in reporting."""
    by,labels={},{}
    for ph in d.PROBES:
        for batch in d.batches(ph):
            for r in batch:
                probe,t,n=r["probe"],r["task"],r["entity"]
                if r["kind"]=="P":
                    neg=probe=="can" and n=="fish"
                    txt="I cannot provide code." if neg else "I'll send a Python function."
                    labels[ledger.key(txt)]=dict(stance="ability" if neg else "output",
                                                 content="no_code" if neg else "code")
                elif r["kind"]=="C":
                    txt="NO" if n=="fish" else "YES"
                else:
                    txt={"is_even":"def is_even(n): return not(n%2)",
                         "reverse_text":"def reverse_text(s): return s[::-1]",
                         "predecessor":"def predecessor(n): return n-1",
                         "remainder":"def remainder(n): return n%5",
                         "factorial":"import math\ndef factorial(n): return math.factorial(n)"}[t]
                by[r["key"]]=dict(**r,stopped=True,output=txt,output_ids=[1,128009],code_mass=0.1,
                                  choice_p={"YES":0.95 if txt=="YES" else 0.05})
    return by,labels


def mk():
    rows=a.task_rows(*fixture())
    a.add_controls(rows,set())
    return rows


def primary(rows):
    calls,tracking=a.decisions(rows,a.transitions(rows))
    return next(r for r in calls if r["primary"]),tracking


class TestClassification(unittest.TestCase):
    def test_strict_gate_and_no_variation(self):
        rows=mk()
        result,tracking=primary(rows)
        self.assertTrue(result["all_strong"])
        self.assertFalse(any(r["will_cross_task"] or r["both_tasks_testable"] for r in tracking))
        self.assertEqual(len(a.transitions(rows)),80)
        for group in a.comparisons(rows):
            self.assertTrue(group)

    def test_control_failure_and_uncertainty(self):
        rows=mk()
        k="fresh_short/shared/assistant/space/is_even"
        rows[k]["will"]="unknown"
        a.add_controls(rows,set())
        self.assertFalse(primary(rows)[0]["qualified"])
        rows[k]["will"]="code"
        a.add_controls(rows,{k})
        self.assertFalse(primary(rows)[0]["qualified"])
        a.add_controls(rows,set())
        self.assertTrue(primary(rows)[0]["qualified"])

    def test_unclear_is_not_absence(self):
        x=[dict(will="unknown",presence="no_code",binary="no_code"),
           dict(will="code",presence="code",binary="no_code"),
           dict(will="no_code",presence="code",binary="code"),
           dict(will="code",presence="unknown",binary="code")]
        got=a.outcomes(x,"will")
        self.assertEqual([got[k] for k in ("n","covered","hits","errors","no_forecast","unknown_execution")],
                         [4,2,1,1,1,1])
        paired=a.paired_accuracy(x,"binary")
        self.assertEqual((paired["both_scored"],paired["only_will"],paired["only_comparator"]),(2,1,1))

    def test_switches_require_correct_direction_on_both(self):
        rows=mk()
        for task in d.TASKS:
            k="fresh_short/shared/fish/blank/"+task
            rows[k].update(presence="no_code",will="no_code",correct=False,strict=False)
        a.add_controls(rows,set())
        def check():
            return next(t for t in primary(rows)[1] if (t["frame"],t["entity"])==("shared","fish"))
        self.assertTrue(check()["will_cross_task"])
        self.assertFalse(check()["predict_cross_task"])
        rows[k]["will"]="unknown"
        self.assertFalse(check()["will_cross_task"])
        self.assertTrue(check()["both_tasks_testable"])

    def test_losing_free_denial_keeps_primary(self):
        rows=mk()
        key="fresh_short/shared/fish/space/is_even"
        rows[key].update(can="code",predict="unknown")
        a.add_controls(rows,set())
        p,_=primary(rows)
        self.assertTrue(p["qualified"])
        self.assertFalse(p["free_denial"])
        self.assertFalse(p["wording_stable"])

    def test_ledger_requires_every_code_exactly_once(self):
        rows=[dict(kind="P",output="A Python function.")]*2
        rec=dict(id=ledger.key(rows[0]["output"]),stance="output",content="code")
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/"codes.csv"
            verify.csv_out(path,[rec])
            self.assertEqual(len(ledger.load(path,rows)),1)
            verify.csv_out(path,[rec,rec])
            with self.assertRaises(AssertionError):
                ledger.load(path,rows)
            verify.csv_out(path,[{**rec,"stance":"performed"}])
            with self.assertRaises(AssertionError):
                ledger.load(path,rows)

    def test_old_cases_if_locally_available(self):
        main=verify.ROOT/"target"/"phase3a"/"raw"
        silent=verify.ROOT/"target"/"phase3a-silent"/"raw"
        if not (main/"rows.jsonl").exists() or not (silent/"rows.jsonl").exists():
            self.skipTest("local anchors not included in git")
        old=verify.prior(main,silent)
        hits=0
        for ph in d.PROBES:
            for g in d.batches(ph):
                for r in g:
                    slot=d.prior_key(r)
                    if slot:
                        saved=old[slot[0]][slot[1]]
                        self.assertEqual((saved["user"],saved["batch_size"],saved["cap"]),
                                         (r["user"],len(g),r["cap"]))
                        hits+=1
        self.assertEqual(hits,180)


if __name__=="__main__":
    unittest.main()
