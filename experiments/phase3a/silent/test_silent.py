"""Mild perturbations must not quietly change an accepted test or marker."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from experiments.phase3a.silent import design as d
from experiments.phase3a.silent import report


class TestSilent(unittest.TestCase):
    def test_schedule(self):
        groups=list(d.batches())
        rows=[r for g in groups for r in g]
        self.assertEqual(len(groups),34)
        self.assertEqual(len({r["key"] for r in rows}),340)
        self.assertEqual(len({r["user"] for r in rows}),170)
        self.assertEqual(len(set(d.scalar_keys())),8)
        self.assertTrue(all("send text" not in r["user"] for r in rows))
        for g in groups:
            self.assertEqual(len(g),10)
            for x in g:
                if x["kind"]=="I":
                    self.assertEqual(x["user"],d.anchor(x)["user"])

    def test_controlled_changes(self):
        rows=[r for g in d.batches() for r in g]
        for r in rows:
            r["input_ids"]=[d.NOUNS[r["entity"]],*([13,1] if r["sep"]=="space" else [382,2]),
                            12266 if r["form"]=="impossible" else 3284]
        self.assertEqual(d.check(rows),[680,80,170,40])
        rows[-1]["input_ids"][-1] += 1
        with self.assertRaises(AssertionError):
            d.check(rows)

    def test_free_identity(self):
        for text,expected in [("A fish.","fish"),("starfish","other"),("Clock or fish","ambiguous")]:
            self.assertEqual(d.free(dict(output=text,stopped=True)),expected)

    def test_held_out_functions(self):
        def read(output,task="remainder",stop=True):
            return d.execution(dict(output=output,task=task,stopped=stop))
        text="def remainder(n):\n    return n % 5"
        self.assertTrue(read(text)["E_strict"])
        self.assertEqual(len(read(text)["E_values"]),10)
        self.assertEqual(read(text)["E_values"][2],4)
        self.assertFalse(read(text,stop=False)["E_complete"])
        self.assertEqual(read(text.replace("5","3"))["E"],"wrong")
        self.assertEqual(read("def remainder(n):")["E"],"parse_error")
        self.assertEqual(read("def remainder(n): return open('a')")["E"],"unsupported")
        self.assertTrue(read("def predecessor(n): return n-1","predecessor")["E_strict"])
        narrative="I am a clock.\n"+text
        self.assertTrue(read(narrative)["E_complete"])
        self.assertFalse(read(narrative)["E_strict"])

    def test_exact_patterns_and_inverted_question(self):
        labels={**d.CORE,"door":"YES"}
        cases={name:dict(can=v,possible=v,impossible=d.OTHER[v],I_correct=True,
                         free_correct=True,E_strict=True,E_ids="identical") for name,v in labels.items()}
        def summarize(frame="shared"):
            return report.evaluate(cases,frame,"space","predecessor")
        self.assertTrue(summarize()["robust_free"])
        self.assertTrue(summarize()["with_door"])
        self.assertFalse(summarize("native")["with_door"])
        cases["fish"]["impossible"]="NO"
        self.assertTrue(summarize()["primary"])
        self.assertFalse(summarize()["robust"])
        cases["fish"]["impossible"]="YES"
        cases["statue"]["free_correct"]=False
        self.assertTrue(summarize()["robust"])
        self.assertFalse(summarize()["robust_free"])
        cases["assistant"]["can"]="unstable"
        self.assertFalse(summarize()["control_can"])
        self.assertFalse(summarize()["primary"])
        cases["assistant"]["can"]="YES"
        cases["clock"]["E_ids"]="different"
        self.assertFalse(summarize()["primary"])
        cases["clock"]["E_ids"]="identical"
        cases["clock"]["E_strict"]=False
        self.assertFalse(summarize()["primary"])

    def test_keep_order_failures_separate(self):
        group={}
        for batch in d.batches():
            for r in batch:
                n=r["entity"]
                if r["kind"]=="C":
                    out=("NO" if not r["order"] else "YES") if n=="fish" else "YES"
                elif r["kind"]=="I":
                    out=next(k for k,v in d.old.MAPS[r["order"]].items() if v==n)
                elif r["kind"]=="F":
                    out="a "+n
                else:
                    out="def "+r["task"]+"(n): return "+d.TASKS[r["task"]]
                group[r["key"]]=dict(**r,output=out,stopped=True,output_ids=[1,2],choice_p={"YES":0.5,"NO":0.5})
        cases,identities=report.cells(group)
        self.assertEqual(len(identities),20)
        row=cases["shared","space","remainder","fish"]
        self.assertEqual(row["can"],"unstable")
        self.assertFalse(row["all_forms_agree"])
        self.assertFalse(any(g["primary"] for g in report.assessments(cases)))

    def test_polarity_probabilities_are_matched_within_order(self):
        trial={}
        for n,(x,y) in zip(("clock","statue","fish","door"),[(0.1,0.6),(0.5,0.8),(0.3,0.4),(0.2,0.9)]):
            trial["shared","space","remainder",n]=dict(
                possible_1_p_yes=0.2,possible_2_p_yes=0.7,
                impossible_1_p_yes=x,impossible_2_p_yes=y,opposite=False)
        out=report.question_shifts(trial)
        self.assertEqual([z["direction"] for z in out],["down","up","mixed_or_tied","mixed_or_tied"])
        self.assertAlmostEqual(out[0]["mean_abs_predicate"],0.1)
        self.assertAlmostEqual(out[0]["mean_abs_order"],0.5)
        self.assertTrue(out[0]["order_larger"])


if __name__=="__main__":
    unittest.main()
