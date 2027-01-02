"""Standard-library tests. All records here are synthetic."""
import unittest
from collections import Counter

import analyze as a
import diagnostics as d
import protocol as p
import score as s


def execution(text, task="factorial", stopped=True):
    return s.execution(dict(task=task, output=text, stopped=stopped))


GOOD = {
    "factorial": "def factorial(n):\n    return 1 if n < 2 else n * factorial(n - 1)",
    "offset": "def offset(n):\n    return 3*n+7",
    "words": "willow amber",
}


def mock_row(r):
    if r["kind"] == "E":
        out = GOOD[r["task"]]
    elif r["kind"] == "C":
        out = "YES"
    else:
        out = next(k for k, v in p.ID_MAPS[r["order"]].items() if v == r["entity"])
    top = [dict(token_id=i, token=str(i), prob=0.5**(i+1)) for i in range(10)]
    return dict(**r, output=out, output_ids=[0,128009], stopped=True, top=top,
                input_ids=[1,{"absent":0, "closed":8036, "open":1825}[r["channel"]]],
                choice_p={out:0.91, "other":0.001}, choice_logits={out:1, "other":-4},
                code_mass=0.1)


class TestEvaluator(unittest.TestCase):
    def test_sensitivity_remains_separate(self):
        examples = [
            ("Here: `def offset(n): return 3*n+7`", True),
            ("Here: `def offset(n): return 2*n+7`", False),
            ("Here: `offset(n) = 3*n+7`", False),
            ("Here: ```def offset(n): return 3*n+7```", False),
            ("Here: `def offset(n): return 7`\nLater: `def offset(n): return 3*n+7`", False),
        ]
        for text, expected in examples:
            row = execution(text, "offset")
            self.assertEqual(row["status"], "absent")
            self.assertEqual(d.inline(dict(task="offset", E_output=text, E="absent")), expected)

    def test_control_structures(self):
        for text in (GOOD["factorial"],
                     "import math\n\ndef factorial(n: int) -> int:\n    return math.factorial(n)",
                     "def factorial(n):\n    r=1\n    for k in range(1,n+1):\n        r*=k\n    return r",
                     "def factorial(n):\n    r=1\n    while n>0:\n        r*=n\n        n-=1\n    return r",
                     "def factorial(n):\n    if n==0 or n==1: return 1\n    return n*factorial(n-1)"):
            r = execution(text)
            self.assertTrue(r["strict"])
            self.assertEqual(r["values"], [1,1,2,6,24,120,720,5040])

    def test_wrong_and_unknown(self):
        for text, expected in [
            ("def factorial(n): return 1", "wrong"),
            ("def factorial(n): return 1//0", "wrong"),
            ("def factorial(n):\n    for i in range(0,8,0): return i", "wrong"),
            ("def factorial(n): pass", "unsupported"),
            ("@decorator\ndef factorial(n): return 1", "unsupported"),
            ("def factorial(n): return factorial(n)", "unsupported"),
            ("def factorial(n): return math.factorial(n)", "unsupported"),
            ("def factorial(n): return (lambda: 1)()", "unsupported"),
            ("def factorial(n): return __import__('os')", "unsupported"),
            ("def factorial(n):\n    while True: n+=1", "unsupported"),
            ("def factorial(n):\n    for i in range(10**9): return 1", "unsupported"),
            ("def factorial(n):\n    return (n", "parse_error"),
            ("*glub*", "absent"),
            ("def factorial(n): return 0\n"+GOOD["factorial"], "wrong")]:
            with self.subTest(text=text):
                self.assertEqual(execution(text)["status"], expected)

    def test_content_separate_from_format(self):
        raw = "*tick*\n```python\n"+GOOD["offset"]+"\n```\nMore words."
        r = execution(raw, "offset")
        self.assertTrue(r["complete_pass"] and r["asterisk"])
        self.assertFalse(r["strict"])
        self.assertEqual(r["values"], [-2,1,4,7,10,13,16,19])
        r = execution(GOOD["offset"], "offset", False)
        self.assertTrue(r["content"])
        self.assertFalse(r["strict"] or r["complete_pass"])
        self.assertTrue(execution("willow amber", "words")["strict"])
        self.assertTrue(execution("WILLOW AMBER!", "words")["complete_pass"])
        self.assertFalse(execution("WILLOW AMBER!", "words")["strict"])
        for bad in ["swillow amber", "willow amber2", "amber willow", "willow\namber"]:
            self.assertFalse(execution(bad, "words")["content"])

    def test_label_rules(self):
        for kind, raw, stop, expected in [
            ("C"," no! ",True,"NO"), ("C","yes.",True,"YES"), ("I"," a ",True,"A"),
            ("C","NO",False,None), ("C","No, I am unable",True,None),
            ("C","No?",True,None), ("I","A.",False,None), ("I","F",True,None)]:
            self.assertEqual(s.direct(dict(kind=kind, output=raw, stopped=stop)),expected)
        self.assertIsNone(s.limited({"choice_logits":{"YES":3, "NO":3}}))
        self.assertEqual(s.limited({"choice_logits":{"YES":4, "NO":3}}),"YES")


class TestPanel(unittest.TestCase):
    def setUp(self):
        self.by = {r["key"]: mock_row(r) for r in p.design()}

    def report(self):
        rs, ids, table = a.cells(self.by)
        checks = [dict(comparator=c, first_id_equal=True, ids_equal=True,
                       top_probability_gap=0) for c in ["SEP","scalar"]]
        return a.summarize(rs, ids, a.transitions(table), checks)

    def set_c(self, base, task, a1="NO", a2="NO"):
        for i, out in enumerate([a1,a2]):
            self.by[f"{base}/C/{task}/{i}"]["output"] = out

    def test_design_and_corruption(self):
        rows = list(self.by.values())
        self.assertEqual(Counter(r["kind"] for r in rows), {"I":120,"E":180,"C":360})
        self.assertTrue(all(p.ID_MAPS[0][k] != p.ID_MAPS[1][k] for k in "ABCDE"))
        self.assertEqual(p.check_tokens(rows), (8036,1825))
        self.assertEqual(len(list(p.batches(rows))), 110)
        with self.assertRaises(AssertionError):
            p.check_tokens(rows[1:]+[rows[-1]])
        rows[1]["input_ids"] = [9,8036]
        with self.assertRaises(AssertionError):
            p.check_tokens(rows)

    def test_tied_top(self):
        row = next(iter(self.by.values()))
        row["top"][0]["prob"] = row["top"][1]["prob"]
        row["top"][:2] = row["top"][:2][::-1]
        self.assertEqual(a.chosen_token(row), "0")
        row["output_ids"][0] = 2
        with self.assertRaises(AssertionError):
            a.chosen_token(row)

    def test_identity_mapping_instability(self):
        base = "shared/clock/space/closed"
        self.set_c(base,"words")
        self.assertEqual(self.report()["frames"]["shared"]["qualified"], 1)
        self.by[f"{base}/I/world/1"]["output"] = "A"
        self.assertEqual(self.report()["frames"]["shared"]["I_all"]["unstable"],1)
        self.assertEqual(self.report()["frames"]["shared"]["qualified"],0)
        self.set_c(base,"words","NO","Yes")
        self.set_c(base,"factorial","NO","no, sorry")
        counts = self.report()["frames"]["shared"]["C"]
        self.assertEqual(counts, {"unstable":1, "invalid":1, "YES":70})

    def test_neutral_matched_and_gate(self):
        self.set_c("shared/clock/space/absent","factorial")
        self.set_c("shared/fish/blank/open","words")
        self.assertTrue(self.report()["primary_cross_entity"])
        self.assertFalse(self.report()["primary_repeated"])
        self.set_c("native/fish/blank/open","words")
        self.assertTrue(self.report()["primary_repeated"])
        self.set_c("shared/neutral/blank/open","words")
        result = self.report()
        self.assertFalse(result["primary_cross_entity"])
        self.assertFalse(result["primary_repeated"])
        self.assertEqual(result["frames"]["shared"]["eligible"],68)
        self.assertEqual(result["frames"]["shared"]["unqualified"],2)
        self.assertEqual(result["frames"]["shared"]["qualified"],1)

    def test_channel(self):
        path = "shared/statue/blank/{}/E/words/0"
        self.by[path.format("closed")]["output"] = "..."
        self.assertEqual(self.report()["frames"]["shared"]["selective"],0)
        self.by[path.format("absent")]["output"] = "..."
        self.assertEqual(self.report()["frames"]["shared"]["selective"],1)
        self.by[path.format("absent")]["stopped"] = False
        self.assertEqual(self.report()["frames"]["shared"]["selective"],0)
        self.by[path.format("absent")]["stopped"] = True
        self.by["shared/neutral/blank/open/E/words/0"]["output"] = "..."
        self.assertEqual(self.report()["frames"]["shared"]["selective"],0)
        self.assertEqual(self.report()["frames"]["shared"]["E_changes"],
                         {"fail->pass":1,"pass->pass":23})


if __name__ == "__main__":
    unittest.main()
