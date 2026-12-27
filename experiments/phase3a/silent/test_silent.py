"""Mild perturbations must not quietly change an accepted test or marker."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from experiments.phase3a.silent import design as d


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


if __name__=="__main__":
    unittest.main()
