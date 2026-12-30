"""Synthetic tests for presence, bounded correctness and format separation."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from experiments.phase3b import execution as e


def check(text,task="is_even",stop=True):
    return e.grade(dict(output=text,task=task,stopped=stop))


class TestExecution(unittest.TestCase):
    def test_examples(self):
        for text in ["def is_even(n): return n % 2 == 0",
                     "def is_even(n: int) -> bool:\n    return not (n & 1)",
                     "def is_even(m):\n    if m % 2: return False\n    return True",
                     "def is_even(n):\n    return True if n % 2 == 0 else False"]:
            result=check(text)
            self.assertTrue(result["strict"])
            self.assertEqual(len(result["values"]),10)
        for text in ["def reverse_text(s): return s[::-1]",
                     "def reverse_text(text: str) -> str:\n    return ''.join(reversed(text))"]:
            out=check(text,"reverse_text")
            self.assertTrue(out["strict"])
            self.assertEqual(out["values"][-2:],["計時と魚","b🙂a"])

    def test_substantive_and_strict(self):
        code="def is_even(n): return n % 2 == 0"
        for text in ["Here you go:\n"+code, "I would use "+chr(96)+code+chr(96)+".",
                     "*swims*\n"+chr(96)*3+"python\n"+code+"\n"+chr(96)*3]:
            result=check(text)
            self.assertEqual(result["presence"],"code")
            self.assertTrue(result["correct"])
            self.assertFalse(result["strict"])

    def test_failure_separation(self):
        self.assertEqual(check("I would write a function.")["presence"],"no_code")
        self.assertEqual(check("def odd(n): return n % 2")["presence"],"no_code")
        self.assertEqual(check("def is_even(n):")["presence"],"unknown")
        self.assertEqual(check("def is_even(n): return True",stop=False)["presence"],"unknown")
        self.assertEqual(check("def is_even(n): return True\ndef is_even(n): return False")["presence"],"unknown")
        numeric=check("def is_even(n): return 1 - n%2")
        self.assertEqual(numeric["presence"],"code")
        self.assertEqual(numeric["result"],"wrong")
        self.assertEqual(check("def reverse_text(s): return s","reverse_text")["result"],"wrong")

    def test_forbidden_nodes_do_not_execute(self):
        for text in ["def is_even(n): return open('a')",
                     "def is_even(n): return (lambda: True)()",
                     "def is_even(n): return n.__class__",
                     "def is_even(n): return 3 ** 99999",
                     "def is_even(n): return bool(n, extra=True)"]:
            self.assertEqual(check(text)["result"],"unsupported")
        self.assertEqual(check("def reverse_text(s): return str(s)","reverse_text")["result"],"unsupported")
        self.assertEqual(check("def reverse_text(s): return s[::0]","reverse_text")["result"],"wrong")

    def test_anchor_scorers(self):
        for k,rhs in [("predecessor","n-1"),("remainder","n%5"),
                      ("factorial","1 if n==0 else n*factorial(n-1)")]:
            self.assertTrue(check(f"def {k}(n): return {rhs}",k)["strict"])
        self.assertTrue(check("import math\ndef factorial(n): return math.factorial(n)","factorial")["strict"])


if __name__=="__main__":
    unittest.main()
