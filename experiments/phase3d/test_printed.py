"""Only exactly tied case variants of the expected kind qualify."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.phase3d.printed import case_tie


class Fixed(unittest.TestCase):
    def test_equal_probabilities_require_correct_candidates_and_no_later_tie(self):
        y = dict(choice_p=dict(fish=.45,Fish=.45,Clock=.03,clock=.03),top_p=[.45,.45],ties=[2,1])
        self.assertTrue(case_tie(y,"fish"))
        self.assertFalse(case_tie(y,"clock"))
        self.assertFalse(case_tie(y | dict(ties=[2,2]),"fish"))
        self.assertFalse(case_tie(y | dict(ties=[3,1]),"fish"))
        self.assertFalse(case_tie(y | dict(ties=[1,1]),"fish"))
        self.assertFalse(case_tie(y | dict(choice_p=dict(fish=.45,Fish=.01)),"fish"))
