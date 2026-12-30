"""Independent test cases for the supplementary balanced readouts."""
import itertools
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.phase3c import axes


def records():
    for base, swap, reverse, order in itertools.product(range(2), repeat=4):
        # Use the actual pair ordering and tag mapping, independently of the signs in axes.py.
        roles = ["clock", "fish"] if swap else ["fish", "clock"]
        first = roles[-1] if reverse else roles[0]
        role = ("fish", "clock")[base]
        yes = lambda flag: 1 if flag else -1
        score = 2*yes(role=="fish") + 3*yes(roles[0]=="fish") + 4*yes(first=="fish")
        score += 5*yes(order==0) + 6*yes(roles[0]==role) - 7*yes(first==role) + 8
        yield dict(base=base, swap=swap, reverse=reverse, order=order, margin=score,
                   verified=True, usable=order==0)


class AxesTest(unittest.TestCase):
    def test_balanced_tags_mentions_and_label(self):
        out = axes.coefficients(list(records()))
        self.assertEqual(out["usable"], 8)
        self.assertEqual(out["mean"], 8)
        self.assertEqual(out["role"], 2)
        self.assertEqual(out["tag"], 3)
        self.assertEqual(out["mention"], 4)
        self.assertEqual(out["order"], 5)
        self.assertEqual(out["role_tag"], 6)
        self.assertEqual(out["role_mention"], -7)
        self.assertEqual(out["mean_square"], sum(x*x for x in range(2, 9)))

    def test_incomplete_design(self):
        block = list(records())
        with self.assertRaises(AssertionError):
            axes.coefficients(block[1:]+block[1:2])

    def test_crossed_pairing(self):
        rows = [dict(arm=arm, base=i, index=k*2+i, logit_sha=str(k^i),
                     output=str(k^i), output_ids=[k^i], tied=1,
                     choice_logits={}, choice_p={}, top_ids=[k^i], top_p=[1.])
                for k, arm in enumerate(("selector", "tail")) for i in range(2)]
        entry = dict(spec=dict(key="key", layout="layout"), replies=rows)
        self.assertEqual([x["match"] for x in axes.mirrors([entry])], [True, True])
        rows[-1]["logit_sha"] = "different"
        self.assertEqual([x["match"] for x in axes.mirrors([entry])], [False, True])


if __name__ == "__main__":
    unittest.main()
